from pathlib import Path

import numpy as np
import torch.optim as optim
import torchmetrics
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

WINDOW_SIZE = 32  # 32 continuous frames


class PoseDataset(Dataset):
    def __init__(self, X, Y):
        self.X = X
        self.y = Y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

openpose_to_detectron_mapping = [0, 1, 28, 29, 26, 27, 32, 33, 30, 31, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 20, 21, 14, 15, 22, 23, 16, 17, 24, 25, 18, 19]

# Each frame has two coordinates for each of 17 keypoints. The sequence
# length (WINDOW_SIZE) is independent of the number of input features.
INPUT_FEATURES = len(openpose_to_detectron_mapping)


class PoseDataModule(pl.LightningDataModule):
    def __init__(self, data_root, batch_size):
        super().__init__()
        self.data_root = Path(data_root)
        self.batch_size = batch_size
        self.X_train_path = self.data_root / "X_train.txt"
        self.X_test_path = self.data_root / "X_test.txt"
        self.y_train_path = self.data_root / "Y_train.txt"
        self.y_test_path = self.data_root / "Y_test.txt"

    # Detectron2 produces only 17 key points while OpenPose produces 18 (or more) key points.
    def convert_to_detectron_format(self, row):
        row = row.split(',')
        # filtering out coordinate of neck joint from the training/validation set originally generated using OpenPose.
        temp = row[:2] + row[4:]
        # change to Detectron2 order of key points
        temp = [temp[i] for i in openpose_to_detectron_mapping]
        return temp

    def load_X(self, X_path):
        # Skip the neck coordinates (columns 2 and 3) and reorder the other
        # joints as above, without retaining a list of strings for every frame.
        columns = [i if i < 2 else i + 2 for i in openpose_to_detectron_mapping]
        frames = np.loadtxt(X_path, delimiter=",", usecols=columns, dtype=np.float32, ndmin=2)
        return frames.reshape(-1, WINDOW_SIZE, INPUT_FEATURES)

    def load_y(self, y_path):
        # The dataset numbers its six actions from 1. PyTorch starts at 0.
        return np.loadtxt(y_path, dtype=np.int32, ndmin=2) - 1

    def prepare_data(self):
        pass

    def setup(self, stage=None):
        X_train = self.load_X(self.X_train_path)
        X_test = self.load_X(self.X_test_path)
        y_train = self.load_y(self.y_train_path)
        y_test = self.load_y(self.y_test_path)
        self.train_dataset = PoseDataset(X_train, y_train)
        self.val_dataset = PoseDataset(X_test, y_test)

    def train_dataloader(self):
        # train loader
        train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        return train_loader

    def val_dataloader(self):
        # validation loader
        val_loader = torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False
        )
        return val_loader

# We have 6 output action classes.
TOT_ACTION_CLASSES = 6

#lstm classifier definition
class ActionClassificationLSTM(pl.LightningModule):
    # initialise method
    def __init__(self, input_features, hidden_dim, learning_rate=0.001):
        super().__init__()
        # save hyperparameters
        self.save_hyperparameters()
        # Read the sequence of pose vectors in temporal order.
        self.lstm = nn.LSTM(input_features, hidden_dim, batch_first=True)
        # The linear layer that maps from hidden state space to classes
        self.linear = nn.Linear(hidden_dim, TOT_ACTION_CLASSES)

    def forward(self, x):
        # invoke lstm layer
        lstm_out, (ht, ct) = self.lstm(x)
        # invoke linear layer
        return self.linear(ht[-1])

    @classmethod
    def load_for_inference(cls, checkpoint_path):
        # The bundled Lightning 1.3 checkpoint uses two callback classes as
        # dictionary keys. Allow just these while reading the saved weights.
        with torch.serialization.safe_globals([EarlyStopping, ModelCheckpoint]):
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = cls(**checkpoint["hyper_parameters"])
        model.load_state_dict(checkpoint["state_dict"])
        return model.eval()

    def _shared_step(self, batch, stage):
        x, y = batch
        # Keep the batch dimension even for the last, single-item batch.
        y = y.reshape(-1).long()
        logits = self(x)
        loss = F.cross_entropy(logits, y)
        accuracy = torchmetrics.functional.accuracy(
            logits, y, task="multiclass", num_classes=TOT_ACTION_CLASSES,
        )
        # Lightning aggregates the epoch metrics used by the scheduler,
        # early stopping and best-checkpoint selection.
        for name, value in (("loss", loss), ("acc", accuracy)):
            self.log(f"batch_{stage}_{name}", value, on_step=True, on_epoch=False)
            self.log(f"{stage}_{name}", value, on_step=False, on_epoch=True,
                     batch_size=y.numel(), prog_bar=True, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def configure_optimizers(self):
        # adam optimiser
        optimizer = optim.Adam(self.parameters(), lr=self.hparams.learning_rate)
        # learning rate reducer scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-15)
        # scheduler reduces learning rate based on the value of val_loss metric
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1, "monitor": "val_loss"}}
