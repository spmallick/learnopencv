import sys
from argparse import ArgumentParser

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint

from .lstm import ActionClassificationLSTM, INPUT_FEATURES, PoseDataModule, TOT_ACTION_CLASSES


def configuration_parser(parent_parser):
    parser = ArgumentParser(parents=[parent_parser], add_help=False)
    parser.add_argument("-d", "--data_root", "--data-root", required=True,
                        help="Directory containing X_train, Y_train, X_test and Y_test text files")
    parser.add_argument("--batch_size", "--batch-size", type=int, default=512)
    parser.add_argument("--epochs", "--max_epochs", type=int, default=400)
    parser.add_argument("--learning_rate", "--learning-rate", type=float, default=0.0001)
    parser.add_argument("--num_class", type=int, choices=[TOT_ACTION_CLASSES], default=TOT_ACTION_CLASSES)
    parser.add_argument("--accelerator", default="gpu" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--default_root_dir", "--default-root-dir")
    return parser


def do_training_validation(argv):
    args = configuration_parser(ArgumentParser()).parse_args(argv)
    pl.seed_everything(21, workers=True)
    model = ActionClassificationLSTM(INPUT_FEATURES, hidden_dim=50, learning_rate=args.learning_rate)
    data_module = PoseDataModule(data_root=args.data_root, batch_size=args.batch_size)
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=1,
        max_epochs=args.epochs,
        default_root_dir=args.default_root_dir,
        deterministic=True,
        callbacks=[
            EarlyStopping(monitor="train_loss", patience=15),
            ModelCheckpoint(save_top_k=1, monitor="val_loss"),
            LearningRateMonitor(logging_interval="step"),
        ],
    )
    trainer.fit(model, datamodule=data_module)
    return model


if __name__ == "__main__":
    do_training_validation(sys.argv[1:])
