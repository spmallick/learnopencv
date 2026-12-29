import os
from argparse import (
    ArgumentParser,
    Namespace,
)

import numpy as np
import pytorch_lightning as pl
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy
from torchvision.datasets import ImageFolder

from .augmentations import (
    get_test_augmentation,
    get_training_augmentation,
)
from .losses import (
    KnowledgeDistillationLoss,
    LabelSmoothingLoss,
    MixUpAugmentationLoss,
)


class LitFood101(pl.LightningModule):
    def __init__(self, model, args: Namespace):
        super().__init__()
        self.model = model
        self.args = args
        # Each stage accumulates its own confusion counts across the epoch.
        self.train_acc = MulticlassAccuracy(num_classes=args.num_classes)
        self.val_acc = MulticlassAccuracy(num_classes=args.num_classes)
        self.test_acc = MulticlassAccuracy(num_classes=args.num_classes)
        dim_feats = self.model.fc.in_features
        nb_classes = self.args.num_classes
        self.model.fc = nn.Linear(dim_feats, nb_classes)

    def forward(self, x):
        return self.model(x)

    def setup(self, stage):
        if self.args.use_smoothing:
            self.criterion = LabelSmoothingLoss(
                self.args.num_classes, self.args.smoothing,
            )
        else:
            self.criterion = nn.CrossEntropyLoss()

        if self.args.use_mixup:
            self.criterion = MixUpAugmentationLoss(self.criterion)

    def on_train_epoch_start(self):
        self.previous_batch = [None, None]

    def compute_loss(self, x, logits, target):
        return self.criterion(logits, target)

    def training_step(self, batch, batch_idx):
        x, y = batch[0]["image"], batch[1]
        inputs, target = x, y
        if self.args.use_mixup:
            inputs, *target = self.mixup_batch(x, y, *self.previous_batch)
            self.previous_batch = [x, y]

        logits = self(inputs)
        loss = self.compute_loss(inputs, logits, target)
        self.train_acc(logits, y)
        self.log("train_loss", loss, prog_bar=True, batch_size=y.size(0))
        self.log("train_acc", self.train_acc, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch[0]["image"], batch[1]
        logits = self(x)
        loss = self.compute_loss(x, logits, y)
        self.val_acc.update(logits, y)
        self.log("avg_val_loss", loss, batch_size=y.size(0), sync_dist=True)
        self.log("avg_val_acc", self.val_acc, prog_bar=True)

    def test_step(self, batch, batch_idx):
        x, y = batch[0]["image"], batch[1]
        self.test_acc.update(self(x), y)
        self.log("avg_test_acc", self.test_acc)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.args.lr)
        if self.args.use_cosine_scheduler:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.args.max_epochs, eta_min=0.0,
            )
        else:
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=self.args.milestones,
            )
        return [optimizer], [scheduler]

    def train_dataloader(self):
        train_dataset = ImageFolder(
            os.path.join(self.args.data_root, "train"),
            transform=get_training_augmentation(),
        )

        return DataLoader(
            train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=self.args.workers,
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self):
        val_dataset = ImageFolder(
            os.path.join(self.args.data_root, "test"),
            transform=get_test_augmentation(),
        )
        return DataLoader(
            val_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=self.args.workers,
            pin_memory=torch.cuda.is_available(),
        )

    def test_dataloader(self):
        return self.val_dataloader()

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        # Learning Rate warm-up
        if self.args.warmup != -1 and epoch < self.args.warmup:
            lr = self.args.lr * (epoch + 1) / self.args.warmup
            for pg in optimizer.param_groups:
                pg["lr"] = lr

        # Lightning runs the training step, backward pass and AMP scaling via this closure.
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        self.log("lr", optimizer.param_groups[0]["lr"], on_step=True, on_epoch=False)

    def mixup_batch(self, x, y, x_previous, y_previous):
        lmbd = (
            np.random.beta(self.args.mixup_alpha, self.args.mixup_alpha)
            if self.args.mixup_alpha > 0
            else 1
        )
        if x_previous is None:
            x_previous = torch.empty_like(x).copy_(x)
            y_previous = torch.empty_like(y).copy_(y)
        batch_size = x.size(0)
        index = torch.randperm(batch_size, device=x.device)
        # If current batch size != previous batch size, we take only a part of the previous batch
        x_previous = x_previous[:batch_size, ...]
        y_previous = y_previous[:batch_size, ...]
        x_mixed = lmbd * x + (1 - lmbd) * x_previous[index, ...]
        y_a, y_b = y, y_previous[index]
        return x_mixed, y_a, y_b, lmbd

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument(
            "--data-root",
            default="./data",
            type=str,
            help="Path to root folder of the dataset (should include train and test folders)",
        )
        parser.add_argument(
            "-n", "--num-classes", type=int, help="Number of classes", default=21,
        )
        parser.add_argument(
            "-b",
            "--batch-size",
            default=32,
            type=int,
            metavar="N",
            help="Mini-batch size",
        )
        parser.add_argument(
            "--lr",
            "--learning-rate",
            default=1e-4,
            type=float,
            metavar="LR",
            help="Initial learning rate",
        )
        parser.add_argument(
            "--milestones",
            type=int,
            nargs="+",
            default=[15, 30],
            help="Milestones for dropping the learning rate",
        )

        parser.add_argument(
            "--warmup",
            type=int,
            default=6,
            help="Number of epochs to warm up the learning rate. -1 to turn off",
        )
        return parser


class LitFood101KD(LitFood101):
    def __init__(self, model, teacher, args):
        super().__init__(model, args)
        self.teacher = teacher
        dim_feats = self.teacher.fc.in_features  # =2048
        nb_classes = self.args.num_classes
        self.teacher.fc = nn.Linear(dim_feats, nb_classes)
        teacher_checkpoint = torch.load("./teacher.ckpt", map_location="cpu", weights_only=True)
        self.teacher.load_state_dict(teacher_checkpoint["state_dict"])
        self.teacher.requires_grad_(False)

    def setup(self, stage):
        criterion = (
            LabelSmoothingLoss(self.args.num_classes, self.args.smoothing)
            if self.args.use_smoothing
            else nn.CrossEntropyLoss()
        )
        self.criterion = KnowledgeDistillationLoss(
            self.args.distill_alpha, self.args.distill_temperature, criterion=criterion,
        )
        if self.args.use_mixup:
            self.criterion = MixUpAugmentationLoss(self.criterion)

    def compute_loss(self, x, logits, target):
        # Lightning switches all submodules to training mode after validation.
        # Keep the frozen teacher's batch norms fixed even when using MixUp.
        self.teacher.eval()
        with torch.no_grad():
            teacher_output = self.teacher(x)
        return self.criterion(logits, target, teacher_output)
