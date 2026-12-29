import torch
from pytorch_lightning import (
    Trainer,
    seed_everything,
)
from pytorch_lightning.callbacks import ModelCheckpoint
from torchvision.models import (
    ResNet18_Weights,
    resnet18,
    resnet50,
)

from model.model import (
    LitFood101,
    LitFood101KD,
)
from utils.args import get_program_level_args


def main():
    parser = get_program_level_args()
    parser = LitFood101.add_model_specific_args(parser)
    # Keep the tutorial's original options while using Lightning 2's Trainer.
    parser.add_argument("--gpus", type=int, help="GPU count, 0 for CPU, -1 for all GPUs")
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--devices", default="1")
    parser.add_argument("--max_epochs", "--max-epochs", type=int, default=40)
    parser.add_argument("--amp_level", "--amp-level", choices=["O0", "O1", "O2", "O3"], default="O0")
    parser.add_argument("--precision", help="Lightning precision, e.g. 32-true or 16-mixed")
    parser.add_argument("--default_root_dir", "--default-root-dir")
    parser.add_argument("--log_every_n_steps", type=int, default=50)
    parser.add_argument("--fast_dev_run", action="store_true")
    args = parser.parse_args()
    if args.evaluate and not args.checkpoint:
        parser.error("--evaluate requires --checkpoint")
    if args.gpus is not None:
        args.accelerator = "gpu" if args.gpus else "cpu"
        args.devices = args.gpus or 1

    seed_everything(args.seed, workers=True)
    checkpoint_callback = ModelCheckpoint(monitor="avg_val_acc", mode="max")
    trainer = Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        max_epochs=args.max_epochs,
        default_root_dir=args.default_root_dir,
        log_every_n_steps=args.log_every_n_steps,
        fast_dev_run=args.fast_dev_run,
        deterministic=True,
        benchmark=False,
        callbacks=[checkpoint_callback],
        precision=args.precision or ("32-true" if args.amp_level == "O0" else "16-mixed"),
    )

    weights = None if args.evaluate else ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    if args.use_knowledge_distillation:
        teacher_model = resnet50(weights=None)
        model = LitFood101KD(model, teacher_model, args)
    else:
        model = LitFood101(model, args)

    if args.evaluate:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        trainer.test(model)
        return 0

    trainer.fit(model)

    trainer.test(model, ckpt_path=None if args.fast_dev_run else "best")


if __name__ == "__main__":
    main()
