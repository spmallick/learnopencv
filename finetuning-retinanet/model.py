import torchvision
import torch

from functools import partial
from pathlib import Path
from torchvision.models.detection import RetinaNet_ResNet50_FPN_V2_Weights
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from config import NUM_CLASSES, DEVICE


def create_model(num_classes=91, *, pretrained=True):
    """
    Creates a RetinaNet-ResNet50-FPN v2 model with optional COCO initialization.
    Replaces the classification head for the required number of classes.
    """
    # A complete local checkpoint already contains the backbone weights.
    weights = RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
    model = torchvision.models.detection.retinanet_resnet50_fpn_v2(
        weights=weights, weights_backbone=None
    )
    num_anchors = model.head.classification_head.num_anchors

    # Replace the classification head
    model.head.classification_head = RetinaNetClassificationHead(
        in_channels=256, num_anchors=num_anchors, num_classes=num_classes, norm_layer=partial(torch.nn.GroupNorm, 32)
    )
    return model


def load_inference_model():
    """Use the original demo checkpoint or the best checkpoint from train.py."""
    path = Path("outputs/best_model_79.pth")
    if not path.is_file():
        path = Path("outputs/best_model.pth")
    if not path.is_file():
        raise FileNotFoundError(
            "Expected outputs/best_model_79.pth or outputs/best_model.pth. "
            "Train the model or supply a compatible checkpoint first."
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = create_model(num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(DEVICE).eval()


if __name__ == "__main__":
    model = create_model(num_classes=NUM_CLASSES)
    print(model)
    # Total parameters:
    total_params = sum(p.numel() for p in model.parameters())
    print(f"{total_params:,} total parameters.")
    # Trainable parameters:
    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{total_trainable_params:,} training parameters.")
