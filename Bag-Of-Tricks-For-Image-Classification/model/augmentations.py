import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2


class ImageTransform:
    """Adapt ImageFolder's PIL images to Albumentations in each loader worker."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image):
        return self.transforms(image=np.array(image))


def get_training_augmentation():
    augmentations_train = A.Compose(
        [
            A.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0)),
            A.HorizontalFlip(),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ],
    )
    return ImageTransform(augmentations_train)


def get_test_augmentation():
    augmentations_val = A.Compose(
        [
            A.SmallestMaxSize(256),
            A.CenterCrop(224, 224),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ],
    )
    return ImageTransform(augmentations_val)


def unnormalize(tensor):
    for channel, mean, std in zip(tensor, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)):
        channel.mul_(std).add_(mean)
    return tensor
