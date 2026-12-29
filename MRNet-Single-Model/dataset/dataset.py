import os
import pandas as pd
import numpy as np

import torch
import torch.utils.data as data

from torchvision import transforms

INPUT_DIM = 224
MAX_PIXEL_VAL = 255
MEAN = 58.09
STDDEV = 49.73

# Treat the slices as channels while sampling the geometry. Calling a random
# transform separately for each slice would misalign the volume.
_plane_geometry = transforms.Compose([
    transforms.RandomRotation(25, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomAffine(0, translate=(0.11, 0.11),
                            interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomHorizontalFlip(p=0.5),
])


def _augment_plane(image):
    """Apply one transform per plane, then make three channels for AlexNet."""
    volume = _plane_geometry(torch.as_tensor(image, dtype=torch.float32))
    return volume.unsqueeze(1).repeat(1, 3, 1, 1)


class MRData():
    """This class used to load MRnet dataset from `./images` dir
    """

    def __init__(self,task = 'acl', train = True, transform = None, weights = None):
        """Initialize the dataset
        Args:
            plane : along which plane to load the data
            task : for which task to load the labels
            train : whether to load the train or val data
            transform : which transforms to apply
            weights (Tensor) : Give wieghted loss to postive class eg. `weights=torch.tensor([2.223])`
        """
        # Define the three planes to use
        self.planes=['axial', 'coronal', 'sagittal']
        # Initialize the records as None
        self.records = None
        # an empty dictionary
        self.image_path={}
        
        # If we are in training loop
        if train:
            # Read data about patient records
            self.records = pd.read_csv('./images/train-{}.csv'.format(task),header=None, names=['id', 'label'])

            for plane in self.planes:
                # For each plane, specify the image path
                self.image_path[plane] = './images/train/{}/'.format(plane)
        else:
            # If we are in testing loop
            # don't use any transformation
            transform = None
            # Read testing/validation data (patients records)
            self.records = pd.read_csv('./images/valid-{}.csv'.format(task),header=None, names=['id', 'label'])
            
            for plane in self.planes:
                # Read path of images for each plane
                self.image_path[plane] = './images/valid/{}/'.format(plane)

        # Initialize the transformation to apply on images
        self.transform = transform 

        # Append 0s to the patient record id
        self.records['id'] = self.records['id'].map(
            lambda i: '0' * (4 - len(str(i))) + str(i))
        # empty dictionary
        self.paths={}
        for plane in self.planes:
            # Get paths of numpy data files for each plane
            self.paths[plane] = [self.image_path[plane] + filename +
                          '.npy' for filename in self.records['id'].tolist()]

        # Convert labels from Pandas Series to a list
        self.labels = self.records['label'].tolist()

        # Total positive cases
        pos = sum(self.labels)
        # Total negative cases
        neg = len(self.labels) - pos

        # Find the wieghts of pos and neg classes
        if weights:
            self.weights = torch.FloatTensor(weights)
        else:
            self.weights = torch.FloatTensor([neg / pos])
        
        print('Number of -ve samples : ', neg)
        print('Number of +ve samples : ', pos)
        print('Weights for loss is : ', self.weights)

    def __len__(self):
        """Return the total number of images in the dataset."""
        return len(self.records)

    def __getitem__(self, index):
        """
        Returns `(images,labels)` pair
        where images is a list of three planes and the label is a single binary target.
        """
        img_raw = {}
        
        for plane in self.planes:
            # Load raw image data for each plane
            img_raw[plane] = np.load(self.paths[plane][index])
            # Resize the image loaded in the previous step
            img_raw[plane] = self._resize_image(img_raw[plane])
            
        label = self.labels[index]
        # Convert label to 0 and 1
        if label == 1:
            label = torch.FloatTensor([1])
        elif label == 0:
            label = torch.FloatTensor([0])

        # Return a list of three images for three planes and the label of the record
        return [img_raw[plane] for plane in self.planes], label

    def _resize_image(self, image):
        """Return a [slices, 3, 224, 224] tensor for one imaging plane."""
        if image.ndim != 3 or min(image.shape[-2:]) < INPUT_DIM:
            raise ValueError("Expected a stack of slices at least 224 by 224 pixels")
        # An explicit end index also works for an already cropped volume.
        top = (image.shape[1] - INPUT_DIM) // 2
        left = (image.shape[2] - INPUT_DIM) // 2
        image = image[:, top:top + INPUT_DIM, left:left + INPUT_DIM]

        # Preserve the study-wide intensity scale, including for constant scans.
        low = np.min(image)
        span = float(np.max(image)) - float(low)
        if span:
            image = (image.astype(np.float64) - low) / span * MAX_PIXEL_VAL
        else:
            image = np.zeros_like(image, dtype=np.float64)
        image = (image - MEAN) / STDDEV
        if self.transform is not None:
            return torch.as_tensor(self.transform(image), dtype=torch.float32)
        return torch.as_tensor(image, dtype=torch.float32).unsqueeze(1).repeat(1, 3, 1, 1)


def load_data(task: str, num_workers: int = 11):
    print('Loading Train Dataset of {} task...'.format(task))
    # Load training dataset
    train_data = MRData(task, train=True, transform=_augment_plane)
    train_loader = data.DataLoader(
        train_data, batch_size=1, num_workers=num_workers, shuffle=True
    )

    print('Loading Validation Dataset of {} task...'.format(task))
    # Load validation dataset
    val_data = MRData(task, train=False)
    val_loader = data.DataLoader(
        val_data, batch_size=1, num_workers=num_workers, shuffle=False
    )

    return train_loader, val_loader, train_data.weights, val_data.weights
