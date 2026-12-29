"""Exercise the MRI transforms without a patient dataset or model download."""

import unittest

import numpy as np
import torch

from dataset.dataset import MEAN, STDDEV, MRData, _augment_plane


class PlaneTests(unittest.TestCase):
    def setUp(self):
        # The constructor reads external CSV files. Only the image transform is
        # needed to check the validation crop and intensity scale.
        self.data = MRData.__new__(MRData)
        self.data.transform = None

    def test_geometry_is_shared_across_slices_and_channels(self):
        image = np.zeros((3, 224, 224), dtype=np.float32)
        image[:, 50:120, 65:85] = 1
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            plane = _augment_plane(image)
        self.assertEqual(plane.shape, (3, 3, 224, 224))
        self.assertGreater(plane.max().item(), 0)
        self.assertFalse(torch.equal(plane[0, 0], torch.from_numpy(image[0])))
        torch.testing.assert_close(plane, plane[0, 0].expand_as(plane), rtol=0, atol=0)

    def test_validation_center_crop(self):
        image = np.zeros((2, 256, 256), dtype=np.uint8)
        image[:, 16:32, 16:24] = 255
        image[0, 0, 0] = 50
        result = self.data._resize_image(image)
        expected = (image[:, 16:-16, 16:-16].astype(np.float32) - MEAN) / STDDEV
        self.assertEqual(result.shape, (2, 3, 224, 224))
        torch.testing.assert_close(result[:, 0], torch.from_numpy(expected))

    def test_flat_and_precropped_data(self):
        result = self.data._resize_image(np.ones((1, 224, 224), dtype=np.uint8))
        self.assertEqual(result.shape, (1, 3, 224, 224))
        self.assertTrue(torch.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()
