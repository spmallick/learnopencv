"""Appearance and numerical regressions for the full-resolution fast preview."""

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from refocus import Renderer, fit_preview


class GaussianPreviewTests(unittest.TestCase):
    def preview(self, image, depth, **kwargs):
        return Renderer(image, depth, **kwargs)

    def two_planes(self):
        yy, xx = np.indices((48, 128))
        texture = ((xx // 2 + yy // 2) % 2 * 180 + 35).astype(np.uint8)
        image = np.repeat(texture[..., None], 3, axis=2)
        depth = np.full(texture.shape, 8.0, np.float32)
        depth[:, :64] = 1.0
        return image, depth

    def test_focused_checker_detail_is_not_downsampled(self):
        image, depth = self.two_planes()
        preview = self.preview(image, depth)
        result = preview.render(1, 12, 0)
        self.assertEqual(result.shape, image.shape)
        # Two-pixel texture is destroyed by the former shrink/enlarge path.
        # Focused viewer pixels must now retain their original values exactly.
        np.testing.assert_array_equal(result[8:40, 8:48], image[8:40, 8:48])
        self.assertLess(float(result[8:40, 88:120].std()), float(image.std()) * 0.1)

    def test_focused_foreground_cannot_color_the_far_blur(self):
        image = np.full((48, 128, 3), (255, 0, 0), np.uint8)
        image[:, :64] = (0, 0, 255)
        depth = np.full(image.shape[:2], 8.0, np.float32)
        depth[:, :64] = 1
        result = self.preview(image, depth).render(1, 15, 0)
        np.testing.assert_array_equal(result, image)

    def test_defocused_foreground_spreads_over_sharp_far_surface(self):
        image = np.full((48, 128, 3), (255, 0, 0), np.uint8)
        image[:, :64] = (0, 0, 255)
        depth = np.full(image.shape[:2], 8.0, np.float32)
        depth[:, :64] = 1
        result = self.preview(image, depth).render(0, 10, 0)
        self.assertGreater(int(result[24, 68, 2]), 70)
        self.assertGreater(int(result[24, 60, 0]), 70)
        self.assertGreaterEqual(int(result.max(axis=2).min()), 170)

    def test_sub_band_depth_changes_blur_continuously(self):
        _, xx = np.indices((40, 192))
        gray = np.rint(128 + 95 * np.sin(2 * np.pi * xx / 8)).astype(np.uint8)
        image = np.repeat(gray[..., None], 3, axis=2)
        inverse = np.repeat(np.array([0.008, 0.012, 0.016], np.float32), 64)
        depth = np.broadcast_to(1 / inverse, gray.shape).copy()
        result = self.preview(image, depth, depth_range=(1, np.inf)).render(0, 120, 0)
        amplitude = [result[10:30, i * 64 + 16:i * 64 + 48, 0].std() for i in range(3)]
        self.assertGreater(amplitude[0], amplitude[1] * 1.05)
        self.assertGreater(amplitude[1], amplitude[2] * 1.05)

    def test_constant_color_stays_constant_across_depth_roles(self):
        image = np.full((32, 64, 3), (79, 127, 201), np.uint8)
        inverse = np.broadcast_to(np.linspace(0.05, 1.0, 64), (32, 64)).copy()
        renderer = self.preview(image, 1 / inverse, depth_range=(1, np.inf))
        for focus in (0, 0.4, 1):
            np.testing.assert_array_equal(renderer.render(focus, 12, 0.025), image)

    def test_repeated_preview_is_deterministic(self):
        image, depth = self.two_planes()
        renderer = self.preview(image, depth)
        np.testing.assert_array_equal(renderer.render(0.4, 12, 0), renderer.render(0.4, 12, 0))

    def test_zero_blur_and_full_focus_are_independent_source_copies(self):
        image, depth = self.two_planes()
        renderer = self.preview(image, depth)
        for result in (renderer.render(0.4, 0, 0), renderer.render(0.4, 12, 1)):
            np.testing.assert_array_equal(result, image)
            self.assertFalse(np.shares_memory(result, image))
            self.assertFalse(np.shares_memory(result, renderer.image_bgr))

    def test_gaussian_point_spread_is_smooth_and_preserves_linear_energy(self):
        image = np.zeros((41, 41, 3), np.uint8)
        image[20, 20] = 255
        renderer = self.preview(image, np.ones((41, 41)), depth_range=(1, np.inf))
        result = renderer.render(0, 3, 0)
        profile = result[20, 20:, 0].astype(np.int16)
        self.assertTrue(np.all(np.diff(profile) <= 0))
        encoded = result[..., 0].astype(np.float64) / 255
        linear = np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)
        self.assertAlmostEqual(float(linear.sum()), 1.0, delta=0.08)

    def test_invalid_controls_fail_clearly(self):
        image, depth = self.two_planes()
        renderer = Renderer(image, depth)
        for args in ((-0.1, 12, 0), (1.1, 12, 0), (0.4, -1, 0),
                     (0.4, 8193, 0), (0.4, 12, -0.1), (0.4, 12, 1.1),
                     (np.nan, 12, 0), (0.4, np.inf, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                renderer.render(*args)


if __name__ == "__main__":
    unittest.main()
