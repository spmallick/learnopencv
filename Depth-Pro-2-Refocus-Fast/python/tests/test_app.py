"""Exercise the real headless CLI from an unrelated working directory."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from refocus import Renderer, fit_preview

APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(unittest.TestCase):
    def test_cli_exports_source_size_and_reports_selected_depth(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            yy, xx = np.indices((32, 64))
            gray = ((xx + yy) % 2 * 200 + 20).astype(np.uint8)
            image = np.repeat(gray[..., None], 3, axis=2)
            depth = np.full((32, 64), 4, np.float32)
            depth[:, :32] = 1
            cv.imwrite(str(directory / "input.png"), image)
            storage = cv.FileStorage(str(directory / "input.yml"), cv.FILE_STORAGE_WRITE)
            storage.write("depth", depth)
            storage.release()
            result = subprocess.run([sys.executable, str(APP), "--input", str(directory / "input.png"),
                                     "--depth", str(directory / "input.yml"), "--focus", "12", "16",
                                     "--output-dir", str(directory / "out"), "--no-display", "--validate"],
                                    cwd=directory, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("VALIDATION PASSED", result.stdout)
            self.assertEqual({p.name for p in (directory / "out").iterdir()},
                             {"refocused.png", "depth.png", "depth.yml", "report.json"})
            report = json.loads((directory / "out" / "report.json").read_text())
            self.assertEqual(report["focus"], 1.0)
            self.assertEqual(report["strength"], 7)
            self.assertEqual(report["focus_width"], 0.015)
            rendered = cv.imread(str(directory / "out" / "refocused.png"))
            self.assertEqual(rendered.shape, image.shape)
            np.testing.assert_array_equal(rendered[:, :20], image[:, :20])

    def test_preview_uses_source_bounds_and_preserves_infinite_sky(self):
        image = np.zeros((80, 120, 3), np.uint8)
        depth = np.full((80, 120), 4, np.float32)
        depth[:20] = np.inf
        depth[-1, -1] = 1
        source = Renderer(image, depth)
        small, resized, scale = fit_preview(image, depth, 48, 32)
        preview = Renderer(small, resized, source.depth_range)
        self.assertEqual(scale, 0.4)
        self.assertTrue(np.isposinf(resized[0, 0]))
        self.assertAlmostEqual(float(preview.inverse_depth[20, 20]), 0.25)
        self.assertEqual(preview.depth_range, source.depth_range)

    def test_bad_depth_and_focus_inputs_fail(self):
        image = np.zeros((8, 12, 3), np.uint8)
        for bad in (np.zeros((8, 12)), np.full((8, 12), np.nan), np.ones((9, 12))):
            with self.assertRaises(ValueError):
                Renderer(image, bad)
        renderer = Renderer(image, np.ones((8, 12)))
        for point in ((-1, 1), (12, 1), (1.2, 2), (True, 2)):
            with self.assertRaises(ValueError):
                renderer.sample_focus(*point)

    def test_invalid_cli_controls_are_rejected_before_inference(self):
        for option, value in (("--strength", "nan"), ("--strength", "-1"),
                              ("--focus-width", "inf"), ("--focus-width", "1.1")):
            result = subprocess.run([sys.executable, str(APP), option, value, "--no-display"],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(f"{option} must be", result.stderr)
            self.assertNotIn("Predicting depth", result.stdout)


if __name__ == "__main__":
    unittest.main()
