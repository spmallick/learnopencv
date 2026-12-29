"""Check the detector transforms from the bundled PaddleOCR directory."""

import unittest
from pathlib import Path

import numpy as np
import yaml

from ppocr.data.imaug import IaaAugment, create_operators, transform


class TextGeometryTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((120, 120, 3), dtype=np.uint8)
        self.image[30:50, 20:60] = 255
        self.polys = np.array([[[20, 30], [60, 30], [60, 50], [20, 50]]], dtype=np.float32)

    def example(self):
        return {"image": self.image.copy(), "polys": self.polys.copy(), "texts": ["word"]}

    def check_alignment(self, output, tolerance):
        rows, cols = np.nonzero(output["image"][:, :, 0] > 127)
        # Convert the inclusive last pixel to an exclusive box edge.
        observed = [cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]
        polygon = output["polys"][0]
        expected = np.concatenate([polygon.min(axis=0), polygon.max(axis=0)])
        np.testing.assert_allclose(observed, expected, atol=tolerance)
        self.assertEqual(output["texts"], ["word"])

    def test_known_transforms(self):
        for name, value in [("Fliplr", 1), ("Affine", 90), ("Affine", -90),
                            ("Resize", 0.5), ("Resize", 1.5)]:
            with self.subTest(name=name, value=value):
                self.check_alignment(IaaAugment([[name, value]])(self.example()), 1e-5)

    def test_empty_polygons(self):
        data = self.example()
        data["polys"] = self.polys[:0]
        self.assertEqual(IaaAugment()(data)["polys"].shape, (0, 4, 2))

    def test_detection_configs(self):
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        np.random.seed(12)
        configs = Path(__file__).resolve().parents[1] / "configs"
        count = 0
        for path in sorted(configs.rglob("*.yml")):
            text = path.read_text(encoding="utf-8")
            if "IaaAugment" not in text:
                continue
            training = yaml.safe_load(text)["Train"]["dataset"]["transforms"]
            for config in training:
                if "IaaAugment" in config:
                    ops = create_operators([config])
                    with self.subTest(config=path.name):
                        # Resampling a rotated, antialiased edge can shift its
                        # thresholded pixel boundary by a few output pixels.
                        for _ in range(8):
                            self.check_alignment(transform(self.example(), ops), 3)
                    count += 1
        self.assertGreater(count, 0)


if __name__ == "__main__":
    unittest.main()
