"""Regression checks for the real camera experiment."""
import csv
import tempfile
from pathlib import Path
import unittest
from zipfile import ZipFile

from fetch_photos import PREFIX, expected_photos, install, missing

import cv2 as cv
import numpy as np
from calibration import (
    DATA, OUTLIER, SAMPLE, SIZE, compare_models, evaluate,
    fit_camera, load_points, perspective_rms, photo_setting,
    read_image, read_manifest, redetect, undistort, verify_photo,
)


class TestCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit, cls.tests = load_points()
        cls.models = compare_models(cls.fit)

    def test_split_and_source(self):
        rows = read_manifest()
        self.assertEqual(len(rows), 217)
        names = (DATA / "image_list.txt").read_text().splitlines()
        self.assertEqual(len(names), 46)
        self.assertEqual(set(names), {r["file"] for r in rows if r["split"] == "fit"})
        self.assertEqual([r["file"] for r in rows if r["setting"] != "20MP_W"], [OUTLIER])
        self.assertEqual(photo_setting(DATA / "GoPro" / OUTLIER), "20MP_L")
        self.assertEqual(photo_setting(DATA / "GoPro" / SAMPLE), "20MP_W")
        self.assertFalse(set(self.tests) & set(names))
        for key, points in [("fit", self.fit), ("test", self.tests)]:
            self.assertEqual(set(points), {r["file"] for r in rows
                             if r["split"] == key and r["complete_board"] == "yes"})

    def test_bad_inputs(self):
        row = read_manifest()[0]
        with tempfile.TemporaryDirectory() as parent:
            with self.assertRaisesRegex(FileNotFoundError, "Missing"):
                verify_photo(parent, row)
            (Path(parent) / row["file"]).write_bytes(b"wrong image")
            with self.assertRaisesRegex(ValueError, "differs"):
                verify_photo(parent, row)

    def test_photo_installer(self):
        expected = expected_photos()
        self.assertEqual(len(expected), 46)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "single.zip"
            photo = DATA / "GoPro" / SAMPLE
            with ZipFile(archive, "w") as stream:
                stream.write(photo, PREFIX + SAMPLE)
                stream.writestr(PREFIX + OUTLIER, b"unverified")
                stream.writestr("../ignore-me", b"ignored")
            with self.assertRaisesRegex(ValueError, "Unexpected image"):
                install(archive, root, {SAMPLE: expected[SAMPLE], OUTLIER: expected[OUTLIER]})
            self.assertEqual(list(root.iterdir()), [archive])
            install(archive, root, {SAMPLE: expected[SAMPLE]})
            self.assertEqual(len(missing(root, expected)), 45)
            (root / SAMPLE).write_bytes(b"keep this file")
            with self.assertRaisesRegex(ValueError, "Move the existing"):
                missing(root, expected)
            self.assertEqual((root / SAMPLE).read_bytes(), b"keep this file")

    def test_detections(self):
        boards, reserved = redetect(DATA / "GoPro", fit_only=True)
        self.assertEqual(reserved, {})
        self.assertEqual(set(boards), set(self.fit))
        self.assertEqual(len(boards), 40)
        files = set((DATA / "image_list.txt").read_text().splitlines())
        missed = {f"image ({i}).JPG" for i in (6, 51, 61, 111, 136, 146)}
        self.assertEqual(files - set(boards), missed)
        for name, points in boards.items():
            # The endpoints can reverse on an unmarked checkerboard.
            ref = self.fit[name].reshape(-1, 2)
            self.assertLess(min(np.max(abs(points - ref)), np.max(abs(points[::-1] - ref))), 0.1)
        self.assertAlmostEqual(perspective_rms(boards[OUTLIER]), 0.234, delta=0.003)

    def test_fit_and_per_view(self):
        expected = {"all_default": 2.843, "kept_default": 1.392, "kept_rational": 0.305}
        for key, rms in expected.items():
            self.assertAlmostEqual(self.models[key].rms, rms, delta=0.002)
        with (DATA.parent / "reference" / "per_photo_error.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 40)
        for row in rows:
            for key, field in [("all_default", "error_all_40_px"), ("kept_default", "error_clean_39_px")]:
                errors = self.models[key].errors
                if row[field]:
                    self.assertAlmostEqual(errors[row["photo"]], float(row[field]), delta=0.002)
                else:
                    self.assertNotIn(row["photo"], errors)
        self.assertEqual(self.models["kept_default"].dist.size, 5)
        self.assertEqual(np.count_nonzero(self.models["kept_rational"].dist), 8)

    def test_held_out_views(self):
        for swap in [False, True]:
            rows = evaluate(self.models, self.tests, swap=swap)
            self.assertEqual(len(rows), 154)
            self.assertTrue(all(r["kept_rational"] < r["kept_default"] for r in rows))
            if not swap:
                for key, median in [("kept_default", 1.227), ("kept_rational", 0.297)]:
                    self.assertAlmostEqual(np.median([r[key] for r in rows]), median, delta=0.003)

    def test_coverage(self):
        from coverage_plot import coverage
        scores = evaluate(self.models, self.tests)
        limit, _, outside, fraction = coverage(self.fit, self.tests, scores)
        self.assertAlmostEqual(limit, 2585.1, delta=0.1)
        self.assertEqual(len(outside), 4)
        top = sorted(scores, key=lambda r: -r["kept_default"])[:4]
        self.assertEqual({r["file"] for r in outside}, {r["file"] for r in top})
        self.assertAlmostEqual(fraction, 0.9209, delta=0.001)

    def test_output(self):
        raw = read_image(DATA / "GoPro" / SAMPLE)
        result = undistort(raw, self.models["kept_default"])
        self.assertEqual(result.shape[1::-1], SIZE)
        self.assertGreater(float(cv.absdiff(result, raw).mean()), 1)

    def test_incomplete_input(self):
        with self.assertRaisesRegex(ValueError, "three"):
            fit_camera({})
        with self.assertRaisesRegex(ValueError, "inner corner"):
            fit_camera({**self.fit, OUTLIER: self.fit[OUTLIER][:-1]})


if __name__ == "__main__":
    unittest.main()
