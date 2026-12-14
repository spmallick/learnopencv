"""Offline tests for the downloadable tutorial. No requests are sent."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from pycocotools import mask as coco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate
from annotate import ROOT, TASKS, bundled_raw, polygons, rle, run
from controls import ring
from masks import align, decode, difference, external_fill, nearest_labels, read_image
from study import analyze, replay, verify_inputs


class Tutorial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.out = Path(cls.tmp.name)
        cls.ids, cls.reports = replay(cls.out)
        cls.metrics, cls.pan = analyze(cls.ids, cls.reports, cls.out)

    def test_files(self):
        self.assertEqual(verify_inputs(), 38)
        self.assertEqual(len(TASKS), 21)
        for task, spec in TASKS.items():
            original = read_image(ROOT / "inputs" / spec["image"])
            self.assertEqual(self.ids[task].shape, original.shape[:2])
            for filename in ("ids.png", "overlay.png", "review.png"):
                self.assertEqual(
                    read_image(self.out / task / filename).shape[:2], original.shape[:2]
                )

    def test_bag(self):
        bag = self.metrics["bag"]
        self.assertEqual(bag["area"], 8185)
        self.assertEqual(
            [d["pixels"] for d in bag["overlaps"].values()], [8165, 631, 660, 231, 383, 126, 276]
        )
        self.assertEqual([d["patch"] for d in bag["overlaps"].values()], [400] + [0] * 6)
        self.assertAlmostEqual(bag["box_comparison"]["iou"], 0.97006571)
        self.assertEqual(self.metrics["absent"], 0)

    def test_recorded_api_mask(self):
        path = ROOT / "api-example" / "referring.png"
        record = json.loads(path.with_suffix(".json").read_text())
        self.assertEqual(record["spec"], TASKS["referring"])
        self.assertEqual(record["model"], generate.MODEL)
        self.assertEqual(record["shape"], list(read_image(path).shape))
        saved = self.out / "api"
        ids, report = run("referring", saved, raw=path)
        diff = difference(self.ids["referring"], ids)
        self.assertEqual((diff["before"], diff["after"]), (8185, 8146))
        self.assertEqual((diff["added"], diff["lost"]), (172, 211))
        self.assertEqual(difference(ids, external_fill(ids))["added"], 87)
        self.assertIn("skipped", report["polygon_audit"][1])
        self.assertFalse((saved / "referring" / "jaipur.txt").exists())
        annotation = json.loads((saved / "referring" / "coco-rle.json").read_text())["annotations"][0]
        np.testing.assert_array_equal(coco.decode(annotation["segmentation"]), ids)

    def test_woodland(self):
        from pairs import PROBES, rescore
        for name in ("logs", "forest"):
            split = name + "_split"
            reference = self.metrics["wood"][name]
            blocked = self.metrics["wood"][split]
            self.assertEqual(TASKS[name]["prompt"], TASKS[split]["prompt"])
            self.assertEqual(reference["same"], 10)
            self.assertEqual(blocked["same"], 10)
            self.assertEqual(blocked["separate"], 10)
            self.assertEqual(blocked["wrong_matches"], 0)
            self.assertEqual(blocked["wrong_pairs"], 90)
            self.assertEqual(blocked["band_foreground"], 0)
            self.assertEqual(blocked["isolated"], 7 if name == "logs" else 10)
            self.assertEqual(reference["distinct"], 47 if name == "logs" else 10)
            self.assertEqual(blocked["distinct"], 43 if name == "logs" else 10)
            for key in (name, split):
                meta = json.loads(bundled_raw(key).with_suffix(".json").read_text())
                self.assertEqual(meta["spec"], TASKS[key])
                finer = rescore(key, bundled_raw(key), 16)
                self.assertEqual(finer["distinct"], 49 if name == "logs" else 10)
                self.assertEqual(finer["same"], len(PROBES[name]["pairs"]))
                if key == split:
                    self.assertEqual(finer["separate"], 10)

    def test_false_bridges_and_reused_colors(self):
        from pairs import score
        probes = dict(pairs=[[[5, 5], [5, 17]], [[15, 5], [15, 17]]],
                      others=[], bands=[[9, 14]])
        ids = np.zeros((23, 24), np.uint8)
        ids[:, 3:8] = 1
        ids[:, 13:18] = 2
        self.assertEqual(score(ids, probes)["separate"], 0)
        ids[9:14] = 0
        self.assertEqual(score(ids, probes)["isolated"], 2)
        ids[ids == 2] = 1
        reused = score(ids, probes)
        self.assertEqual((reused["isolated"], reused["wrong_matches"]), (0, 2))
        ids[14:, 13:18] = 0
        self.assertEqual(score(ids, probes)["missed"], 1)

    def test_hair_matte(self):
        from matting import composite

        raw = read_image(bundled_raw("hair"))
        self.assertEqual(raw.shape, (1088, 920, 4))
        folder = self.out / "hair"
        alpha = raw[:, :, 3]
        np.testing.assert_array_equal(read_image(folder / "alpha.png"), alpha)
        self.assertEqual(self.ids["hair"].shape, (1024, 866))
        np.testing.assert_array_equal(self.ids["hair"], align((alpha >= 128).astype(np.uint8), (1024, 866)))
        crop = alpha[585:785, :300]
        stats = self.metrics["hair"]
        self.assertEqual(stats["pixels"], crop.size)
        self.assertEqual(stats["partially_opaque"], 33203)
        self.assertEqual(stats["kept_at_threshold"], {"64": 20936, "128": 16201, "192": 11405})
        soft = read_image(folder / "soft.png")
        hard = read_image(folder / "hard.png")
        np.testing.assert_array_equal(soft, composite(raw))
        np.testing.assert_array_equal(hard, composite(raw, threshold=128))
        self.assertTrue(np.any(soft != hard))
        # Fully transparent and fully opaque pixels must be unaffected by thresholding.
        fixed = (alpha == 0) | (alpha == 255)
        np.testing.assert_array_equal(soft[fixed], hard[fixed])

    def test_blending(self):
        from matting import composite

        bgra = np.array([[[255, 255, 255, a] for a in (0, 64, 127, 128, 255)]], np.uint8)
        np.testing.assert_array_equal(composite(bgra, (0, 0, 0))[0, :, 0], bgra[0, :, 3])
        np.testing.assert_array_equal(composite(bgra, (0, 0, 0), 128)[0, :, 0], [0, 0, 0, 255, 255])
        np.testing.assert_array_equal(composite(bgra, (255, 255, 255)), bgra[:, :, :3])
        self.assertRaises(ValueError, composite, bgra[:, :, :3])
        self.assertRaises(ValueError, composite, bgra, threshold=256)

    def test_color_order(self):
        labels, dist = nearest_labels(
            np.array([[[254, 0, 0], [0, 0, 253], [3, 0, 0]]], np.uint8), [[255, 0, 0], [0, 0, 255]]
        )
        np.testing.assert_array_equal(labels, [[1, 2, 0]])
        np.testing.assert_array_equal(dist, [[1, 2, 3]])
        self.assertRaises(ValueError, nearest_labels, np.zeros((1, 1, 3)), [[0, 0, 0]])

    def test_controls(self):
        np.testing.assert_array_equal(ring()[0], read_image(ROOT / "inputs" / "ring.png"))
        self.assertEqual(self.metrics["visible"]["added"], 134)
        self.assertEqual(self.metrics["visible"]["lost"], 262)
        self.assertEqual(self.metrics["amodal"]["added"], 286)
        self.assertEqual(self.metrics["amodal"]["lost"], 401)
        self.assertEqual(self.metrics["dense"]["16"]["unique_nonzero"], 36)
        self.assertEqual(self.metrics["dense"]["48"]["unique_nonzero"], 32)
        self.assertTrue(np.all(self.ids["semantic"][self.pan > 1] == 1))
        self.assertTrue(np.all(self.ids["instances"][self.pan == 1] == 0))

    def test_outer_contour(self):
        raw = read_image(bundled_raw("bicycle"))
        m, _, _ = decode(raw, TASKS["bicycle"])
        d = difference(m, external_fill(m))
        self.assertEqual((d["before"], d["after"], d["lost"]), (126603, 287060, 0))
        self.assertIsNone(polygons(m, 1)[0])
        self.assertFalse((self.out / "bicycle" / "bicycle.txt").exists())

    def test_exported_coco(self):
        for task, spec in TASKS.items():
            file = self.out / task / "coco-rle.json"
            if spec["mode"] in ("semantic", "binary"):
                self.assertFalse(file.exists())
                continue
            data = json.loads(file.read_text())
            restored = np.zeros_like(self.ids[task])
            for annotation in data["annotations"]:
                m = coco.decode(annotation["segmentation"])
                restored[m > 0] = annotation["id"]
                self.assertEqual(list(cv2.boundingRect(m)), annotation["bbox"])
                self.assertEqual(int(m.sum()), annotation["area"])
            np.testing.assert_array_equal(restored, self.ids[task])
        self.assertTrue((self.out / "referring" / "jaipur.txt").exists())
        self.assertEqual(self.metrics["bag_polygons"]["coco_polygon"]["lost"], 225)

    def test_disconnected(self):
        m = np.zeros((25, 27), np.uint8)
        m[2:9, 1:7] = 1
        m[12:20, 10:24] = 1
        m[13:15, 18:20] = 0
        self.assertIsNone(polygons(m, 1)[0])
        np.testing.assert_array_equal(coco.decode(rle(m)), m)

    def test_guardrails(self):
        self.assertRaises(ValueError, align, np.zeros((2, 4), np.uint8), (5, 5))
        self.assertRaises(FileNotFoundError, read_image, self.out / "missing.png")
        self.assertRaises(ValueError, decode, read_image(bundled_raw("binary")), TASKS["bicycle"])
        self.assertRaises(FileExistsError, run, "bicycle", self.out)

    def test_cli(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "annotate.py"), "referring", "--out", "cli"],
            cwd=self.out,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("8185", r.stdout)
        r = subprocess.run(
            [sys.executable, str(ROOT / "generate.py"), "visible"],
            cwd=self.out,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("Dry run", r.stdout)

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-only"})
    @patch("generate.requests.post")
    def test_response_parsing_without_network(self, post):
        # A fixture tests encoding and parsing only. It says nothing about live access.
        import base64

        expected = (ROOT / "inputs" / "ring.png").read_bytes()
        part = dict(type="image", data=base64.b64encode(expected).decode("ascii"))
        response = post.return_value
        response.ok = True
        response.json.return_value = dict(
            steps=[dict(type="thought", content=[part]), dict(type="model_output", content=[part])]
        )
        p = generate.generate("fixture", TASKS["visible"], ROOT / "inputs" / "ring.png", self.out)
        self.assertEqual(p.read_bytes(), expected)
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "gemini-nano-banana-3")
        self.assertEqual(payload["response_format"]["mime_type"], "image/png")
        self.assertNotIn("test-only", p.with_suffix(".json").read_text())
        response.ok = False
        response.status_code = 429
        with self.assertRaisesRegex(RuntimeError, "429"):
            generate.get_png(payload)


if __name__ == "__main__":
    unittest.main()
