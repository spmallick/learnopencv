"""End-to-end checks. Live tests replace the HTTP client before exercising the request loop."""
import base64
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from batch import (annotate, box, correct_controls, counter_test, decode_job, diagnostics,
                   export, read_pixels, saved_plan, validate_export)
from inspect_batch import fingerprint, import_review, read_review, write_browser
from live import fetch, plan_folder


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = saved_plan()
        cls.batch = annotate(cls.plan)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_identity(self):
        b = self.batch
        self.assertEqual([j["count"] for j in b.jobs], [13, 1, 1, 1, 59, 36, 1])
        self.assertEqual([a.id for a in b.items], list(range(1, 113)))
        self.assertEqual({a.image_id for a in b.items if a.category_id == 1}, {1, 3})
        self.assertEqual([a.category_id for a in b.for_image(1)], [1]*13 + [2])
        self.assertEqual(box(b.items[13].mask), [396, 391, 119, 120])
        rows = diagnostics(b)
        self.assertEqual(sum(r["components"] > 1 for r in rows), 97)
        self.assertEqual([(r["id"], r["overlap_pixels"]) for r in rows if r["overlap_pixels"]],
                         [(1, 9), (4, 295), (11, 12), (14, 316)])

    def test_export_and_corruption(self):
        path = export(self.batch, self.out)
        db = validate_export(path, self.batch)
        self.assertEqual(sorted(db.getImgIds(catIds=[1])), [1, 3])
        with (path.parent / "review.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 112)
        original = json.loads(path.read_text())
        for field, value in [("category_id", 2), ("image_id", 4), ("id", 2),
                             ("bbox", [0, 1, 2, 3]), ("area", 1)]:
            doc = deepcopy(original)
            doc["annotations"][0][field] = value
            path.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                validate_export(path, self.batch)

    def test_controls(self):
        controls, errors = correct_controls(self.batch)
        self.assertEqual(len(controls.images), 2)
        self.assertEqual(len(controls.items), 37)
        self.assertEqual([sum(e[k] for e in errors[:-1]) for k in ("extra", "missed")],
                         [6887, 8678])
        scores = counter_test(self.batch, controls)
        self.assertEqual([sum(r[key] > 2*r["reference"] for r in scores)
                          for key in ("before", "after")], [26, 0])
        for key, value in (("iou", .97524466784), ("clean_iou", .98494439243)):
            self.assertAlmostEqual(np.mean([s[key] for s in scores]), value)
        db = validate_export(export(controls, self.out, "controls"), controls)
        self.assertEqual(db.anns[112]["area"], 155368)

    def test_invalid_inputs(self):
        for change in ({"image_id": 11}, {"category_id": 11}):
            bad = deepcopy(self.plan)
            bad["jobs"][0].update(change)
            with self.assertRaises(ValueError):
                annotate(bad)
        for mode in ("semantic", "alpha", "object"):
            with self.assertRaises(ValueError):
                decode_job(np.zeros((2, 4, 3), np.uint8), {"mode": mode}, (4, 4))

    def decisions(self):
        return dict(key=fingerprint(self.batch), version=1, decisions=[
            dict(id=a.id, area=int(a.mask.sum()), toggle=[], status="pending")
            for a in self.batch.items])

    def test_import_and_refuse_overlaps(self):
        doc = self.decisions()
        path = self.out / "decisions.json"
        path.write_text(json.dumps(doc))
        self.assertIsNone(import_review(self.batch, path, self.out))
        doc["decisions"][13]["status"] = "accept"
        doc["decisions"][14].update(status="accept", toggle=[0], area=85272)
        path.write_text(json.dumps(doc))
        selected = json.loads(import_review(self.batch, path, self.out).read_text())
        self.assertEqual([(r["id"], r["area"]) for r in selected["annotations"]],
                         [(14, 8146), (15, 85272)])
        self.assertEqual([r["id"] for r in selected["images"]], [1, 2])
        doc["decisions"][3]["status"] = "accept"
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            read_review(self.batch, path)

    def test_bad_decisions(self):
        path = self.out / "bad.json"
        original = self.decisions()
        for change in ({"id": 4}, {"toggle": [1, 1]}, {"toggle": [-1]}, {"area": -1}):
            row = deepcopy(original)
            row["decisions"][0].update(status="accept", **change)
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                read_review(self.batch, path)
        original["key"] = "wrong"
        path.write_text(json.dumps(original))
        with self.assertRaises(ValueError):
            read_review(self.batch, path)

    def test_dry_run_and_cache(self):
        root = self.out / "input"
        root.mkdir()
        for name in ["a.png", "b.png"]:
            self.assertTrue(cv2.imwrite(str(root / name), np.full((64, 64, 3), 125, np.uint8)))
        sample = plan_folder(root, ["disk", "ring"], self.batch.images[5]["credit"])
        cache = self.out / "cache"
        # Simulated responses test the transport and absence handling, never article results.
        mask = np.zeros((64, 64, 3), np.uint8)
        mask[12:30, 10:20] = (0, 0, 255)
        painted = cv2.imencode(".png", mask)[1].tobytes()
        empty = cv2.imencode(".png", np.zeros_like(mask))[1].tobytes()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "local-test"}), patch("generate.requests.post") as post:
            self.assertEqual(len(fetch(sample, cache)), 4)
            with self.assertRaises(ValueError):
                fetch(sample, cache, send=True, limit=3)
            post.assert_not_called()
            post.return_value.status_code = 200
            post.return_value.json.side_effect = [
                dict(steps=[dict(type="model_output", content=[
                    dict(type="image", data=base64.b64encode(data).decode("ascii"))])])
                for data in (painted, empty, empty, empty)]
            self.assertTrue(all(r[-1] == "cached" for r in fetch(sample, cache, send=True, limit=4)))
            fetch(sample, cache, send=True, limit=0)
            self.assertEqual(post.call_count, 4)
            sample["jobs"][0]["spec"]["prompt"] += " new"
            with self.assertRaisesRegex(ValueError, "Stale response"):
                fetch(sample, cache)
            sample["jobs"][0]["spec"]["prompt"] = sample["jobs"][0]["spec"]["prompt"][:-4]
        b = annotate(sample, root=cache)
        self.assertEqual([j["count"] for j in b.jobs], [1, 0, 0, 0])
        self.assertEqual(len(b.for_image(2)), 0)
        self.assertEqual(box(b.items[0].mask), [10, 12, 10, 18])
        self.assertEqual(len(validate_export(export(b, self.out), b).imgs), 2)
        self.assertTrue(write_browser(b, self.out).is_file())


if __name__ == "__main__":
    unittest.main()
