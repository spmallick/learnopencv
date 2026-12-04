"""Exercise the real runners offline; no credential or network access is needed."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import requests


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code"))
import vlm1_batch as batch
import vlm1_detect as detector


def response_for(payload, status=200, content=None):
    response = requests.Response()
    response.status_code = status
    response._content = content if content is not None else json.dumps(payload).encode()
    response.headers["Content-Type"] = "application/json"
    return response


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.image = self.root / "scene.png"
        Image.new("RGB", (100, 80), "navy").save(self.image)
        self.payload = {
            "images": [{"shape": [80, 100], "results": [{
                "name": "snowman", "class": 0,
                "box": {"x1": 10, "y1": 12, "x2": 60, "y2": 70},
            }]}]
        }

    def tearDown(self):
        self.temporary.cleanup()

    def run_single(self, response):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {"ULTRALYTICS_API_KEY": "test-key"}), \
             patch.object(detector.requests, "post", return_value=response) as send, \
             contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = detector.main([
                "--image", str(self.image), "--classes", "snowman",
                "--output-dir", str(self.root / "runs"),
            ])
        runs = list((self.root / "runs").iterdir())
        self.assertEqual(len(runs), 1)
        return code, runs[0], send, stdout.getvalue() + stderr.getvalue()

    def test_success_preserves_raw_response_and_exact_upload(self):
        raw = json.dumps(self.payload, separators=(",", ":")).encode()
        source_hash = hashlib.sha256(self.image.read_bytes()).hexdigest()
        code, run, send, _ = self.run_single(response_for(self.payload, content=raw))
        self.assertEqual(code, 0)
        self.assertEqual((run / "vlm-4b.response.json").read_bytes(), raw)
        sent = send.call_args.kwargs
        self.assertEqual(sent["data"], [("model", "vlm-4b"), ("classes", "snowman")])
        self.assertFalse(sent["allow_redirects"])
        self.assertEqual((run / "input.upload.jpg").read_bytes(), sent["files"]["file"][1])
        metadata = json.loads((run / "vlm-4b.run.json").read_text())
        self.assertEqual(metadata["source_sha256"], source_hash)
        self.assertEqual(metadata["uploaded_sha256"], hashlib.sha256(sent["files"]["file"][1]).hexdigest())
        self.assertEqual(hashlib.sha256(self.image.read_bytes()).hexdigest(), source_hash)
        with Image.open(run / "vlm-4b.annotated.jpg") as result:
            self.assertEqual(result.size, (100, 80))
        self.assertEqual(send.call_count, 1)

    def test_successful_empty_response_draws_no_invented_box(self):
        payload = {"images": [{"shape": [80, 100], "results": []}]}
        code, run, _, output = self.run_single(response_for(payload))
        self.assertEqual(code, 0)
        self.assertIn("0 boxes", output)
        self.assertEqual(json.loads((run / "vlm-4b.response.json").read_text()), payload)
        image = Image.new("RGB", (10, 10), "green")
        self.assertEqual(detector.draw_detections(image, []).tobytes(), image.tobytes())

    def test_malformed_response_is_retained_but_never_drawn(self):
        self.payload["images"][0]["results"][0]["box"]["x2"] = 101
        code, run, _, output = self.run_single(response_for(self.payload))
        self.assertEqual(code, 1)
        self.assertIn("outside", output)
        self.assertTrue((run / "vlm-4b.response.json").is_file())
        self.assertFalse((run / "vlm-4b.annotated.jpg").exists())

    def test_http_failure_redacts_key_and_does_not_retry(self):
        code, run, send, output = self.run_single(response_for({}, 429, b"echo test-key"))
        self.assertEqual(code, 1)
        self.assertEqual(send.call_count, 1)
        self.assertNotIn("test-key", output)
        self.assertEqual((run / "vlm-4b.error-response.txt").read_bytes(), b"echo [REDACTED_KEY]")
        self.assertFalse((run / "vlm-4b.response.json").exists())

    def test_dimension_and_class_mismatches_are_rejected(self):
        for change in ("shape", "index", "name", "nan", "boolean"):
            payload = copy.deepcopy(self.payload)
            entry = payload["images"][0]
            detection = entry["results"][0]
            if change == "shape":
                entry["shape"] = [100, 80]
            elif change == "index":
                detection["class"] = 1
            elif change == "name":
                detection["name"] = "Santa"
            elif change == "nan":
                detection["box"]["x1"] = float("nan")
            else:
                detection["class"] = True
            with self.subTest(change=change), self.assertRaises(ValueError):
                detector.detections_from_response(payload, (100, 80), ["snowman"])

    def test_orientation_and_resize_preserve_source_file(self):
        path = self.root / "oriented.jpg"
        source = Image.new("RGB", (40, 20), "red")
        exif = source.getexif()
        exif[274] = 6
        source.save(path, exif=exif)
        original = path.read_bytes()
        image, upload = detector.prepare_image(path, 20)
        self.assertEqual(image.size, (10, 20))
        self.assertEqual(path.read_bytes(), original)
        metadata = detector.preparation_metadata(image, 20)
        self.assertEqual(metadata["source_size"], [40, 20])
        self.assertEqual(metadata["oriented_size"], [20, 40])
        self.assertTrue(metadata["resized"])
        with Image.open(io.BytesIO(upload)) as result:
            self.assertEqual(result.size, (10, 20))

    def test_batch_distinguishes_failure_from_successful_zero(self):
        plan = self.root / "plan.json"
        plan.write_text(json.dumps([
            {"case_id": "empty", "image_id": "scene", "image_file": "scene.png", "classes": ["snowman"]},
            {"case_id": "limited", "image_id": "scene", "image_file": "scene.png", "classes": ["Santa"]},
            {"case_id": "unrun", "image_id": "scene", "image_file": "scene.png", "classes": ["reindeer"]},
        ]))
        empty = response_for({"images": [{"shape": [80, 100], "results": []}]})
        limited = response_for({}, 429, b"try later")
        with patch.dict(os.environ, {"ULTRALYTICS_API_KEY": "test-key"}), \
             patch.object(detector.requests, "post", side_effect=[empty, limited]) as send, \
             patch.object(batch.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = batch.main(["--plan", str(plan), "--image-dir", str(self.root), "--output-dir", str(self.root / "batch")])
        self.assertEqual(code, 1)
        self.assertEqual(send.call_count, 2)
        summary_path = next((self.root / "batch").glob("*/summary.json"))
        summary = json.loads(summary_path.read_text())
        self.assertFalse(summary["all_requests_completed"])
        self.assertEqual(summary["successful_responses"], 1)
        self.assertEqual(summary["records"][0]["box_count"], 0)
        self.assertEqual(summary["records"][1]["status"], "error")
        self.assertIsNone(summary["records"][1]["box_count"])
        self.assertEqual([r["case_id"] for r in summary["records"]], ["empty", "limited"])

    def test_plan_rejects_traversal_and_duplicate_case_ids(self):
        path = self.root / "plan.json"
        case = {"case_id": "one", "image_id": "scene", "classes": ["snowman"], "image_file": "../scene.png"}
        path.write_text(json.dumps([case]))
        with self.assertRaises(ValueError):
            batch.load_cases(path)
        case["image_file"] = "scene.png"
        path.write_text(json.dumps([case, case]))
        with self.assertRaises(ValueError):
            batch.load_cases(path)

    def test_help_runs_from_an_unrelated_directory(self):
        for script in ("vlm1_detect.py", "vlm1_batch.py", "build_comparison_figures.py", "summarize_snowman_forms.py", "validate_evidence.py", "render_article.py"):
            with self.subTest(script=script):
                result = subprocess.run([sys.executable, str(PROJECT / "code" / script), "--help"], cwd=self.root, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)


if __name__ == "__main__":
    unittest.main()
