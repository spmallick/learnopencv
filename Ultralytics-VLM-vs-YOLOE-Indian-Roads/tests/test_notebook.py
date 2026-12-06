"""Run the maintained notebook's actual preparation, parsing and export code offline."""

from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import stat
import tempfile
import time
import unittest
from unittest.mock import patch
import warnings
import zipfile

import cv2
import numpy as np
import requests


PROJECT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((PROJECT / "ultralytics_vlm_vs_yoloe.ipynb").read_text())


def source(index):
    return "".join(NOTEBOOK["cells"][index]["source"])


def definitions(index, namespace):
    tree = ast.parse(source(index))
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))]
    exec(compile(tree, f"notebook-cell-{index}", "exec"), namespace)


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.out = self.root / "out"
        self.out.mkdir()
        self.ns = {"Path": Path, "OUT_DIR": self.out, "API_KEY": "unit-test-secret", "API_URL": "https://api.ultralytics.com/v1/predict", "cv2": cv2, "hashlib": hashlib}
        definitions(10, self.ns)
        definitions(12, self.ns)
        self.fixtures = PROJECT / "tests/fixtures"
        self.provenance = json.loads((self.fixtures / "provenance.json").read_text())
        self.ns["PREP_META"] = {str(self.fixtures / "input.upload.jpg"): {"uploaded_sha256": self.provenance["files"]["input.upload.jpg"]}}

    def tearDown(self):
        self.temporary.cleanup()

    def test_structure_settings_and_code_syntax(self):
        self.assertEqual(len(NOTEBOOK["cells"]), 23)
        for index, cell in enumerate(NOTEBOOK["cells"]):
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                code = "\n".join(line for line in source(index).splitlines() if not line.startswith("!"))
                ast.parse(code, feature_version=(3, 10))
        tree = ast.parse(source(3))
        assignments = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                       if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Constant, ast.List, ast.Dict))}
        self.assertEqual(assignments["SCENES"], json.loads((PROJECT / "prompts.json").read_text()))
        self.assertEqual(assignments["VLM_MODELS"], ["vlm-2b", "vlm-4b"])
        self.assertEqual(assignments["YOLOE_WEIGHTS"], "yoloe-26l-seg.pt")
        self.assertEqual(assignments["MAX_SIDE"], 1280)
        self.assertEqual(assignments["YOLOE_CONF"], 0.25)
        self.assertNotIn("yoloe-26s-seg.pt", source(16))

    def test_historical_http_fixtures_have_the_recorded_identity(self):
        self.assertIn("not fresh API calls", self.provenance["purpose"])
        for name, digest in self.provenance["files"].items():
            self.assertEqual(hashlib.sha256((self.fixtures / name).read_bytes()).hexdigest(), digest)
        for model in ("vlm-2b", "vlm-4b"):
            payload = json.loads((self.fixtures / f"{model}.response.json").read_bytes())
            boxes = self.ns["find_boxes"](payload, self.provenance["classes"])
            self.assertEqual(len(boxes), len(payload["images"][0]["results"]))

    def test_api_request_preserves_upload_raw_bytes_and_repeated_classes(self):
        raw = (self.fixtures / "vlm-4b.response.json").read_bytes()
        response = requests.Response(); response.status_code = 200; response._content = raw
        with patch.object(requests, "post", return_value=response) as post:
            payload, elapsed = self.ns["vlm_predict"]("vlm-4b", str(self.fixtures / "input.upload.jpg"), self.provenance["classes"])
            sent = post.call_args.kwargs
            self.assertFalse(sent["allow_redirects"])
            self.assertEqual(sent["timeout"], (10, 120))
            self.assertEqual(sent["data"], [("model", "vlm-4b")] + [("classes", c) for c in self.provenance["classes"]])
            self.assertEqual((self.out / "raw_vlm-4b_input.upload.json").read_bytes(), raw)
            self.assertEqual(post.call_count, 1)

    def test_http_error_redacts_the_key_and_is_not_retried(self):
        response = requests.Response(); response.status_code = 429; response._content = b"echo unit-test-secret"
        with patch.object(requests, "post", return_value=response) as post:
            with self.assertRaises(self.ns["VLMHTTPError"]):
                self.ns["vlm_predict"]("vlm-4b", str(self.fixtures / "input.upload.jpg"), self.provenance["classes"])
            self.assertEqual(post.call_count, 1)
        self.assertEqual((self.out / "error_vlm-4b_input.upload.txt").read_bytes(), b"echo [REDACTED_KEY]")

    def test_empty_response_and_invalid_boxes_remain_distinct(self):
        empty = {"images": [{"shape": [20, 30], "results": []}]}
        self.assertEqual(self.ns["find_boxes"](empty, ["snowman"]), [])
        valid = {"images": [{"shape": [20, 30], "results": [{"name": "snowman", "class": 0, "box": {"x1": 1, "y1": 2, "x2": 20, "y2": 19}}]}]}
        for kind in ("name", "index", "outside", "nan"):
            payload = copy.deepcopy(valid)
            result = payload["images"][0]["results"][0]
            if kind == "name": result["name"] = "Santa"
            elif kind == "index": result["class"] = True
            elif kind == "outside": result["box"]["x2"] = 31
            else: result["box"]["x1"] = float("nan")
            with self.subTest(kind=kind), self.assertRaises(AssertionError):
                self.ns["find_boxes"](payload, ["snowman"])

    def test_safe_zip_rejects_traversal_symlinks_and_duplicate_members(self):
        import os, stat
        self.ns.update(zipfile=zipfile, stat=stat)
        definitions(8, self.ns)
        for name in ("../outside.txt", "/absolute.txt", "C:/drive.txt", "ppe\\file.jpg"):
            path = self.root / "bad.zip"
            with zipfile.ZipFile(path, "w") as archive: archive.writestr(name, "bad")
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.ns["safe_extract"](path, self.root / "extracted")
        path = self.root / "link.zip"
        with zipfile.ZipFile(path, "w") as archive:
            entry = zipfile.ZipInfo("link"); entry.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(entry, "../../outside")
        with self.assertRaises(ValueError): self.ns["safe_extract"](path, self.root / "extracted")
        path = self.root / "duplicate.zip"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("ppe/file.jpg", "one")
                archive.writestr("ppe/file.jpg", "two")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.ns["safe_extract"](path, self.root / "extracted")

    def test_preparation_preserves_sources_and_records_exact_shared_jpeg(self):
        prepared = self.root / "prep"; prepared.mkdir()
        path = self.root / "wide.png"
        cv2.imwrite(str(path), np.full((800, 1600, 3), 100, dtype=np.uint8))
        original = path.read_bytes()
        self.ns.update(WORK_DIR=self.root, PREP_DIR=prepared, MAX_SIDE=1280, hashlib=hashlib,
                       IMAGES={"ppe": [str(path)]}, SOURCE_META={str(path): {"source_relative_file": "ppe/wide.png", "source_sha256": hashlib.sha256(original).hexdigest(), "frame_index": None}})
        with contextlib.redirect_stdout(io.StringIO()): exec(source(10), self.ns)
        upload = Path(self.ns["PREP"]["ppe"][0]); metadata = self.ns["PREP_META"][str(upload)]
        self.assertEqual(cv2.imread(str(upload)).shape[:2], (640, 1280))
        self.assertEqual(metadata["uploaded_sha256"], hashlib.sha256(upload.read_bytes()).hexdigest())
        self.assertEqual(metadata["jpeg_quality"], 92)
        self.assertEqual(path.read_bytes(), original)

    def test_rate_limit_keeps_error_and_unrun_distinct_from_zero(self):
        empty = {"images": [{"shape": [20, 30], "results": []}]}
        self.ns.update(VLM_MODELS=["vlm-2b", "vlm-4b"], PREP={"ppe": ["one.jpg", "two.jpg", "three.jpg"]}, SCENES={"ppe": ["hard hat"]}, hashlib=hashlib)
        (self.out / "raw_vlm-2b_one.json").write_text(json.dumps(empty))
        def fake(model, path, classes):
            if path == "one.jpg": return empty, 0.1
            raise self.ns["VLMHTTPError"](429)
        self.ns["vlm_predict"] = fake
        with contextlib.redirect_stdout(io.StringIO()): exec(source(14), self.ns)
        records = list(self.ns["RES"].values())
        self.assertEqual([r["status"] for r in records], ["ok", "error", "not_run", "not_run", "not_run", "not_run"])
        self.assertEqual(records[0]["boxes"], [])
        self.assertTrue(all(r["boxes"] is None for r in records[1:]))

    def test_changed_prepared_bytes_stop_a_prediction_before_the_request(self):
        path = self.root / "changed.jpg"
        path.write_bytes((self.fixtures / "input.upload.jpg").read_bytes())
        self.ns["PREP_META"][str(path)] = {"uploaded_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        with path.open("ab") as stream: stream.write(b"changed")
        with patch.object(requests, "post") as post:
            with self.assertRaisesRegex(ValueError, "Prepared image bytes changed"):
                self.ns["vlm_predict"]("vlm-4b", str(path), self.provenance["classes"])
            post.assert_not_called()

    def test_tables_grids_and_zip_preserve_an_error_as_blank_not_zero(self):
        import shutil
        prep = self.root / "prep"; prep.mkdir()
        image = prep / "ppe_00.jpg"
        cv2.imwrite(str(image), np.full((100, 300, 3), 100, dtype=np.uint8))
        metadata = {"uploaded_file": "prep/ppe_00.jpg", "uploaded_sha256": hashlib.sha256(image.read_bytes()).hexdigest(), "uploaded_size": [300, 100]}
        models = ["vlm-2b", "vlm-4b", "yoloe-26"]
        records = {(model, "ppe", 0): {"status": "error" if model == "vlm-4b" else "ok", "boxes": None if model == "vlm-4b" else [], "t": None if model == "vlm-4b" else 0.1, "server_ms": 25.0 if model == "vlm-2b" else None} for model in models}
        self.ns.update(PREP={"ppe": [str(image)]}, PREP_DIR=prep, PREP_META={str(image): metadata}, WORK_DIR=self.root,
                       SCENES={"ppe": ["hard hat"]}, RES=records, MODELS=models, VLM_MODELS=models[:2], YOLOE_INFO={"checkpoint": "test-double"},
                       MAX_SIDE=1280, FRAMES_PER_VIDEO=2, shutil=shutil, zipfile=zipfile,
                       torch=type("Torch", (), {"__version__": "offline-test-double"})(),
                       ultralytics=type("Ultralytics", (), {"__version__": "offline-test-double"})())
        with contextlib.redirect_stdout(io.StringIO()):
            exec(source(18), self.ns)
            self.ns["display"] = lambda *args, **kwargs: None
            exec(source(20), self.ns)
            exec(source(22), self.ns)
        import csv
        with (self.out / "results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        failed = next(row for row in rows if row["model"] == "vlm-4b")
        self.assertEqual(failed["status"], "error")
        self.assertEqual(failed["total_boxes"], "")
        self.assertEqual(failed["hard hat"], "")
        with zipfile.ZipFile(self.ns["result_zip"]) as archive:
            self.assertIn("out/run-manifest.json", archive.namelist())
            self.assertEqual(archive.read("prep/ppe_00.jpg"), image.read_bytes())
            manifest = json.loads(archive.read("out/run-manifest.json"))
            self.assertEqual(len(manifest["records"]), 3)


if __name__ == "__main__":
    unittest.main()
