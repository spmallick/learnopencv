"""Check shipped result provenance and rejection of altered saved evidence."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code"))
import validate_evidence


@unittest.skipUnless((PROJECT / "results/evidence-index.json").is_file(), "Saved evidence has not been exported")
class SavedEvidenceTests(unittest.TestCase):
    def test_all_saved_responses_are_bound_to_credited_inputs(self):
        report = validate_evidence.validate()
        self.assertEqual(report["model"], "vlm-4b")
        self.assertEqual(report["sources"], 13)
        self.assertEqual(report["saved_responses"], 49)
        self.assertEqual(report["successful_empty_responses"], 10)

    def minimal_fixture(self, root):
        index = json.loads((PROJECT / "results/evidence-index.json").read_text())
        record = copy.deepcopy(index["records"][0])
        sources = json.loads((PROJECT / "sources/image-sources.json").read_text())
        source = next(source for source in sources if source["id"] == record["image_id"])
        files = {source["file"], source["source_evidence_file"], record["response_file"], record["run_metadata_file"], record["uploaded_file"]}
        if source.get("generation_evidence_file"):
            files.add(source["generation_evidence_file"])
        for relative in files:
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PROJECT / relative, destination)
        (root / "sources/image-sources.json").write_text(json.dumps([source]))
        (root / "results/evidence-index.json").write_text(json.dumps({"model": "vlm-4b", "records": [record]}))
        return record

    def test_tampered_upload_is_rejected_before_it_can_be_used(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = self.minimal_fixture(root)
            self.assertEqual(validate_evidence.validate(root)["saved_responses"], 1)
            with (root / record["uploaded_file"]).open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                validate_evidence.validate(root)

    def test_self_consistent_metadata_cannot_change_the_requested_class(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = self.minimal_fixture(root)
            metadata_file = root / record["run_metadata_file"]
            metadata = json.loads(metadata_file.read_text())
            metadata["classes"] = ["a different request"]
            metadata_file.write_text(json.dumps(metadata))
            record["run_metadata_sha256"] = hashlib.sha256(metadata_file.read_bytes()).hexdigest()
            (root / "results/evidence-index.json").write_text(json.dumps({"model": "vlm-4b", "records": [record]}))
            with self.assertRaisesRegex(ValueError, "model/classes differ"):
                validate_evidence.validate(root)


if __name__ == "__main__":
    unittest.main()
