"""Check that paired prompt summaries retain failures and reviewed-byte identity."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "code"))
import summarize_snowman_forms as bound
import summarize_vague_prompts as vague


@unittest.skipUnless((PROJECT / "results/evidence-index.json").is_file(), "Saved evidence has not been exported")
class VagueSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        all_plan = json.loads((PROJECT / "code/vague-prompts-all-plan.json").read_text())
        self.plan = [case for case in all_plan if case["image_id"] == "ornament-broken-red"]
        all_summary = json.loads((PROJECT / "results/selected-4b/all-summary.json").read_text())
        ids = {case["case_id"] for case in self.plan}
        self.records = [record for record in all_summary["records"] if record["case_id"] in ids]
        self.summary = self.root / "results/selected-4b/summary.json"
        self.summary.parent.mkdir(parents=True)
        for case in self.plan:
            relative = Path("results/selected-4b") / case["case_id"]
            shutil.copytree(PROJECT / relative, self.root / relative)
        for case in self.plan:
            target = self.root / "images" / case["image_file"]
            target.parent.mkdir(exist_ok=True)
            if not target.exists():
                shutil.copyfile(PROJECT / "images" / case["image_file"], target)
        self.save()

    def tearDown(self):
        self.temporary.cleanup()

    def save(self):
        self.summary.write_text(json.dumps({"records": self.records}))

    def summarize(self, notes=None):
        with patch.object(bound, "COMPANION_DIR", self.root), patch.object(vague, "COMPANION_DIR", self.root):
            return vague.summarize(self.plan, [self.summary], self.root / "images", notes)

    def test_empty_questions_and_positive_explicit_control_use_identical_uploads(self):
        rows, comparisons = self.summarize()
        self.assertEqual(sorted(row["box_count"] for row in rows), [0, 0, 1])
        self.assertEqual(len(comparisons), 2)
        self.assertTrue(all(comparison["all_requests_succeeded"] for comparison in comparisons))
        self.assertEqual(len({row["uploaded_sha256"] for row in rows}), 1)

    def test_stale_visual_notes_are_not_attached_to_different_response_bytes(self):
        notes = {case["case_id"]: {"response_sha256": "wrong-hash", "note": "This note belongs to another response."} for case in self.plan}
        rows, _ = self.summarize(notes)
        self.assertTrue(all(row["visual_review_status"] == "not_reviewed" for row in rows))
        self.assertTrue(all(row["visual_review_note"] is None for row in rows))

    def test_summary_counts_cannot_disagree_with_saved_boxes(self):
        self.records[0]["class_counts"][0]["count"] = 99
        self.save()
        with self.assertRaisesRegex(ValueError, "class counts differ"):
            self.summarize()

    def test_error_and_unrun_cases_remain_distinct_from_successful_zero(self):
        record = copy.deepcopy(self.records[0])
        record.update(status="error", box_count=None, class_counts=None, error="Simulated timeout", response_file=None)
        self.records = [record]
        self.save()
        rows, comparisons = self.summarize()
        self.assertEqual(sorted(row["status"] for row in rows), ["error", "not_run", "not_run"])
        self.assertTrue(all(row["box_count"] is None for row in rows))
        self.assertFalse(any(comparison["all_requests_succeeded"] for comparison in comparisons))


if __name__ == "__main__":
    unittest.main()
