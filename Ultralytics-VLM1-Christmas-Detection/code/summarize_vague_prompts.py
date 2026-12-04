#!/usr/bin/env python3
"""Validate and summarize saved VLM1 4B vague-prompt experiments offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from summarize_snowman_forms import summarize as summarize_bound_runs
from vlm1_batch import load_cases
from vlm1_detect import class_counts


COMPANION_DIR = Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    """Identify saved plan, notes, and evidence bytes without making requests."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latest_attempts(summaries: list[Path]) -> dict[str, dict]:
    """Use the same latest-attempt rule as the source-bound summary helper."""
    attempts = {}
    for path in summaries:
        summary = json.loads(path.read_text(encoding="utf-8"))
        for record in summary["records"]:
            if record.get("model") != "vlm-4b":
                continue
            case_id = record.get("case_id", record["image_id"])
            if case_id not in attempts or record["requested_at_utc"] > attempts[case_id]["requested_at_utc"]:
                attempts[case_id] = record
    return attempts


def summarize(
    plan: list[dict], summaries: list[Path], image_dir: Path,
    notes: dict[str, dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Check raw counts and matched uploads; keep zero, error, and unrun distinct.

    The shared helper binds each successful request to its planned image, checks
    source and prepared-upload hashes, validates dimensions/classes/boxes, and
    requires identical uploaded bytes whenever an image is reused. Manual visual
    notes are attached only to the exact response hash that was reviewed.
    """
    rows = summarize_bound_runs(plan, summaries, image_dir)
    attempts = latest_attempts(summaries)
    case_by_id = {case["case_id"]: case for case in plan}
    for row in rows:
        case = case_by_id[row["case_id"]]
        row.pop("matrix_row", None)
        row.pop("matrix_column", None)
        row.update(classes=case["classes"], prompt_pair=case.get("prompt_pair"),
                   wording=case.get("wording", "explicit_control" if case["role"] == "matched_upload_explicit_control" else None),
                   visual_review_status="not_reviewed", visual_review_note=None)
        if row["status"] != "ok":
            continue
        # A successful raw empty list is a zero, never an HTTP failure.
        record = attempts[row["case_id"]]
        expected_counts = class_counts(row["detections"], case["classes"])
        if record.get("class_counts") != expected_counts:
            raise ValueError(f"Summary class counts differ from raw boxes: {row['case_id']}")
        metadata = json.loads((COMPANION_DIR / row["run_metadata_file"]).read_text(encoding="utf-8"))
        if (
            metadata.get("status") != "ok"
            or metadata.get("box_count") != row["box_count"]
            or metadata.get("class_counts") != expected_counts
        ):
            raise ValueError(f"Run metadata counts/status differ from raw boxes: {row['case_id']}")
        raw = json.loads((COMPANION_DIR / row["response_file"]).read_text(encoding="utf-8"))
        if raw.get("metadata", {}).get("model") != "vlm-4b":
            raise ValueError(f"Raw response model differs from the requested model: {row['case_id']}")
        row["class_counts"] = expected_counts
        review = (notes or {}).get(row["case_id"])
        if review and review.get("response_sha256") == row["response_sha256"]:
            row.update(visual_review_status="reviewed", visual_review_note=review["note"])

    comparisons = []
    pairs = list(dict.fromkeys(case.get("prompt_pair") for case in plan if case.get("prompt_pair")))
    for pair in pairs:
        members = [row for row in rows if row.get("prompt_pair") == pair]
        # A paired test must compare one question and one descriptive class.
        wordings = [row["wording"] for row in members]
        if wordings.count("question") != 1 or wordings.count("description") != 1:
            raise ValueError(f"A prompt pair needs one question and one description: {pair}")
        if len({row["image_id"] for row in members}) != 1:
            raise ValueError(f"Paired prompts use different source images: {pair}")
        successful = [row for row in members if row["status"] == "ok"]
        hashes = {row["uploaded_sha256"] for row in successful}
        if len(hashes) > 1:
            raise ValueError(f"Paired requests use different prepared bytes: {pair}")
        comparisons.append({
            "prompt_pair": pair, "image_id": members[0]["image_id"],
            "case_ids": [row["case_id"] for row in members],
            "all_requests_succeeded": len(successful) == len(members),
            "matched_uploaded_sha256": next(iter(hashes)) if len(successful) == len(members) else None,
        })

    # The explicit broken-ornament control belongs to the same source and JPEG
    # preparation as both vague replacement requests, rather than an older run.
    controls = [row for row in rows if row["role"] == "matched_upload_explicit_control"]
    for control in controls:
        matches = [row for row in rows if row["image_id"] == control["image_id"] and row["role"] == "purpose_and_use"]
        if not matches:
            raise ValueError("Explicit control has no vague same-source comparison.")
        if control["status"] == "ok" and any(
            row["status"] == "ok" and row["uploaded_sha256"] != control["uploaded_sha256"]
            for row in matches
        ):
            raise ValueError("Explicit control and vague requests use different uploaded bytes.")
        comparisons.append({
            "comparison": "matched_upload_explicit_control", "image_id": control["image_id"],
            "case_ids": [row["case_id"] for row in matches] + [control["case_id"]],
            "all_requests_succeeded": control["status"] == "ok" and all(row["status"] == "ok" for row in matches),
            "matched_uploaded_sha256": control.get("uploaded_sha256") if control["status"] == "ok" and all(row["status"] == "ok" for row in matches) else None,
        })
    return rows, comparisons


def count_label(row: dict) -> str:
    if row["status"] == "ok":
        return str(row["box_count"])
    return "ERROR" if row["status"] == "error" else "Not run"


def table_text(value) -> str:
    """Keep literal class strings and review notes inside their table cells."""
    return str(value or "").replace("|", "\\|").replace("\n", " ")


def markdown(rows: list[dict]) -> str:
    lines = [
        "# VLM1 4B vague-prompt results", "",
        "Every prompt below is sent unchanged as a separate single-class request. Counts are returned boxes, not accuracy measurements. Zero is a successful response with an empty detection list; errors and unrun requests remain distinct.", "",
        "| Source | Exact class string | Wording | Status | Boxes | Visual review |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for row in rows:
        note = row.get("visual_review_note") or "Not visually reviewed for these response bytes."
        lines.append("| " + " | ".join(table_text(value) for value in (
            row["image_id"], row["description"], row["wording"], row["status"], count_label(row), note,
        )) + " |")
    lines.extend([
        "", "Question/description pairs use identical prepared image bytes. The explicit broken-ornament control uses the same JPEG as both vague replacement requests. The JSON records retain source/upload/response hashes so these matches can be checked.", "",
        "The API returns detections and labels, not verbal explanations. These selections do not reveal an internal rationale, certify an object's use or condition, or establish a uniquely correct answer to a subjective question.",
    ])
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, nargs="+", required=True)
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("vague-prompts-all-plan.json"))
    parser.add_argument("--image-dir", type=Path, default=COMPANION_DIR / "images")
    parser.add_argument("--notes", type=Path, default=Path(__file__).with_name("vague-prompts-review-notes.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = load_cases(args.plan)
    notes = json.loads(args.notes.read_text(encoding="utf-8")) if args.notes.is_file() else {}
    rows, comparisons = summarize(plan, args.summary, args.image_dir, notes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": "vlm-4b", "plan_sha256": sha256(args.plan), "records": rows,
        "comparisons": comparisons,
        "successful_responses": sum(row["status"] == "ok" for row in rows),
        "successful_empty_responses": sum(row["status"] == "ok" and row["box_count"] == 0 for row in rows),
        "failed_requests": sum(row["status"] == "error" for row in rows),
        "unrun_requests": sum(row["status"] == "not_run" for row in rows),
        "visual_notes_sha256": sha256(args.notes) if args.notes.is_file() else None,
        "note": "Counts are unfiltered model outputs; hash-bound visual notes describe extent, not accuracy scores or inferred internal reasoning.",
    }
    (args.output_dir / "vague-prompts-results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output_dir / "vague-prompts-results.md").write_text(markdown(rows), encoding="utf-8")
    fields = ("case_id", "image_id", "description", "role", "prompt_pair", "wording", "status", "box_count", "response_file", "response_sha256", "uploaded_sha256", "visual_review_status", "visual_review_note")
    with (args.output_dir / "vague-prompts-results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validated {len(rows)} planned requests; {payload['successful_responses']} successful, {payload['successful_empty_responses']} successful empty, {payload['failed_requests']} errors, {payload['unrun_requests']} unrun.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
