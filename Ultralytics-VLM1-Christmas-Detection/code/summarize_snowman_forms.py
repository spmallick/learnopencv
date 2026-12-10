#!/usr/bin/env python3
"""Summarize saved VLM1 4B form/oddity experiments without making API calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

from vlm1_batch import load_cases
from vlm1_detect import detections_from_response


COMPANION_DIR = Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_path(directory: Path, value: str) -> Path:
    """Read only relative evidence paths inside the selected saved batch."""
    path = (directory / value).resolve()
    if Path(value).is_absolute() or not path.is_relative_to(directory.resolve()) or not path.is_file():
        raise ValueError(f"Missing or unsafe saved evidence path: {value}")
    return path


def portable(path: Path) -> str:
    try:
        return path.resolve().relative_to(COMPANION_DIR).as_posix()
    except ValueError:
        return path.name


def summarize(
    plan: list[dict], summaries: list[Path], image_dir: Path = COMPANION_DIR / "images"
) -> list[dict]:
    """Keep latest attempts, explicit zeros, errors, and missing requests distinct."""
    attempts = {}
    for summary_path in summaries:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for record in summary["records"]:
            if record.get("model") == "vlm-4b":
                case_id = record.get("case_id", record["image_id"])
                candidate = {**record, "_summary": summary_path.resolve()}
                if case_id not in attempts or record["requested_at_utc"] > attempts[case_id]["requested_at_utc"]:
                    attempts[case_id] = candidate
    rows = []
    upload_hashes = {}
    for case in plan:
        if len(case["classes"]) != 1:
            raise ValueError("This experiment requires one class description per request.")
        case_id = case["case_id"]
        record = attempts.get(case_id)
        row = {
            "case_id": case_id, "image_id": case["image_id"],
            "description": case["classes"][0], "role": case["role"],
            "matrix_row": case.get("matrix_row"), "matrix_column": case.get("matrix_column"),
            "model": "vlm-4b", "status": "not_run", "box_count": None,
            "response_file": None, "response_sha256": None, "detections": None,
        }
        if record is not None:
            if record["image_id"] != case["image_id"] or record.get("classes", [record["description"]]) != case["classes"]:
                raise ValueError(f"Saved request does not match the plan: {case_id}")
            row.update(status=record["status"], error=record.get("error"),
                       requested_at_utc=record["requested_at_utc"],
                       client_request_seconds=record.get("client_request_seconds"),
                       summary_file=portable(record["_summary"]))
            directory = record["_summary"].parent
            if record["status"] == "ok":
                response_path = evidence_path(directory, record["response_file"])
                metadata_path = evidence_path(directory, f"{case_id}/vlm-4b.run.json")
                upload_path = evidence_path(directory, f"{case_id}/input.upload.jpg")
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                # Bind the saved prediction to the intended source photograph,
                # rather than accepting an internally consistent swapped upload.
                source_path = evidence_path(image_dir, case.get("image_file", f"{case['image_id']}.jpg"))
                source_digest = sha256(source_path)
                if metadata.get("source_sha256") != source_digest:
                    raise ValueError(f"Saved run does not match the planned source file: {case_id}")
                for key in ("case_id", "image_id"):
                    if key in metadata and metadata[key] != case[key]:
                        raise ValueError(f"Saved run {key} does not match the plan: {case_id}")
                digest = sha256(upload_path)
                if metadata["uploaded_sha256"] != digest or metadata["classes"] != case["classes"] or metadata["model"] != "vlm-4b":
                    raise ValueError(f"Saved upload or request metadata mismatch: {case_id}")
                with Image.open(upload_path) as image:
                    size = image.size
                if metadata["uploaded_size"] != list(size):
                    raise ValueError(f"Saved upload dimensions mismatch: {case_id}")
                detections = detections_from_response(json.loads(response_path.read_bytes()), size, case["classes"])
                if len(detections) != record["box_count"]:
                    raise ValueError(f"Saved response count mismatch: {case_id}")
                row.update(box_count=len(detections), response_file=portable(response_path),
                           response_sha256=sha256(response_path), detections=detections,
                           uploaded_sha256=digest, uploaded_size=list(size),
                           source_file=portable(source_path), source_sha256=source_digest,
                           run_metadata_file=portable(metadata_path), run_metadata_sha256=sha256(metadata_path))
                upload_hashes.setdefault(case["image_id"], set()).add(digest)
        rows.append(row)
    if any(len(hashes) != 1 for hashes in upload_hashes.values()):
        raise ValueError("The same source image used different uploads across the prompt experiments.")
    return rows


def cell(row: dict) -> str:
    if row["status"] == "ok":
        return str(row["box_count"])
    return "ERROR" if row["status"] == "error" else "Not run"


def markdown(rows: list[dict]) -> str:
    """Report returned counts, without inferring material, oddity, or correctness."""
    matrix = [row for row in rows if row["role"] == "representation_query"]
    columns = list(dict.fromkeys(row["matrix_column"] for row in matrix))
    labels = {row["matrix_column"]: row["description"] for row in matrix}
    sources = list(dict.fromkeys(row["image_id"] for row in matrix))
    text = [
        "VLM1 4B counts of returned boxes. Zero denotes a successful response with no detections. Errors and unrun cases are explicit. These counts are not accuracy measurements.", "",
        "| Source | " + " | ".join(labels[key] for key in columns) + " |",
        "| --- | " + " | ".join("---:" for _ in columns) + " |",
    ]
    for image_id in sources:
        entries = [row for row in matrix if row["image_id"] == image_id]
        by_column = {row["matrix_column"]: row for row in entries}
        text.append("| " + entries[0]["matrix_row"] + " | " + " | ".join(cell(by_column[key]) for key in columns) + " |")
    text += ["", "| Selection prompt | Source | Returned boxes |", "| --- | --- | ---: |"]
    for row in rows:
        if row["role"] != "representation_query":
            text.append(f"| {row['description']} | {row['image_id']} | {cell(row)} |")
    text += ["", "All descriptions are separate single-class requests. Returned boxes are unfiltered. Selection requests produce detections, with no verbal answer or explanation inferred."]
    return "\n".join(text) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, nargs="+", required=True)
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("snowman-forms-plan.json"))
    parser.add_argument("--image-dir", type=Path, default=COMPANION_DIR / "images")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = load_cases(args.plan)
    rows = summarize(plan, args.summary, args.image_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "matrix-summary.json").write_text(json.dumps({
        "model": "vlm-4b", "plan_sha256": sha256(args.plan), "records": rows,
        "note": "Returned detection counts; zeros, errors, and missing requests remain distinct.",
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output_dir / "matrix-summary.md").write_text(markdown(rows), encoding="utf-8")
    with (args.output_dir / "matrix-summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("case_id", "image_id", "description", "role", "status", "box_count", "response_file", "response_sha256"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} VLM1 4B experiment records; "
          f"{sum(row['status'] == 'ok' for row in rows)} successful responses.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
