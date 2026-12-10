#!/usr/bin/env python3
"""Run a saved plan of Christmas image/prompt cases through hosted VLM1."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import requests

import vlm1_detect as detector


COMPANION_DIR = Path(__file__).resolve().parent.parent

def load_cases(path: Path) -> list[dict]:
    """Separate a prompt experiment's identity from its reusable source image."""
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("A plan must be a nonempty JSON list of cases.")
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each case must be a JSON object.")
        for key in ("case_id", "image_id"):
            value = case.get(key)
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
                raise ValueError(f"{key} must contain only letters, digits, hyphens, or underscores.")
        if case["case_id"] in seen:
            raise ValueError(f"Duplicate case_id: {case['case_id']}")
        seen.add(case["case_id"])
        detector.validate_classes(case.get("classes"))
        image_file = case.setdefault("image_file", f"{case['image_id']}.jpg")
        if (
            not isinstance(image_file, str) or Path(image_file).name != image_file
            or Path(image_file).suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp")
        ):
            raise ValueError("image_file must be a JPG, PNG, or WebP basename inside --image-dir.")
        if not isinstance(case.get("role", "positive"), str):
            raise ValueError("Case role must be a string.")
        case.setdefault("role", "positive")
    return cases


def save_summary(run_dir: Path, plan: dict, records: list[dict], finished=False) -> None:
    """Checkpoint completed attempts so an interrupted batch keeps its evidence."""
    summary = {
        "started_at_utc": plan["started_at_utc"],
        "updated_at_utc": detector.utc_now(),
        "finished": finished,
        "planned_requests": len(plan["cases"]) * len(plan["models"]),
        "completed_attempts": len(records),
        "successful_responses": sum(record["status"] == "ok" for record in records),
        "all_requests_completed": len(records) == len(plan["cases"]) * len(plan["models"]),
        "all_requests_succeeded": (
            sum(record["status"] == "ok" for record in records)
            == len(plan["cases"]) * len(plan["models"])
        ),
        "records": records,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    columns = (
        "case_id", "image_id", "model", "classes", "description", "role", "status", "box_count",
        "class_counts",
        "client_request_seconds", "requested_at_utc", "response_file", "overlay_file",
        "error",
    )
    with (run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=COMPANION_DIR / "images")
    parser.add_argument(
        "--plan", type=Path, default=Path(__file__).resolve().with_name("case-plan.json"),
        help="JSON case list containing case_id, image_id, classes, and optional role",
    )
    parser.add_argument("--output-dir", type=Path, default=COMPANION_DIR / "results" / "runs")
    parser.add_argument("--model", choices=detector.MODELS, default="vlm-4b")
    parser.add_argument(
        "--max-side", type=int, default=2048,
        help="Maximum uploaded image side; 0 keeps full size (default 2048)",
    )
    parser.add_argument(
        "--only", nargs="+", metavar="CASE_ID",
        help="Run selected case IDs from the plan, for example after a failed request",
    )
    parser.add_argument(
        "--min-interval", type=float, default=3.2,
        help="Minimum seconds between request starts (at least 3.2; default 3.2)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without API calls")
    args = parser.parse_args(argv)
    if not math.isfinite(args.min_interval) or args.min_interval < 3.2:
        parser.error("--min-interval must be at least 3.2 seconds for this Platform batch.")
    if args.max_side < 0:
        parser.error("--max-side must be nonnegative.")
    try:
        all_cases = load_cases(args.plan)
    except (OSError, ValueError) as error:
        parser.error(f"Invalid plan: {error}")
    unknown = set(args.only or []) - {case["case_id"] for case in all_cases}
    if unknown:
        parser.error(f"Unknown case IDs in --only: {', '.join(sorted(unknown))}")
    cases = [case for case in all_cases if args.only is None or case["case_id"] in args.only]
    for case in cases:
        if not (args.image_dir / case["image_file"]).is_file():
            parser.error(f"Missing input image: {args.image_dir / case['image_file']}")
    args.cases = cases
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    models = (args.model,)
    if args.dry_run:
        for case in args.cases:
            print(f"{case['case_id']} ({case['image_id']}): {case['classes']!r}; "
                  f"{case['role']}; {', '.join(models)}")
        print(f"{len(args.cases)} cases; {len(args.cases) * len(models)} requests; no API calls")
        return 0

    api_key = os.environ.get("ULTRALYTICS_API_KEY", "").strip()
    if not api_key:
        print("Set ULTRALYTICS_API_KEY before running the batch.", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(tempfile.mkdtemp(prefix=f"batch-{timestamp}-", dir=args.output_dir))
    plan = {
        "started_at_utc": detector.utc_now(),
        "models": list(models),
        "minimum_request_start_interval_seconds": args.min_interval,
        "endpoint": detector.ENDPOINT,
        "maximum_uploaded_side": args.max_side,
        "source_plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        "cases": args.cases,
    }
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    records = []
    previous_request_start = None
    stop_batch = False
    save_summary(run_dir, plan, records)
    print(f"Batch evidence: {run_dir.resolve()}", flush=True)

    try:
        for case in args.cases:
            case_id, image_id = case["case_id"], case["image_id"]
            classes, role = case["classes"], case["role"]
            # Keep the old human-readable description field for earlier consumers.
            description = "; ".join(classes)
            source_path = args.image_dir / case["image_file"]
            image, photo = detector.prepare_image(source_path, args.max_side)
            source_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
            upload_digest = hashlib.sha256(photo).hexdigest()
            image_dir = run_dir / case_id
            image_dir.mkdir()
            # Retain the exact prepared upload used for the requested model.
            (image_dir / "input.upload.jpg").write_bytes(photo)
            for model in models:
                if previous_request_start is not None:
                    remaining = args.min_interval - (time.monotonic() - previous_request_start)
                    if remaining > 0:
                        time.sleep(remaining)
                previous_request_start = time.monotonic()
                record = {
                    "case_id": case_id,
                    "image_id": image_id,
                    "model": model,
                    "classes": classes,
                    "description": description,
                    "role": role,
                    "requested_at_utc": detector.utc_now(),
                    "status": "error",
                    "box_count": None,
                    "class_counts": None,
                    "client_request_seconds": None,
                    "response_file": None,
                    "overlay_file": None,
                    "error": None,
                    "http_status": None,
                    "error_response_file": None,
                }
                try:
                    payload, raw, started_at, elapsed = detector.predict(
                        model, classes, photo, api_key
                    )
                    record.update(requested_at_utc=started_at, client_request_seconds=elapsed)
                    response_path = image_dir / f"{model}.response.json"
                    response_path.write_bytes(raw)
                    record["response_file"] = str(response_path.relative_to(run_dir))
                    detections = detector.detections_from_response(payload, image.size, classes)
                    overlay_path = image_dir / f"{model}.annotated.jpg"
                    detector.draw_detections(image, detections).save(overlay_path, quality=95)
                    record.update(
                        status="ok", box_count=len(detections),
                        class_counts=detector.class_counts(detections, classes),
                        overlay_file=str(overlay_path.relative_to(run_dir)),
                    )
                    print(f"{case_id} | {model}: {len(detections)} boxes; {elapsed:.3f} s", flush=True)
                except requests.RequestException:
                    record["error"] = "Request failed or timed out; not retried."
                except detector.InferenceHTTPError as error:
                    record["error"] = str(error)
                    record["http_status"] = error.status_code
                    error_path = image_dir / f"{model}.error-response.txt"
                    error_path.write_bytes(error.response_body)
                    record["error_response_file"] = str(error_path.relative_to(run_dir))
                    record["error_body_redacted"] = error.body_redacted
                    record["retry_after"] = error.retry_after
                    stop_batch = error.status_code in (401, 402, 403, 429)
                except (OSError, ValueError, RuntimeError) as error:
                    record["error"] = str(error)
                    # Invalid access or a full rate window affects later requests too.
                    # Stop without retrying; --only can run unfinished cases later.
                    stop_batch = any(
                        f"HTTP {status}" in str(error) for status in (401, 402, 403, 429)
                    )
                if record["status"] != "ok":
                    if record["client_request_seconds"] is None:
                        record["client_request_seconds"] = time.monotonic() - previous_request_start
                    print(f"{case_id} | {model}: {record['error']}", file=sys.stderr, flush=True)
                metadata = {
                    **record,
                    "endpoint": detector.ENDPOINT,
                    "classes": classes,
                    "source_filename": source_path.name,
                    "source_sha256": source_digest,
                    "uploaded_sha256": upload_digest,
                    **detector.preparation_metadata(image, args.max_side),
                }
                (image_dir / f"{model}.run.json").write_text(
                    json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
                )
                records.append(record)
                save_summary(run_dir, plan, records)
                if stop_batch:
                    break
            if stop_batch:
                break
    except KeyboardInterrupt:
        print("Batch interrupted; completed attempts remain saved.", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"Batch stopped: {error}", file=sys.stderr)
    finally:
        save_summary(run_dir, plan, records, finished=True)

    succeeded = sum(record["status"] == "ok" for record in records)
    expected = len(args.cases) * len(models)
    print(f"Saved {succeeded}/{expected} successful responses; summary: {run_dir / 'summary.csv'}")
    return 0 if succeeded == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
