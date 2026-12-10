#!/usr/bin/env python3
"""Check the saved 4B evidence and source identities without calling the API."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from vlm1_detect import detections_from_response


PROJECT = Path(__file__).resolve().parent.parent


def checked_file(root: Path, relative: str, digest: str | None = None) -> Path:
    """Resolve a project-relative evidence path and optionally verify its bytes."""
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or unsafe evidence path: {relative}")
    if digest is not None and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Evidence digest mismatch: {relative}")
    return path


def validate(root: Path = PROJECT) -> dict:
    sources = json.loads(checked_file(root, "sources/image-sources.json").read_text())
    by_id = {source["id"]: source for source in sources}
    if len(by_id) != len(sources):
        raise ValueError("Source IDs must be unique.")
    for source in sources:
        path = checked_file(root, source["file"], source["sha256"])
        with Image.open(path) as image:
            if list(image.size) != [source["dimensions"]["width"], source["dimensions"]["height"]]:
                raise ValueError(f"Source dimensions differ: {source['id']}")
        if not source.get("creditMarkdown") or not source.get("creator"):
            raise ValueError(f"Source attribution is missing: {source['id']}")
        checked_file(root, source["source_evidence_file"])
        if source.get("is_generated"):
            checked_file(root, source["generation_evidence_file"])
            if "ai-generated" not in source["creditMarkdown"].lower():
                raise ValueError(f"Generated input is not disclosed: {source['id']}")
        elif source.get("source_kind") == "user-provided-photograph":
            authorship = json.loads(checked_file(root, source["source_evidence_file"]).read_text())
            if authorship.get("photographer") != source["creator"] or authorship.get("source_sha256") != source["sha256"]:
                raise ValueError(f"Authorship evidence differs: {source['id']}")
        else:
            for key in ("creator_profile_url", "source_url", "license_url"):
                if not source.get(key) or source[key] not in source["creditMarkdown"]:
                    raise ValueError(f"Stock credit lacks {key}: {source['id']}")

    evidence = json.loads(checked_file(root, "results/evidence-index.json").read_text())
    if evidence.get("model") != "vlm-4b":
        raise ValueError("The companion evaluates VLM1 4B only.")
    records = evidence["records"]
    seen = set()
    result = []
    for record in records:
        case_id = record["case_id"]
        if case_id in seen:
            raise ValueError(f"Duplicate saved case: {case_id}")
        seen.add(case_id)
        source = by_id[record["image_id"]]
        if record["source_sha256"] != source["sha256"]:
            raise ValueError(f"Case/source binding differs: {case_id}")
        response = checked_file(root, record["response_file"], record["response_sha256"])
        run = checked_file(root, record["run_metadata_file"], record["run_metadata_sha256"])
        upload = checked_file(root, record["uploaded_file"], record["uploaded_sha256"])
        metadata = json.loads(run.read_text())
        if metadata["source_sha256"] != source["sha256"] or metadata["uploaded_sha256"] != record["uploaded_sha256"]:
            raise ValueError(f"Request hashes differ: {case_id}")
        if metadata["model"] != "vlm-4b" or metadata["classes"] != record["classes"]:
            raise ValueError(f"Request model/classes differ: {case_id}")
        with Image.open(upload) as image:
            size = image.size
        if metadata["uploaded_size"] != list(size):
            raise ValueError(f"Request dimensions differ: {case_id}")
        detections = detections_from_response(json.loads(response.read_bytes()), size, record["classes"])
        if len(detections) != record["box_count"]:
            raise ValueError(f"Response count differs: {case_id}")
        result.append({"case_id": case_id, "box_count": len(detections)})
    return {
        "model": "vlm-4b", "sources": len(sources), "saved_responses": len(records),
        "successful_empty_responses": sum(record["box_count"] == 0 for record in records),
        "records": result,
        "note": "Integrity and request binding checks; returned counts are not accuracy measurements.",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", type=Path, help="Optional integrity report to write")
    args = parser.parse_args(argv)
    report = validate()
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Validated {report['saved_responses']} saved VLM1 4B responses on {report['sources']} sources; "
          f"{report['successful_empty_responses']} successful empty responses.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
