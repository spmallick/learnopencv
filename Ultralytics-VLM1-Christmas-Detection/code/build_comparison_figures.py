#!/usr/bin/env python3
"""Build credited VLM1 4B result figures from completed saved batches.

This script makes no API requests. It reads saved responses, checks them against
the common upload and source ledger, and draws only the boxes actually returned.
The downloaded source photographs and batch evidence are never overwritten.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

from vlm1_detect import (
    MODELS, class_counts, color_for_class, detections_from_response, validate_classes,
)


COMPANION_DIR = Path(__file__).resolve().parent.parent
INK = "#152b38"
MUTED = "#52636c"
PAPER = "#ffffff"
MAT = "#eef2f4"
PANEL_MODIFICATIONS = (
    "the full source image resized without "
    "cropping; actual model-returned boxes, class names, zero-based API class indices "
    "added, with consistent colors per class and numbered detection markers on sparse views; "
    "a single model view composed with the model name, detection counts, "
    "the exact class descriptions and a source credit; panel encoded as JPEG at quality 95."
)


def sha256(path: Path) -> str:
    """Identify the exact saved bytes used in, and produced by, each figure."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def relative_path(path: Path, root: Path) -> str:
    """Keep the manifest portable and avoid recording private absolute paths."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"Evidence must be inside the companion directory: {path.name}") from error


def evidence_path(root: Path, value: str) -> Path:
    """Refuse absolute paths or traversal outside the saved batch directory."""
    if not isinstance(value, str) or Path(value).is_absolute():
        raise ValueError("Batch evidence paths must be relative strings.")
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or unsafe batch evidence path: {value}")
    return path


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Use a readable installed font, with fallbacks for macOS and Linux."""
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    candidates = (
        f"/System/Library/Fonts/Supplemental/{name}",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def wrap_text(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Wrap on spaces while preserving every word of the supplied prompt."""
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}" if current else word
        if current and font.getlength(candidate) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
        if font.getlength(current) > width:
            raise ValueError("A prompt word is too long to fit the figure width.")
    if current:
        lines.append(current)
    return lines


def draw_lines(draw, lines, xy, font, fill, spacing):
    """Use top-aligned text so accents and capitals stay inside their margins."""
    x, y = xy
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill, anchor="lt")
        y += spacing


def modified_credit(source: dict, modifications: str) -> str:
    """Retain the complete original attribution and accurately state changes."""
    credit = source["creditMarkdown"]
    for original_statement in ("Source photograph unmodified.", "Source image unmodified."):
        if original_statement in credit:
            return credit.replace(original_statement, modifications)
    raise ValueError(f"Missing original modification statement for {source['id']}")


def record_classes(record: dict) -> list[str]:
    """Read current multiclass summaries while preserving older single-class runs."""
    classes = record.get("classes")
    if classes is None:
        classes = [record["description"]]
    return validate_classes(classes)


def load_results(source: dict, records: list[dict], root: Path, selected_model: str):
    """Require a successful saved response; a failed request is not zero."""
    source_path = evidence_path(root, source["file"])
    source_hash = sha256(source_path)
    if source_hash != source["sha256"]:
        raise ValueError(f"Source hash mismatch: {source['id']}")
    run_dir = records[0]["_run_dir"]
    case_id = records[0].get("case_id", source["id"])
    upload_path = evidence_path(run_dir, f"{case_id}/input.upload.jpg")
    upload_hash = sha256(upload_path)
    with Image.open(upload_path) as opened:
        image = opened.convert("RGB")
    with Image.open(source_path) as opened:
        source_size = ImageOps.exif_transpose(opened).size
    if abs(image.width - image.height * source_size[0] / source_size[1]) > 1:
        raise ValueError(f"Uploaded photograph does not preserve the source aspect: {source['id']}")
    model_results = {}
    for model in (selected_model,):
        matches = [record for record in records if record.get("model") == model]
        if len(matches) != 1 or matches[0].get("status") != "ok":
            raise ValueError(f"Require one successful {model} response for {source['id']}")
        record = matches[0]
        run_dir = record["_run_dir"]
        response_path = evidence_path(run_dir, record["response_file"])
        run_path = evidence_path(run_dir, f"{case_id}/{model}.run.json")
        metadata = read_json(run_path)
        if metadata.get("source_sha256") != source_hash:
            raise ValueError(f"Run/source hash mismatch: {source['id']} / {model}")
        if metadata.get("uploaded_sha256") != upload_hash:
            raise ValueError(f"Run/upload hash mismatch: {source['id']} / {model}")
        if metadata.get("uploaded_size") != list(image.size):
            raise ValueError(f"Run/upload size mismatch: {source['id']} / {model}")
        classes = record_classes(record)
        if metadata.get("model") != model or metadata.get("classes") != classes:
            raise ValueError(f"Run/prompt mismatch: {source['id']} / {model}")
        if metadata.get("case_id", case_id) != case_id:
            raise ValueError(f"Run/case mismatch: {case_id} / {model}")
        payload = read_json(response_path)
        detections = detections_from_response(payload, image.size, classes)
        if record.get("box_count") != len(detections):
            raise ValueError(f"Summary/response count mismatch: {source['id']} / {model}")
        model_results[model] = {
            "prompt": classes[0] if len(classes) == 1 else json.dumps(classes, ensure_ascii=False),
            "classes": classes,
            "detection_count": len(detections),
            "class_counts": class_counts(detections, classes),
            "detections": detections,
            "response_file": relative_path(response_path, root),
            "response_sha256": sha256(response_path),
            "run_metadata_file": relative_path(run_path, root),
            "run_metadata_sha256": sha256(run_path),
            "summary_file": relative_path(record["_summary_path"], root),
            "summary_sha256": sha256(record["_summary_path"]),
            "upload_changes": metadata["upload_changes"],
            "upload_preprocessing": {
                key: metadata[key] for key in (
                    "source_size", "oriented_size", "uploaded_size",
                    "maximum_uploaded_side", "resized", "resize_filter",
                ) if key in metadata
            },
            "requested_at_utc": record["requested_at_utc"],
            "client_request_seconds": record["client_request_seconds"],
        }
    preprocessing = "EXIF orientation normalized where present"
    if source_size != image.size:
        resize_filter = model_results[selected_model]["upload_preprocessing"].get("resize_filter")
        filter_description = f" using {resize_filter}" if resize_filter else ""
        preprocessing += (
            f"; source image reduced from {source_size[0]} x {source_size[1]} to "
            f"{image.width} x {image.height}{filter_description} before inference, preserving the full image"
        )
    preprocessing += "; upload re-encoded as RGB JPEG at quality 95"
    modifications = f"Modified by LearnOpenCV: {preprocessing}; {PANEL_MODIFICATIONS}"
    return image, source_path, upload_path, model_results, source_size, modifications


def build_panel(image: Image.Image, model_results: dict, source: dict, panel_width: int):
    """Show the complete source once, with saved response coordinates scaled."""
    margin = 28
    models = tuple(model_results)
    if len(models) != 1:
        raise ValueError("A result figure requires exactly one selected model.")
    maximum_height = round(panel_width * 1.38)
    scale = min(panel_width / image.width, maximum_height / image.height, 1.0)
    photo_size = (round(image.width * scale), round(image.height * scale))
    # These slight scale differences only account for integer pixel rounding.
    sx, sy = photo_size[0] / image.width, photo_size[1] / image.height
    # Narrow sources keep their native width rather than gaining empty sidebars.
    panel_width = photo_size[0]
    width = panel_width + 2 * margin
    prompt_font = load_font(27)
    prompt_spacing = 35
    # Display exact descriptions and API indices once; each class keeps its color.
    legend = []
    legend_y = margin + 38
    for index, name in enumerate(model_results[models[0]]["classes"]):
        lines = wrap_text(f"[{index}] {name}", prompt_font, width - 2 * margin - 34)
        legend.append((index, lines, legend_y))
        legend_y += len(lines) * prompt_spacing + 6
    model_y = legend_y + 20
    model_font = load_font(34, bold=True)
    count_font = load_font(27)
    count_lines = {
        model: wrap_text(
            "By class: " + "; ".join(f"[{item['index']}] {item['count']}" for item in model_results[model]["class_counts"]),
            count_font, panel_width,
        )
        for model in models
    }
    photo_y = model_y + 87 + max(len(lines) for lines in count_lines.values()) * 33
    footer_y = photo_y + photo_size[1] + 24
    footer_font = load_font(22)
    if source.get("is_generated"):
        footer = (
            "AI-generated input, created for this tutorial. Actual VLM1 outputs shown. "
            "Generation details accompany this figure."
        )
    elif not source.get("source_url"):
        footer = (f"Photo: {source['creator']}. User-provided photograph. "
                  "Credit and use details accompany this figure.")
    else:
        source_url = source.get("source_url") or ""
        platform = "Unsplash" if "unsplash.com" in source_url else (
            "Wikimedia Commons" if "wikimedia.org" in source_url else "Pexels"
        )
        footer = (f"Photo: {source['creator']} / {platform}. "
                  "Full source and license credit accompanies this figure.")
    footer_lines = wrap_text(footer, footer_font, width - 2 * margin)
    footer_spacing = 28
    height = footer_y + len(footer_lines) * footer_spacing + margin
    canvas = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, margin), "Requested classes (color key):", font=prompt_font, fill=INK, anchor="lt")
    for index, lines, y in legend:
        draw.rectangle((margin, y + 4, margin + 21, y + 25), fill=color_for_class(index), outline=INK)
        draw_lines(draw, lines, (margin + 34, y), prompt_font, INK, prompt_spacing)
    resized = image.resize(photo_size, Image.Resampling.LANCZOS)
    box_width = 5
    label_font = load_font(22, bold=True)
    layout = {}
    for model in models:
        panel_x = margin
        photo_x = panel_x + (panel_width - photo_size[0]) // 2
        model_name = "VLM1 " + model.removeprefix("vlm-").upper()
        count = model_results[model]["detection_count"]
        count_text = f"{count} detection" + ("" if count == 1 else "s")
        draw.text((panel_x, model_y), model_name, fill=INK, font=model_font, anchor="lt")
        draw.text((panel_x, model_y + 42), count_text, fill=MUTED, font=count_font, anchor="lt")
        draw_lines(draw, count_lines[model], (panel_x, model_y + 78), count_font, MUTED, 33)
        draw.rectangle(
            (panel_x, photo_y, panel_x + panel_width - 1, photo_y + photo_size[1] - 1),
            fill=MAT,
        )
        canvas.paste(resized, (photo_x, photo_y))
        occupied_badges = []
        for number, detection in enumerate(model_results[model]["detections"], start=1):
            original = detection["box"]
            bounds = (
                photo_x + original["x1"] * sx,
                photo_y + original["y1"] * sy,
                photo_x + original["x2"] * sx,
                photo_y + original["y2"] * sy,
            )
            # Small bulbs need a thin border so their glass stays visible. Larger
            # targets use a dark outer stroke for contrast over snow and clothing.
            color = color_for_class(detection["class"])
            small_target = min(bounds[2] - bounds[0], bounds[3] - bounds[1]) < 35
            stroke = 2 if small_target else box_width
            if not small_target:
                draw.rectangle(bounds, outline=INK, width=stroke + 3)
            draw.rectangle(bounds, outline=color, width=stroke)
            # Dense bulbs, stars, and ornaments remain legible through the shared
            # class/color key; numeric text would hide the objects being checked.
            if count > 10:
                continue
            # Full names appear in the shared color legend. Compact box tags keep
            # adjacent light bulbs readable while preserving the actual class.
            tag = f"{number} [{detection['class']}]"
            tag_lines = wrap_text(tag, label_font, photo_size[0] - 20)
            badge_width = round(max(label_font.getlength(line) for line in tag_lines)) + 16
            badge_height = 29 * len(tag_lines) + 8
            badge_x = min(max(round(bounds[0]), photo_x), photo_x + photo_size[0] - badge_width)
            # Keep text outside the target whenever space permits, especially
            # for small bulbs whose visible light would otherwise be covered.
            above = round(bounds[1]) - badge_height - 6
            below = round(bounds[3]) + 6
            candidates = (above, below, above - badge_height - 6, below + badge_height + 6)
            badge_y = None
            for candidate in candidates:
                if not photo_y <= candidate <= photo_y + photo_size[1] - badge_height:
                    continue
                if any(
                    badge_x < right and badge_x + badge_width > left
                    and candidate < bottom and candidate + badge_height > top
                    for left, top, right, bottom in occupied_badges
                ):
                    continue
                badge_y = candidate
                break
            if badge_y is None:
                badge_y = min(max(above, photo_y), photo_y + photo_size[1] - badge_height)
            occupied_badges.append((badge_x, badge_y, badge_x + badge_width, badge_y + badge_height))
            draw.rectangle(
                (badge_x, badge_y, badge_x + badge_width, badge_y + badge_height), fill=color
            )
            draw_lines(draw, tag_lines, (badge_x + 8, badge_y + 4), label_font, INK, 29)
        layout[model] = {
            "photo_origin": [photo_x, photo_y],
            "photo_dimensions": {"width": photo_size[0], "height": photo_size[1]},
            "coordinate_scale": {"x": sx, "y": sy},
            "box_stroke_pixels": box_width,
            "small_target_box_stroke_pixels": 2,
            "small_target_threshold_pixels": 35,
            "detection_number_badges": count <= 10,
            "numbering": "One-based order in the saved response; not a confidence or manual label.",
            "class_indices": "Zero-based indices and exact names from the saved API response.",
        }
    draw_lines(draw, footer_lines, (margin, footer_y), footer_font, MUTED, footer_spacing)
    return canvas, layout


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path, nargs="+", required=True,
        help="Completed batch summary.json files; latest successful attempt per model is used",
    )
    parser.add_argument("--sources", type=Path, default=COMPANION_DIR / "sources/image-sources.json")
    parser.add_argument("--model", choices=MODELS, default="vlm-4b", help="Saved model response to render (default vlm-4b)")
    parser.add_argument("--only", nargs="+", metavar="CASE_ID", help="Build selected cases rather than all cases represented in the summaries")
    parser.add_argument("--output-dir", type=Path, default=COMPANION_DIR / "figures")
    parser.add_argument("--panel-width", type=int, default=1100, help="Maximum source-image display width (default 1100)")
    args = parser.parse_args(argv)
    if args.panel_width < 480:
        parser.error("--panel-width must be at least 480 pixels for readable labels.")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        sources = read_json(args.sources)
        if not isinstance(sources, list) or not sources:
            raise ValueError("The source ledger must contain photograph records.")
        if len({source["id"] for source in sources}) != len(sources):
            raise ValueError("Duplicate photograph IDs in the source ledger.")
        records = []
        summary_evidence = []
        for summary_path in args.summary:
            summary = read_json(summary_path)
            if not summary.get("finished") or not isinstance(summary.get("records"), list):
                raise ValueError("Completed batch summaries are required; errors are not zero detections.")
            summary_evidence.append({
                "file": relative_path(summary_path, COMPANION_DIR),
                "sha256": sha256(summary_path),
                "successful_responses": summary.get("successful_responses"),
                "failed_attempts": sum(record.get("status") != "ok" for record in summary["records"]),
            })
            for record in summary["records"]:
                records.append({
                    **record,
                    "_run_dir": summary_path.resolve().parent,
                    "_summary_path": summary_path.resolve(),
                })
        known_ids = {source["id"] for source in sources}
        # Older summaries can contain photographs replaced in the current article.
        # Keep their summary evidence, but render only sources in the active ledger.
        if args.only and any(
            record.get("case_id", record["image_id"]) in args.only
            and record["image_id"] not in known_ids for record in records
        ):
            raise ValueError("A selected case refers to an image missing from the source ledger.")
        records = [record for record in records if record["image_id"] in known_ids]
        case_images = {}
        for record in records:
            case_id = record.get("case_id", record["image_id"])
            if case_id in case_images and case_images[case_id] != record["image_id"]:
                raise ValueError(f"One case ID refers to different source images: {case_id}")
            case_images[case_id] = record["image_id"]
        wanted = set(args.only) if args.only else set(case_images)
        if not wanted or not wanted <= set(case_images):
            raise ValueError("Requested case IDs must be present in the supplied summaries.")
        # Failed attempts remain in their summaries but can never become empty detections.
        selected = {}
        for record in sorted(records, key=lambda record: record["requested_at_utc"]):
            if record.get("status") == "ok" and record.get("model") == args.model:
                case_id = record.get("case_id", record["image_id"])
                if case_id in wanted:
                    selected[(case_id, record["model"])] = record
        if len(selected) != len(wanted):
            raise ValueError(f"A successful {args.model} response is required for every selected case.")
        # Check every case before producing figures, so failed batches stop cleanly.
        validated = []
        source_by_id = {source["id"]: source for source in sources}
        case_order = list(dict.fromkeys(args.only)) if args.only else sorted(
            wanted, key=lambda item: (source_by_id[case_images[item]]["figure_number"], item)
        )
        for case_id in case_order:
            source = source_by_id[case_images[case_id]]
            image_records = [selected[(case_id, args.model)]]
            validated.append((case_id, source, load_results(source, image_records, COMPANION_DIR, args.model)))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = []
        built_at = datetime.now(timezone.utc).isoformat()
        for case_id, source, (image, source_path, upload_path, model_results, source_size, modifications) in validated:
            prompt = model_results[args.model]["prompt"]
            panel, layout = build_panel(image, model_results, source, args.panel_width)
            output_path = args.output_dir / f"{case_id}.jpg"
            panel.save(output_path, quality=95, subsampling=0)
            count = model_results[args.model]["detection_count"]
            count_label = "detection" if count == 1 else "detections"
            model_name = "VLM1 " + args.model.removeprefix("vlm-").upper()
            count_description = f"{model_name} returned {count} {count_label}."
            reduction = (
                f"resized to {image.width} × {image.height} before inference and "
                if source_size != image.size else ""
            )
            article_changes = (
                "Modified by LearnOpenCV: orientation normalized where needed, "
                "re-encoded, " + reduction + "resized without cropping, "
                "with actual model predictions and labels added."
            )
            manifest.append({
                "id": case_id,
                "case_id": case_id,
                "image_id": source["id"],
                "figure_number": len(manifest) + 1,
                "file": relative_path(output_path, COMPANION_DIR),
                "sha256": sha256(output_path),
                "dimensions": {"width": panel.width, "height": panel.height},
                "caption": f'Actual {model_name} results for the requested classes {prompt!r}. {count_description}',
                "alt": f'{source["alt"]} Actual detections for requested classes {prompt!r}. {count_description}',
                "creditMarkdown": modified_credit(source, modifications),
                "articleCreditMarkdown": modified_credit(source, article_changes),
                "built_at_utc": built_at,
                "source_file": relative_path(source_path, COMPANION_DIR),
                "source_sha256": sha256(source_path),
                "source_dimensions_after_orientation": {"width": source_size[0], "height": source_size[1]},
                "source_url": source["source_url"],
                "creator": source["creator"],
                "creator_profile_url": source["creator_profile_url"],
                "license_name": source["license_name"],
                "license_url": source["license_url"],
                "uploaded_file": relative_path(upload_path, COMPANION_DIR),
                "uploaded_sha256": sha256(upload_path),
                "uploaded_dimensions": {"width": image.width, "height": image.height},
                "batch_summaries": summary_evidence,
                "prompt": prompt,
                "classes": model_results[args.model]["classes"],
                "class_legend": [{"index": index, "name": name, "color": color_for_class(index)}
                                 for index, name in enumerate(model_results[args.model]["classes"])],
                "modifications": modifications,
                "models": model_results,
                "layout": layout,
                "cropped": False,
                "is_generated": bool(source.get("is_generated", False)),
                "source_kind": source.get("source_kind", "synthetic" if source.get("is_generated") else "photograph"),
                "generation_evidence_file": source.get("generation_evidence_file"),
                "visual_inspection_completed": False,
            })
            print(f"{case_id}: {model_name}={count}; {panel.width}x{panel.height}")
        manifest_path = args.output_dir / "derivative-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved {len(manifest)} result figures and {relative_path(manifest_path, COMPANION_DIR)}")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
