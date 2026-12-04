#!/usr/bin/env python3
"""Request VLM1 boxes for one photograph and save the actual response and overlay."""

from __future__ import annotations

import argparse
import colorsys
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from PIL import Image, ImageDraw, ImageFont, ImageOps
import requests


ENDPOINT = "https://api.ultralytics.com/v1/predict"
MODELS = ("vlm-4b",)
COLORS = ("#ffcc33", "#44ddcc", "#ff7799", "#88bbff", "#cc99ff", "#ff9966")


def color_for_class(index: int) -> str:
    """Keep each API class index the same color across images."""
    if index < len(COLORS):
        return COLORS[index]
    red, green, blue = colorsys.hsv_to_rgb((index * 0.61803398875) % 1, 0.6, 1)
    return f"#{round(red * 255):02x}{round(green * 255):02x}{round(blue * 255):02x}"


def validate_classes(classes: object) -> list[str]:
    """Require an ordered, unambiguous list of API class descriptions."""
    if (
        not isinstance(classes, list) or not 1 <= len(classes) <= 200
        or any(not isinstance(name, str) or not name.strip() for name in classes)
    ):
        raise ValueError("Provide between 1 and 200 nonempty class descriptions.")
    if len(set(classes)) != len(classes):
        raise ValueError("Class descriptions must be unique within one request.")
    return classes


def class_counts(detections: list[dict], classes: list[str]) -> list[dict]:
    """Include explicit zeros for requested classes that have no returned boxes."""
    return [
        {"index": index, "name": name,
         "count": sum(detection["class"] == index for detection in detections)}
        for index, name in enumerate(classes)
    ]


class InferenceHTTPError(RuntimeError):
    """Keep non-success response evidence without exposing the authorization key."""

    def __init__(self, model: str, response: requests.Response, api_key: str):
        super().__init__(
            f"{model} returned HTTP {response.status_code}. "
            "Check your Platform key, upload size, account access, and API limits. "
            "The request was not retried automatically."
        )
        self.status_code = response.status_code
        self.retry_after = response.headers.get("Retry-After")
        key_bytes = api_key.encode("utf-8")
        self.body_redacted = key_bytes in response.content
        self.response_body = response.content.replace(key_bytes, b"[REDACTED_KEY]")


def utc_now() -> str:
    """Use UTC in saved evidence so runs can be compared across machines."""
    return datetime.now(timezone.utc).isoformat()


def prepare_image(path: Path, max_side: int = 2048) -> tuple[Image.Image, bytes]:
    """Normalize orientation, limit dimensions, and encode the common upload."""
    with Image.open(path) as source:
        source_size = source.size
        image = ImageOps.exif_transpose(source).convert("RGB")
    oriented_size = image.size
    if max_side > 0:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    image.info["vlm1_source_size"] = list(source_size)
    image.info["vlm1_oriented_size"] = list(oriented_size)
    buffer = io.BytesIO()
    # An in-memory JPEG keeps high-resolution photo uploads reasonably small.
    # The downloaded source file stays unchanged; upload and overlay are derivatives.
    image.save(buffer, format="JPEG", quality=95, subsampling=0)
    return image, buffer.getvalue()


def preparation_metadata(image: Image.Image, max_side: int) -> dict:
    """Describe geometric and encoding changes for reproducibility and credits."""
    oriented_size = image.info["vlm1_oriented_size"]
    resized = list(image.size) != oriented_size
    resize_change = (
        f"downscaled from {oriented_size[0]}x{oriented_size[1]} to "
        f"{image.width}x{image.height}"
        if resized else "no resizing"
    )
    return {
        "source_size": image.info["vlm1_source_size"],
        "oriented_size": oriented_size,
        "uploaded_size": list(image.size),
        "maximum_uploaded_side": max_side,
        "resized": resized,
        "resize_filter": "Pillow LANCZOS" if resized else None,
        "upload_changes": f"EXIF orientation normalized; {resize_change}; RGB JPEG quality 95",
    }


def detections_from_response(
    payload: object, size: tuple[int, int], classes: list[str] | None = None
) -> list[dict]:
    """Reject malformed responses or coordinates for a different image size."""
    if not isinstance(payload, dict):
        raise ValueError("The API response must be a JSON object.")
    images = payload.get("images")
    if not isinstance(images, list) or len(images) != 1:
        raise ValueError("Expected exactly one image in the API response.")
    entry = images[0]
    if not isinstance(entry, dict):
        raise ValueError("The returned image entry must be an object.")
    width, height = size
    if entry.get("shape") != [height, width]:
        raise ValueError("Returned image dimensions do not match the uploaded photo.")
    results = entry.get("results")
    if not isinstance(results, list):
        raise ValueError("The returned results field must be a list.")
    for result in results:
        if not isinstance(result, dict) or not isinstance(result.get("name"), str):
            raise ValueError("Each detection must have a class name.")
        index = result.get("class")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("Each detection must have a nonnegative integer class index.")
        if classes is not None and (
            index >= len(classes) or result["name"] != classes[index]
        ):
            raise ValueError("A returned class index/name does not match the requested classes.")
        box = result.get("box")
        if not isinstance(box, dict):
            raise ValueError("Each detection must have a pixel-coordinate box.")
        coordinates = [box.get(key) for key in ("x1", "y1", "x2", "y2")]
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in coordinates
        ):
            raise ValueError("Box coordinates must be finite numbers.")
        x1, y1, x2, y2 = coordinates
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("A returned box falls outside the uploaded image.")
    return results


def draw_detections(image: Image.Image, detections: list[dict]) -> Image.Image:
    """Draw only returned boxes and names; VLM1 does not return confidence scores."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    font_size = max(14, round(min(image.size) / 55))
    font = ImageFont.load_default(size=font_size)
    line_width = max(2, round(min(image.size) / 400))
    for detection in detections:
        box = detection["box"]
        bounds = tuple(box[key] for key in ("x1", "y1", "x2", "y2"))
        color = color_for_class(detection["class"])
        label = f"[{detection['class']}] {detection['name']}"
        draw.rectangle(bounds, outline=color, width=line_width)
        # Put the label inside the image, above the box when space permits.
        text_box = draw.textbbox((0, 0), label, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        left = max(0, min(bounds[0], image.width - text_width - 8))
        top = max(0, bounds[1] - text_height - 10)
        draw.rectangle(
            (left, top, left + text_width + 8, top + text_height + 8), fill=color
        )
        draw.text(
            (left + 4, top + 4 - text_box[1]),
            label,
            fill="black",
            font=font,
        )
    return annotated


def predict(model: str, classes: list[str], photo: bytes, api_key: str):
    """Send one multipart request and measure its complete client-side duration."""
    # Repeated classes fields are the API's documented class-prompt interface.
    fields = [("model", model)] + [("classes", name) for name in classes]
    started_at = utc_now()
    start = time.perf_counter()
    response = requests.post(
        ENDPOINT,
        headers={"Authorization": f"Bearer {api_key}"},
        data=fields,
        files={"file": ("input.jpg", photo, "image/jpeg")},
        timeout=(10, 120),
        allow_redirects=False,
    )
    elapsed = time.perf_counter() - start
    if response.status_code != 200:
        # Do not dump request headers or server error bodies into logs.
        raise InferenceHTTPError(model, response, api_key)
    try:
        payload = response.json()
    except requests.exceptions.JSONDecodeError as error:
        raise ValueError("The API did not return valid JSON.") from error
    return payload, response.content, started_at, elapsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Input photograph")
    parser.add_argument(
        "--classes", nargs="+", required=True, help="Quoted class descriptions"
    )
    parser.add_argument("--model", choices=MODELS, default="vlm-4b")
    parser.add_argument("--output-dir", type=Path, default=Path("results/runs"))
    parser.add_argument(
        "--max-side", type=int, default=2048,
        help="Maximum uploaded image side in pixels; 0 keeps full size (default 2048)",
    )
    args = parser.parse_args(argv)
    if not args.image.is_file():
        parser.error(f"Input image does not exist: {args.image}")
    try:
        validate_classes(args.classes)
    except ValueError as error:
        parser.error(str(error))
    if args.max_side < 0:
        parser.error("--max-side must be nonnegative.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    api_key = os.environ.get("ULTRALYTICS_API_KEY", "").strip()
    if not api_key:
        print("Set ULTRALYTICS_API_KEY to your Platform API key.", file=sys.stderr)
        return 2
    try:
        image, photo = prepare_image(args.image, args.max_side)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        # Each invocation gets its own directory so earlier evidence is preserved.
        run_dir = Path(tempfile.mkdtemp(prefix=f"{args.image.stem}-", dir=args.output_dir))
        (run_dir / "input.upload.jpg").write_bytes(photo)
        models = (args.model,)
        for model in models:
            payload, raw, started_at, elapsed = predict(model, args.classes, photo, api_key)
            # Save the unmodified successful response before validating its shape.
            (run_dir / f"{model}.response.json").write_bytes(raw)
            metadata = {
                "model": model,
                "endpoint": ENDPOINT,
                "requested_at_utc": started_at,
                "client_request_seconds": elapsed,
                "classes": args.classes,
                "source_filename": args.image.name,
                "source_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest(),
                "uploaded_sha256": hashlib.sha256(photo).hexdigest(),
                **preparation_metadata(image, args.max_side),
            }
            (run_dir / f"{model}.run.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
            detections = detections_from_response(payload, image.size, args.classes)
            draw_detections(image, detections).save(
                run_dir / f"{model}.annotated.jpg", quality=95
            )
            print(f"{model}: {len(detections)} boxes; request {elapsed:.3f} s")
        print(f"Saved actual responses and overlays to {run_dir.resolve()}")
        return 0
    except requests.RequestException:
        print("Request failed or timed out; no automatic retry was made.", file=sys.stderr)
    except InferenceHTTPError as error:
        (run_dir / f"{model}.error-response.txt").write_bytes(error.response_body)
        print(f"Error: {error}", file=sys.stderr)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
