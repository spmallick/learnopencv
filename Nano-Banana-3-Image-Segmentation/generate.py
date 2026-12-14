"""Opt-in, one-image Gemini REST requests. The offline workflow never needs a key."""

import argparse
import base64
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent
URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
REVISION = "2026-05-20"
MODEL = "gemini-nano-banana-3"


def request_body(image, spec):
    """Serialize an image in its original encoding. Prompts live in a readable file."""
    payload = image.read_bytes()
    if payload.startswith(b"\xff\xd8"):
        mime = "image/jpeg"
    elif payload.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    else:
        raise ValueError("Choose an oriented PNG or JPEG image.")
    fmt = {"type": "image", "mime_type": "image/png", "image_size": "1K"}
    if spec["mode"] == "alpha":
        fmt["background"] = "transparent"
    return {
        "model": MODEL,
        "input": [
            {"type": "image", "mime_type": mime, "data": base64.b64encode(payload).decode("ascii")},
            {"type": "text", "text": spec["prompt"]},
        ],
        "response_format": fmt,
        "generation_config": {"thinking_level": "high"},
        "store": False,
    }


def get_png(body):
    """Read only the final model image, never a thinking step or input echo."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY to opt into a billable request.")
    response = requests.post(
        URL,
        json=body,
        timeout=(15, 300),
        headers={"x-goog-api-key": key, "Api-Revision": REVISION},
    )
    if response.status_code == 429:
        raise RuntimeError("Gemini returned HTTP 429. Check available paid quota and rate limits.")
    if not response.ok:
        raise RuntimeError(
            f"Gemini returned HTTP {response.status_code}. Check model access, request and quota."
        )
    reply = response.json()
    images = [
        part
        for step in reply.get("steps", [])
        if step.get("type") == "model_output"
        for part in step.get("content", [])
        if part.get("type") == "image" and part.get("data")
    ]
    if len(images) != 1:
        raise RuntimeError(
            f"Expected exactly one model image, received {len(images)}. Status {reply.get('status')}"
        )
    data = base64.b64decode(images[0]["data"], validate=True)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("The response was not a lossless PNG.")
    return data, reply.get("usage")


def generate(task, spec, image, destination):
    path = destination / (task + ".png")
    meta = path.with_suffix(".json")
    if path.exists() or meta.exists():
        raise FileExistsError("Choose a fresh output directory. Existing results are preserved.")
    destination.mkdir(parents=True, exist_ok=True)
    body = request_body(image, spec)
    png, usage = get_png(body)
    decoded = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError("Invalid PNG response.")
    info = dict(
        model=MODEL,
        revision=REVISION,
        utc=datetime.now(timezone.utc).isoformat(),
        input=image.name,
        input_sha256=sha256(image.read_bytes()).hexdigest(),
        png_sha256=sha256(png).hexdigest(),
        shape=list(decoded.shape),
        task=task,
        spec=spec,
        usage=usage,
        response_format=body["response_format"],
        generation_config=body["generation_config"],
    )
    path.write_bytes(png)
    meta.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return path


def main():
    specs = json.loads((ROOT / "prompts.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=specs)
    parser.add_argument(
        "--input", type=Path, help="Override example image. Adjust prompts for your scene."
    )
    parser.add_argument("--out", type=Path, default=Path("live"))
    parser.add_argument(
        "--send", action="store_true", help="Submit one potentially billable request"
    )
    args = parser.parse_args()
    spec = specs[args.task]
    image = args.input or ROOT / "inputs" / spec["image"]
    if args.send:
        print(generate(args.task, spec, image, args.out))
    else:
        print(
            "Dry run. Use --send to submit this image and prompt to Google.",
            image,
            spec["prompt"],
            sep="\n",
        )


if __name__ == "__main__":
    main()
