"""Build Python references from bundled web assets, or export new scenes.

The default reads the included JPEGs and packed 16-bit inverse-depth PNGs;
it does not modify them and needs no model weights or external source files.
A --config JSON array exports new presets from photos and native depth YAML.
Each entry needs id,title,image,depth,focusPoints, with x,y in source pixels.
Relative source paths resolve beside the config. Published scene coordinates
are normalized as px/(width-1), py/(height-1).
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import cv2 as cv
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "python"))
from refocus import Renderer


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundled_scenes():
    """Use the lossless packed maps already shipped with the browser demo."""
    scenes = json.loads((PROJECT / "web/assets/scenes.json").read_text())
    for scene in scenes:
        scene["image"] = PROJECT / "web/assets" / scene["image"]
        scene["depth"] = PROJECT / "web/assets" / scene["depth"]
        scene["depth_format"] = "packed-q16"
        scene["focusPoints"] = [dict(point, x=point["x"] * (scene["width"] - 1),
                                    y=point["y"] * (scene["height"] - 1))
                                for point in scene["focusPoints"]]
    return scenes


def read_depth(path, size):
    stored = cv.FileStorage(str(path), cv.FILE_STORAGE_READ)
    if not stored.isOpened():
        raise ValueError(f"Cannot open depth: {path}")
    try:
        depth = stored.getNode("depth").mat()
    finally:
        stored.release()
    if depth is None or depth.shape != size or np.any(np.isnan(depth)) or np.any(depth <= 0):
        raise ValueError(f"Depth must contain positive distances/+inf and match source: {path}")
    return depth


def write_image(path, image, options=None):
    if not cv.imwrite(str(path), image, options or []):
        raise OSError(f"Cannot write {path}")


def export_scene(scene, args):
    identifier = scene["id"]
    if not identifier or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in identifier):
        raise ValueError("Scene ids must use lowercase ASCII letters, digits, hyphens or underscores")
    source_path, depth_path = Path(scene["image"]).resolve(), Path(scene["depth"]).resolve()
    source = cv.imread(str(source_path), cv.IMREAD_COLOR)
    if source is None:
        raise ValueError(f"Cannot decode source photo: {source_path}")
    height, width = source.shape[:2]
    bundled = scene.get("depth_format") == "packed-q16"
    if bundled:
        # Read the packaged codecs directly; never re-encode the preset assets.
        image_path, packed_path = source_path, depth_path
        decoded, packed = source, cv.imread(str(depth_path), cv.IMREAD_COLOR)
        if packed is None or packed.shape != source.shape or np.any(packed[..., 0]):
            raise ValueError(f"Invalid packed inverse-depth PNG: {depth_path}")
        restored = ((packed[..., 2].astype(np.uint16) << 8) | packed[..., 1].astype(np.uint16))
        q = restored.astype(np.float32) / 65535
        raw, size = q, (width, height)
    else:
        depth = read_depth(depth_path, (height, width))
        raw = Renderer(source, depth).inverse_depth
        # Keep the original near/far range when resizing normalized inverse depth.
        scale = min(1.0, args.width / width, args.height / height)
        size = (max(1, math.floor(width * scale + .5)), max(1, math.floor(height * scale + .5)))
        photo = cv.resize(source, size, interpolation=cv.INTER_AREA)
        q = cv.resize(raw, size, interpolation=cv.INTER_LINEAR)
        q16 = np.floor(np.clip(q, 0, 1) * 65535 + .5).astype(np.uint16)
        image_path = args.assets_dir / f"{identifier}.jpg"
        packed_path = args.assets_dir / f"{identifier}-depth.png"
        write_image(image_path, photo, [cv.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
        # imwrite takes BGR; the browser must see R=high, G=low, B=0.
        packed_bgr = np.zeros((*q.shape, 3), np.uint8)
        packed_bgr[..., 2] = q16 >> 8
        packed_bgr[..., 1] = q16 & 255
        write_image(packed_path, packed_bgr, [cv.IMWRITE_PNG_COMPRESSION, 9])
        # Read the codecs back so Python references use the actual exported bytes.
        decoded, packed = cv.imread(str(image_path)), cv.imread(str(packed_path))
        restored = ((packed[..., 2].astype(np.uint16) << 8) | packed[..., 1].astype(np.uint16))
        if not np.array_equal(q16, restored) or np.any(packed[..., 0]):
            raise AssertionError("Packed depth did not round-trip losslessly")
        q = restored.astype(np.float32) / 65535
    distances = np.full(q.shape, np.inf, np.float64)
    np.divide(1.0, q.astype(np.float64), out=distances, where=q > 0)
    renderer = Renderer(decoded, distances, depth_range=(1.0, np.inf))
    if not np.array_equal(renderer.inverse_depth, q):
        raise AssertionError("Reference normalization changed decoded q")
    preparation_seconds = None
    if not args.geometry_dir:
        started = time.perf_counter()
        renderer._prepare()
        preparation_seconds = time.perf_counter() - started
    # Browser geometry may use a different nearest-seed algorithm. Optional
    # exported Float32 fields isolate renderer comparisons from that difference.
    if args.geometry_dir:
        base = args.geometry_dir
        renderer._geometry = np.fromfile(base / f"{identifier}-geometry.f32", np.float32).reshape(q.shape)
        rgb = np.fromfile(base / f"{identifier}-background.f32", np.float32).reshape(*q.shape, 4)
        renderer._background = np.ascontiguousarray(rgb[..., :3][..., ::-1])
        renderer._background_depth = np.fromfile(base / f"{identifier}-backgroundDepth.f32", np.float32).reshape(q.shape)
    rgba = cv.cvtColor(decoded, cv.COLOR_BGR2RGBA)
    background_rgba = np.dstack((renderer._background[..., ::-1], np.ones(q.shape, np.float32)))
    np.savez_compressed(args.reference_dir / f"{identifier}-reference.npz",
                        rgba=rgba, depth=q, geometry=renderer._geometry,
                        background=background_rgba, backgroundDepth=renderer._background_depth)
    points, results = [], []
    for index, point in enumerate(scene["focusPoints"]):
        x = min(size[0] - 1, max(0, math.floor(float(point["x"]) * size[0] / width + .5)))
        y = min(size[1] - 1, max(0, math.floor(float(point["y"]) * size[1] / height + .5)))
        focus = renderer.sample_focus(x, y)
        started = time.perf_counter()
        output = renderer.render(focus, args.strength, args.focus_width)
        elapsed = time.perf_counter() - started
        name = f"{identifier}-focus-{index + 1}.png"
        write_image(args.reference_dir / name, output)
        points.append(dict(label=point["label"], x=x / max(1, size[0] - 1), y=y / max(1, size[1] - 1)))
        results.append(dict(label=point["label"], point=[x, y], focus=focus,
                            output=name, render_seconds=elapsed))
    if not np.array_equal(renderer.render(.5, 0, args.focus_width), decoded):
        raise AssertionError("Zero strength changed decoded source pixels")
    published = dict(id=identifier, title=scene["title"], image=image_path.name, depth=packed_path.name,
                     width=size[0], height=size[1], focusPoints=points,
                     credit="AI-generated sample image · Depth estimated with Depth Pro 2 Large · Refocusing runs on your device.",
                     alt=scene.get("alt", scene["title"] + ": AI-generated photo for clicking between distinct depths"))
    report = dict(id=identifier, source=str(source_path), source_dimensions=[width, height],
                  dimensions=list(size), jpeg_quality=None if bundled else args.jpeg_quality, image_bytes=image_path.stat().st_size,
                  depth_bytes=packed_path.stat().st_size, maximum_q_quantization_error=float(np.max(
                      np.abs(cv.resize(raw, size, interpolation=cv.INTER_LINEAR) - q))),
                  strength=args.strength, focus_width=args.focus_width, preparation_seconds=preparation_seconds,
                  geometry="browser-import" if args.geometry_dir else "OpenCV-reference", focuses=results)
    credit = dict(id=identifier, AI_generated=True, credit="AI-generated with OpenAI image generation",
                  description="Synthetic demo photograph; people are fictional. No depth ground truth is supplied.",
                  source_sha256=digest(source_path), depth_source_sha256=digest(depth_path),
                  image_sha256=digest(image_path), depth_sha256=digest(packed_path),
                  depth="Estimated offline with Depth Pro 2 Large through native OpenCV DNN; normalized inverse depth, not calibrated meters.")
    return published, report, credit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional source-scene JSON array")
    parser.add_argument("--only", nargs="+", help="Export only these scene ids; preserve all other assets and manifest entries")
    parser.add_argument("--assets-dir", type=Path, default=PROJECT / "web/assets")
    parser.add_argument("--reference-dir", type=Path, default=PROJECT / "outputs/qa/web-reference")
    parser.add_argument("--geometry-dir", type=Path, help="Optional JS geometry/background Float32 fixture directory")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--strength", type=float, default=7)
    parser.add_argument("--focus-width", type=float, default=.015)
    args = parser.parse_args()
    if min(args.width, args.height) < 8 or not 1 <= args.jpeg_quality <= 100:
        parser.error("Dimensions must be at least8; JPEG quality must be in[1,100]")
    if args.config:
        scenes = json.loads(args.config.read_text())
        for scene in scenes:
            for key in ("image", "depth"):
                path = Path(scene[key]).expanduser()
                scene[key] = path if path.is_absolute() else args.config.resolve().parent / path
    else:
        scenes = bundled_scenes()
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    args.reference_dir.mkdir(parents=True, exist_ok=True)
    selected = [scene for scene in scenes if not args.only or scene["id"] in args.only]
    if args.only and set(args.only) - {scene["id"] for scene in selected}:
        parser.error("--only contains an unknown scene id")
    exported = [export_scene(scene, args) for scene in selected]
    manifests = [item[0] for item in exported]
    credits = [item[2] for item in exported]
    reports = [item[1] for item in exported]
    if args.only:
        def merge(existing, additions):
            by_id = {item["id"]: item for item in existing}
            by_id.update({item["id"]: item for item in additions})
            return list(by_id.values())
        for name, additions in (("scenes.json", manifests), ("credits.json", credits)):
            path = args.assets_dir / name
            if path.exists():
                additions[:] = merge(json.loads(path.read_text()), additions)
        path = args.reference_dir / "report.json"
        if path.exists():
            reports = merge(json.loads(path.read_text())["scenes"], reports)
    # Reference-only runs leave the bundled manifests and provenance untouched.
    if args.config:
        for name, data in (("scenes.json", manifests), ("credits.json", credits)):
            (args.assets_dir / name).write_text(json.dumps(data, indent=2) + "\n")
    (args.reference_dir / "report.json").write_text(
        json.dumps(dict(opencv=cv.__version__, scenes=reports), indent=2) + "\n")
    print(json.dumps([item[1] for item in exported], indent=2))
    print(f"VALIDATION PASSED: browser assets and decoded-image references in {args.reference_dir}")


if __name__ == "__main__":
    main()
