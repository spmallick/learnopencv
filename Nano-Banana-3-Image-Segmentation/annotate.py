"""Offline annotation and diagnostic exports. No account or network required."""

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from pycocotools import mask as coco

from masks import ROOT, TASKS, align, decode, difference, external_fill, overlay, read_image, save


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def rle(mask):
    """Store the column-major scan as a JSON-safe COCO run-length encoding."""
    encoded = coco.encode(np.asfortranarray(mask, dtype=np.uint8))
    encoded["counts"] = encoded["counts"].decode("ascii")
    # Test the serialized representation, including disconnected islands and holes.
    back = coco.decode(json.loads(json.dumps(encoded)))
    if not np.array_equal(mask, back):
        raise ValueError("COCO round trip changed the mask.")
    return encoded


def polygons(mask, category):
    """Two candidate exports for a single simple region. Report reconstruction errors."""
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1 or cv2.contourArea(contours[0]) == 0:
        return None, None, {"skipped": "Empty, degenerate, disconnected or contains holes."}
    h, w = mask.shape
    pts = contours[0].reshape(-1, 2)
    # YOLO uses a zero-based class and normalized (x,y) pairs. Re-read the text.
    coords = (pts / [w, h]).ravel()
    row = str(category - 1) + " " + " ".join(f"{v:.8f}" for v in coords)
    parsed = np.array(row.split()[1:], np.float64).reshape(-1, 2)
    xy = np.rint(parsed * [w, h]).astype(np.int32)
    approx = cv2.fillPoly(np.zeros_like(mask), [xy], 1)
    # Polygon rasterizers have different pixel conventions. Measure both.
    poly = [pts.ravel().tolist()]
    rec = coco.decode(coco.merge(coco.frPyObjects(poly, h, w)))
    return (
        row,
        poly,
        {"yolo_opencv": difference(mask, approx), "coco_polygon": difference(mask, rec)},
    )


def export_instances(folder, image, ids, spec):
    """An annotation per target. Grouping people by class would destroy identity."""
    h, w = ids.shape
    categories = [{"id": i, "name": name} for i, name in enumerate(spec["classes"], 1)]
    records, poly_records, yolo, checks = [], [], [], {}
    for target in np.unique(ids):
        if target == 0:
            continue
        key = int(target)
        cat = key if spec["mode"] == "guided" else 1
        mask = (ids == key).astype(np.uint8)
        segmentation = rle(mask)
        x, y, width, height = cv2.boundingRect(mask)
        common = dict(id=key, image_id=1, category_id=cat, iscrowd=0)
        records.append(
            dict(
                **common,
                segmentation=segmentation,
                area=int(mask.sum()),
                bbox=[x, y, width, height],
            )
        )
        row, poly, checks[key] = polygons(mask, cat)
        if row is not None:
            yolo.append(row)
            coded = coco.merge(coco.frPyObjects(poly, h, w))
            poly_records.append(
                dict(
                    **common,
                    segmentation=poly,
                    area=int(coco.area(coded)),
                    bbox=coco.toBbox(coded).tolist(),
                )
            )
    metadata = dict(
        images=[dict(id=1, width=w, height=h, file_name=image.name)], categories=categories
    )
    write_json(folder / "coco-rle.json", dict(**metadata, annotations=records))
    # Never emit a partial polygon dataset if even one instance would disappear.
    if records and len(yolo) == len(records):
        write_json(folder / "coco-polygons.json", dict(**metadata, annotations=poly_records))
        (folder / (image.stem + ".txt")).write_text("\n".join(yolo) + "\n", encoding="utf-8")
    return checks


def bundled_raw(task):
    """The app downloads are JPEGs. Use the original PNG for API generations."""
    png = ROOT / "raw" / (task + ".png")
    return png if png.is_file() else png.with_suffix(".jpg")


def run(task, output, raw=None, image=None, threshold=128):
    spec = TASKS[task]
    image = image or ROOT / "inputs" / spec["image"]
    original = read_image(image)
    if original.ndim != 3 or original.shape[2] != 3:
        raise ValueError("Supply a three-channel source photograph or render.")
    data = read_image(raw or bundled_raw(task))
    native, palette, uncertain = decode(data, spec, threshold)
    ids = align(native, original.shape)
    folder = Path(output) / task
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Use a fresh output folder to avoid stale labels: {folder}")
    folder.mkdir(exist_ok=True, parents=True)
    if image.name in {"ids.png", "overlay.png", "review.png", "mask.png"}:
        raise ValueError("Rename the source image to avoid a collision with an output file.")
    shutil.copyfile(image, folder / image.name)
    save(folder / "ids.png", ids)
    save(folder / "review.png", align(uncertain.astype(np.uint8), original.shape) * 255)
    save(folder / "overlay.png", overlay(original, ids, palette))
    stats = dict(
        mode=spec["mode"],
        classes=spec["classes"],
        palette_rgb=palette,
        threshold=threshold,
        native_hw=list(native.shape),
        source_hw=list(ids.shape),
        pixels_per_id=np.bincount(ids.ravel(), minlength=len(palette) + 1).tolist(),
        review_pixels_native=int(uncertain.sum()),
    )
    if len(palette) == 1:
        save(folder / "mask.png", ids * 255)
    if spec["mode"] in {"object", "guided", "alpha", "instances"}:
        stats["polygon_audit"] = export_instances(folder, image, ids, spec)
    if spec["mode"] == "alpha":
        # Save the matte on the native output grid. Resizing would change its values.
        from matting import composite

        save(folder / "alpha.png", data[:, :, 3])
        save(folder / "soft.png", composite(data))
        save(folder / "hard.png", composite(data, threshold=threshold))
        stats["outer_fill_native"] = difference(native, external_fill(native))
    write_json(folder / "report.json", stats)
    return ids, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["all", *TASKS])
    p.add_argument("--out", default=Path("results"), type=Path)
    p.add_argument("--raw", type=Path, help="A model map for one task, e.g. live/guided.png")
    p.add_argument("--input", type=Path, help="Original image paired with --raw")
    p.add_argument("--threshold", type=int, default=128)
    a = p.parse_args()
    if a.task == "all" and (a.raw or a.input):
        p.error("Only one task at a time accepts overrides.")
    if a.input and not a.raw:
        p.error("--input requires its own --raw map.")
    for name in TASKS if a.task == "all" else [a.task]:
        ids, report = run(name, a.out, a.raw, a.input, a.threshold)
        print(f"{name:12s} {np.count_nonzero(ids):7d} foreground pixels  {a.out / name}")


if __name__ == "__main__":
    main()
