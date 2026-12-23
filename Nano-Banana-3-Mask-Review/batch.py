"""One manifest, many mask images, one COCO file. No network access here."""
from dataclasses import dataclass, replace
from pathlib import Path
import csv
import json
import shutil

import cv2
import numpy as np
from pycocotools.coco import COCO

from masks import ROOT, annotation, area, box, digest, verify_inputs
from palette import align, nearest_labels, suggest_colors


@dataclass
class Candidate:
    id: int                  # Unique throughout the dataset
    image_id: int
    category_id: int         # Shared across images
    task: str
    local_id: int            # Meaningful only within one response
    mask: np.ndarray         # Boolean, on the photograph's pixel grid


@dataclass
class Batch:
    images: dict
    categories: dict
    maps: dict
    items: list
    jobs: list

    def for_image(self, number):
        return [item for item in self.items if item.image_id == number]


def saved_plan():
    verify_inputs()
    return json.loads((ROOT / "batch.json").read_text(encoding="utf-8"))


def read_pixels(path):
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit image at {path}")
    return pixels


def decode_job(pixels, spec, shape):
    """Separate colors before resizing. Never interpolate an object ID."""
    mode = spec["mode"]
    if mode == "alpha":
        if pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError("Expected a transparent cutout.")
        labels = pixels[:, :, 3] >= 128
    else:
        if pixels.ndim == 3 and pixels.shape[2] == 4 and np.any(pixels[:, :, 3] != 255):
            raise ValueError("Unexpected transparency in a flat map.")
        rgb = (cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB) if pixels.ndim == 2 else
               cv2.cvtColor(pixels[:, :, :3], cv2.COLOR_BGR2RGB))
        if mode == "object":
            labels = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) >= 128
        elif mode == "instances":
            # A near-black response is an empty proposal, never a confirmed negative.
            if rgb.max() < 32:
                labels = np.zeros(rgb.shape[:2], np.uint8)
            else:
                colors = suggest_colors(rgb, **spec.get("discovery", {}))
                labels, _ = nearest_labels(rgb, colors)
        else:
            raise ValueError("Expected instances, object or alpha. Class maps need a different decoder.")
    return align(labels.astype(np.uint8), shape)


def index_rows(rows, key):
    indexed = {row[key]: row for row in rows}
    if not rows or len(indexed) != len(rows):
        raise ValueError(f"Missing rows or duplicate {key}.")
    return indexed


def annotate(plan, root=ROOT):
    """Every job names one category. Retain the image even when a task returns no mask."""
    categories = {i: c["name"] for i, c in index_rows(plan["categories"], "id").items()}
    frames = index_rows(plan["images"], "id")
    index_rows(plan["jobs"], "task")
    if any(type(i) != int or i < 1 for i in [*categories, *frames]):
        raise ValueError("Use positive integer IDs.")
    if len(set(categories.values())) != len(categories):
        raise ValueError("Duplicate category name.")
    images, maps, items, jobs = {}, {}, [], []
    for i, frame in frames.items():
        source = Path(root) / frame["file"]
        pixels = read_pixels(source)
        h, w = pixels.shape[:2]
        images[i] = dict(id=i, source=source, width=w, height=h, credit=frame["credit"])
    if len({r["source"].name for r in images.values()}) != len(frames):
        raise ValueError("Use unique source filenames.")
    pairs = set()
    for job in plan["jobs"]:
        i, c, task = job["image_id"], job["category_id"], job["task"]
        if i not in images or c not in categories or (i, c) in pairs:
            raise ValueError("Unknown image/category or duplicate image-category job.")
        pairs.add((i, c))
        frame = images[i]
        if job["spec"]["image"] != frame["source"].name:
            raise ValueError("Prompt belongs to another image.")
        raw = read_pixels(Path(root) / job["response"])
        ids = decode_job(raw, job["spec"], (frame["height"], frame["width"]))
        maps[task] = ids
        labels = [int(v) for v in np.unique(ids) if v]
        jobs.append(dict(task=task, image_id=i, category_id=c, category=categories[c],
                         count=len(labels), status="pending" if labels else "check empty response"))
        for label in labels:
            items.append(Candidate(len(items) + 1, i, c, task, label, ids == label))
    if {i for i, _ in pairs} != set(images):
        raise ValueError("Every image needs at least one job.")
    return Batch(images, categories, maps, items, jobs)


def diagnostics(batch):
    """Overlap is counted once per pixel, even when more than two jobs claim it."""
    rows = []
    for i, frame in batch.images.items():
        coverage = np.zeros((frame["height"], frame["width"]), np.uint16)
        items = batch.for_image(i)
        for item in items:
            coverage += item.mask
        for item in items:
            mask = item.mask
            components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1
            overlap = area(mask & (coverage > 1))
            x, y, w, h = box(mask)
            rows.append(dict(id=item.id, image_id=i, category=batch.categories[item.category_id],
                             task=item.task, local_id=item.local_id, components=components,
                             overlap_pixels=overlap, area=area(mask), x=x, y=y, width=w, height=h,
                             status="pending"))
    return rows


def as_record(item):
    record = annotation(item.mask, item.id)
    record.update(image_id=item.image_id, category_id=item.category_id)
    return record


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(batch, folder, stage="candidates"):
    """Write a portable dataset with a fresh folder and image-level credits."""
    descriptions = {
        "candidates": "Unreviewed proposals. Check every image for missing or extra objects.",
        "partial": "Partial review. Includes only explicitly accepted objects.",
        "controls": "Complete synthetic references from LearnOpenCV drawing equations.",
    }
    dst = Path(folder) / stage
    description = descriptions[stage]
    dst.mkdir(parents=True, exist_ok=False)
    (dst / "images").mkdir()
    doc = dict(info={"description": description}, images=[], annotations=[], licenses=[],
               categories=[dict(id=k, name=v) for k, v in batch.categories.items()])
    for i, frame in batch.images.items():
        source, credit = frame["source"], frame["credit"]
        file_name = "images/" + source.name
        shutil.copyfile(source, dst / file_name)
        doc["licenses"].append(dict(id=i, name=credit["license"], url=credit["url"]))
        doc["images"].append(dict(id=i, file_name=file_name, height=frame["height"],
                                  width=frame["width"], license=i, credit=credit))
    for item in batch.items:
        doc["annotations"].append(as_record(item))
    path = dst / "instances.json"
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if stage == "candidates":
        write_csv(dst / "jobs.csv", batch.jobs)
        if batch.items:
            write_csv(dst / "review.csv", diagnostics(batch))
    validate_export(path, batch)
    return path


def validate_export(path, batch):
    """Catch duplicate IDs before COCO builds its indexes and check every saved pixel."""
    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    if len(doc["annotations"]) != len(batch.items):
        raise ValueError("Wrong number of annotations.")
    category_rows = index_rows(doc["categories"], "id")
    if {i: c["name"] for i, c in category_rows.items()} != batch.categories:
        raise ValueError("Changed categories.")
    if set(index_rows(doc["images"], "id")) != set(batch.images):
        raise ValueError("Changed images.")
    if batch.items:
        index_rows(doc["annotations"], "id")
    db = COCO(str(path))
    for i, frame in batch.images.items():
        image = db.imgs[i]
        if (image["file_name"] != "images/" + frame["source"].name or
                image["height"] != frame["height"] or image["width"] != frame["width"] or
                digest(path.parent / image["file_name"]) != digest(frame["source"])):
            raise ValueError("Changed source image or dimensions.")
    if set(db.anns) != {a.id for a in batch.items}:
        raise ValueError("Changed annotation IDs.")
    for item in batch.items:
        record = db.anns[item.id]
        restored = db.annToMask(record)
        frame = batch.images[item.image_id]
        if (record["image_id"] != item.image_id or record["category_id"] != item.category_id
                or record["iscrowd"] != 0 or restored.shape != (frame["height"], frame["width"])
                or not np.array_equal(restored, item.mask)
                or record["area"] != area(restored) or record["bbox"] != box(restored)):
            raise ValueError(f"COCO mismatch for annotation {item.id}")
    return db


def subset(batch, items):
    images = {a.image_id for a in items}
    categories = {a.category_id for a in items}
    return Batch({i: r for i, r in batch.images.items() if i in images},
                 {i: c for i, c in batch.categories.items() if i in categories}, {}, items, [])


def correct_controls(batch):
    """Use known centers to match the disks. Reject ambiguous matches rather than guessing."""
    from controls import counters, ring
    board, labels, centers = counters()
    original, reference, _ = ring()
    disks = {a.local_id: a for a in batch.items if a.task == "dense"}
    target, = [a for a in batch.items if a.task == "visible"]
    np.testing.assert_array_equal(original, read_pixels(batch.images[target.image_id]["source"]))
    np.testing.assert_array_equal(board, read_pixels(batch.images[disks[1].image_id]["source"]))
    keys = [int(batch.maps["dense"][y, x]) for x, y in centers]
    if 0 in keys or len(set(keys)) != len(centers) or set(keys) != set(disks):
        raise ValueError("Centers do not identify each predicted counter exactly once.")
    corrected, errors = [], []
    pairs = [(disks[key], labels == n) for n, key in enumerate(keys, 1)]
    for item, exact in [*pairs, (target, reference)]:
        extra, missed = item.mask & ~exact, exact & ~item.mask
        fixed = (item.mask & ~extra) | missed
        np.testing.assert_array_equal(fixed, exact)
        corrected.append(replace(item, mask=fixed))
        errors.append(dict(id=item.id, category=batch.categories[item.category_id],
                           extra=area(extra), missed=area(missed),
                           before=box(item.mask), after=box(fixed)))
    return subset(batch, corrected), errors


def largest_piece(mask):
    labels, components, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if labels < 2:
        raise ValueError("Empty target.")
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return components == biggest


def counter_test(batch, controls):
    """Only the synthetic board guarantees one connected region per object."""
    originals = {a.id: a.mask for a in batch.items}
    rows = []
    for item in controls.items:
        if item.task != "dense":
            continue
        raw = originals[item.id]
        exact = item.mask
        def measure(mask):
            x, y, width, height = box(mask)
            return [width * height, area(mask & exact) / area(mask | exact)]
        before, iou = measure(raw)
        after, clean_iou = measure(largest_piece(raw))
        expected, _ = measure(exact)
        rows.append(dict(id=item.id, before=before, after=after, reference=expected,
                         iou=iou, clean_iou=clean_iou))
    return rows
