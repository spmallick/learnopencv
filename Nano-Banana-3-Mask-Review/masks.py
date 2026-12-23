"""Measure candidate masks and round-trip reviewed instances through COCO."""
from pathlib import Path
from hashlib import sha256
import json
import shutil

import cv2
import numpy as np
from pycocotools import mask as coco

from palette import align, nearest_labels, suggest_colors

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
POINTS = json.loads((DATA / "points.json").read_text())
RUN = json.loads((DATA / "run.json").read_text())
PAIRS = POINTS["pairs"]
CREDIT = ("Profpcde, Stack of spruce logs near Wernigerode, Germany – front view A, "
          "CC0 1.0. LearnOpenCV resized the photo, added two bars and marked points. "
          "Masks derived from a saved Nano Banana 3 response.")
SOURCE = ("https://commons.wikimedia.org/wiki/File:Stack_of_spruce_logs_near_"
          "Wernigerode,_Germany_%E2%80%93_front_view_A.jpg")
LICENSE = "https://creativecommons.org/publicdomain/zero/1.0/"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def verify_inputs():
    for name, expected in json.loads((ROOT / "checksums.json").read_text()).items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Input changed: {name}")
    if (digest(DATA / "response.png") != RUN["png_sha256"] or
            digest(DATA / "logs_split.png") != RUN["input_sha256"]):
        raise ValueError("Input or response differs from the API record.")


def read(name):
    image = cv2.imread(str(DATA / name), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {name}")
    return image


def load_scene(separation=24):
    """Return a BGR input and integer labels, both on the source pixel grid."""
    verify_inputs()
    image = read("logs_split.png")
    rgb = cv2.cvtColor(read("response.png"), cv2.COLOR_BGR2RGB)
    options = dict(RUN["spec"]["discovery"], separation=separation)
    colors = suggest_colors(rgb, **options)
    labels, _ = nearest_labels(rgb, colors)
    return image, align(labels, image.shape)


def box(mask):
    """COCO boxes use x, y, width, height. Include every nonzero pixel."""
    return list(cv2.boundingRect(np.ascontiguousarray(mask, dtype=np.uint8)))


def area(mask):
    return int(np.count_nonzero(mask))


def barrier(shape):
    strip = np.zeros(shape[:2], bool)
    for start, stop in POINTS["bands"]:
        strip[start:stop] = True
    return strip


def select(ids, points, min_size=100):
    """Compare four rules on a single decoded label. Do not edit the source IDs."""
    if min_size < 1 or len(points) != 2:
        raise ValueError("Supply two points and a positive minimum size.")
    labels = []
    for x, y in points:
        if not (0 <= x < ids.shape[1] and 0 <= y < ids.shape[0]):
            raise ValueError("Point outside the source frame.")
        labels.append(int(ids[y, x]))
    if labels[0] == 0 or labels[0] != labels[1]:
        raise ValueError("Pick two foreground pixels with the same label.")
    raw = ids == labels[0]
    n, components, stats, _ = cv2.connectedComponentsWithStats(
        raw.astype(np.uint8), connectivity=8
    )
    picks = [int(components[y, x]) for x, y in points]
    if picks[0] == picks[1]:
        raise ValueError("Both points land in one component. Check for a bridge.")
    sizes = stats[:, cv2.CC_STAT_AREA]
    # Component zero is the complement of the input. Never accept it by size.
    large = (sizes >= min_size)
    large[0] = False
    masks = {
        "raw": raw,
        "largest": components == (1 + np.argmax(sizes[1:])),
        "minimum": large[components],
        "pair": np.isin(components, picks),
    }
    return {"label": labels[0], "components": n - 1,
            "sizes": sorted(sizes[1:].tolist(), reverse=True),
            "picked_sizes": [int(sizes[j]) for j in picks], "masks": masks}


def audit(ids, index, min_size=100):
    """Use one-based log numbers. The other 49 marks are sparse checks only."""
    if not 1 <= index <= len(PAIRS):
        raise ValueError("Log number must be in 1..10.")
    points = PAIRS[index - 1]
    item = select(ids, points, min_size)
    marks = [p[0] for p in PAIRS] + POINTS["others"]
    pair = item["masks"]["pair"]
    results = {}
    for rule, mask in item.pop("masks").items():
        x, y, w, h = box(mask)
        results[rule] = dict(
            area=area(mask), bbox=[x, y, w, h], box_area=w*h,
            hits=sum(bool(mask[v, u]) for u, v in points),
            other_marks=[j for j, (u, v) in enumerate(marks, 1)
                         if j != index and mask[v, u]],
            outside_pair=area(mask & ~pair), missing_from_pair=area(pair & ~mask),
            on_bar=area(mask & barrier(mask.shape)))
    return dict(log=index, **item, rules=results)


def ring_control():
    """Independent reference from the drawing recipe, never from the prediction."""
    image = read("ring.png")
    y, x = np.indices(image.shape[:2])
    d2 = (x - 576)**2 + (y - 384)**2
    band = (x >= 491) & (x < 661) & (y >= 36) & (y < 732)
    reference = (d2 >= 152**2) & (d2 <= 298**2) & ~band
    gray = cv2.cvtColor(read("visible.jpg"), cv2.COLOR_BGR2GRAY)
    predicted = align((gray >= 128).astype(np.uint8), image.shape).astype(bool)
    return image, predicted, reference


def encode(mask):
    """Encode a single nonempty binary instance for JSON."""
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all() or not np.any(mask):
        raise ValueError("Expected a nonempty binary 2D mask.")
    rle = coco.encode(np.asfortranarray(mask, dtype=np.uint8))
    return {"size": rle["size"], "counts": rle["counts"].decode("ascii")}


def annotation(mask, number):
    rle = encode(mask)
    return dict(id=number, image_id=1, category_id=1, iscrowd=0,
                segmentation=rle, area=int(coco.area(rle)),
                bbox=coco.toBbox(rle).astype(int).tolist())


def validate(doc, original):
    """Check the decoded file against the caller's final pixel arrays."""
    if len(doc["images"]) != 1 or len(doc["annotations"]) != len(original):
        raise ValueError("Expected one image and a record per selected object.")
    frame = doc["images"][0]
    expected_shape = (frame["height"], frame["width"])
    seen = set()
    for a in doc["annotations"]:
        i = a["id"]
        if i not in original or i in seen or a["image_id"] != frame["id"]:
            raise ValueError("Missing, repeated or mislinked instance.")
        seen.add(i)
        if a["category_id"] != doc["categories"][0]["id"] or a["iscrowd"] != 0:
            raise ValueError("Unexpected class or crowd flag.")
        restored = coco.decode(a["segmentation"])
        if restored.shape != expected_shape or not np.array_equal(restored, original[i]):
            raise ValueError("The exported pixels changed.")
        if a["bbox"] != box(restored) or a["area"] != area(restored):
            raise ValueError("Box or area does not match the saved mask.")


def export_example(folder, scene, selected):
    """Keep the incomplete woodpile labels out of the complete ring dataset."""
    if scene not in ("ring", "logs") or not selected:
        raise ValueError("Specify ring or logs and at least one selected instance.")
    logs = scene == "logs"
    name = "logs_split.png" if logs else "ring.png"
    h, w = read(name).shape[:2]
    if any(m.shape != (h, w) for m in selected.values()):
        raise ValueError("Mask does not match image dimensions.")
    if not logs and (list(selected) != [1] or not np.array_equal(selected[1], ring_control()[2])):
        raise ValueError("The complete control must match the exact visible ring.")
    if logs:
        check_targets(selected)
    directory = Path(folder) / ("partial_review" if logs else "complete_control")
    directory.mkdir(parents=True, exist_ok=True)
    img = dict(id=1, file_name=name, height=h, width=w)
    doc = dict(info={"description": "PARTIAL. Selected log ends only." if logs else
                     "One complete synthetic control. LearnOpenCV."},
               images=[img], categories=[dict(id=1, name="log end" if logs else "ring")],
               annotations=[annotation(m, i) for i, m in selected.items()])
    if logs:
        doc["info"].update(credit=CREDIT, source=SOURCE, license=LICENSE)
    validate(doc, selected)
    shutil.copyfile(DATA / name, directory / name)
    path = directory / ("partial-instances.json" if logs else "instances.json")
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    validate(json.loads(path.read_text(encoding="utf-8")), selected)
    return path


def check_targets(selected):
    occupied = np.zeros(read("logs_split.png").shape[:2], bool)
    marks = [p[0] for p in PAIRS] + POINTS["others"]
    for i, mask in selected.items():
        if not 1 <= i <= len(PAIRS) or mask.shape != occupied.shape:
            raise ValueError("Unexpected target or grid.")
        if not all(mask[y, x] for x, y in PAIRS[i-1]):
            raise ValueError("A required point is missing.")
        if any(mask[y, x] for j, (x, y) in enumerate(marks, 1) if j != i):
            raise ValueError("The mask includes a point on another log.")
        if np.any(mask & barrier(mask.shape)) or np.any(mask & occupied):
            raise ValueError("The mask intersects a bar or another selected log.")
        occupied |= mask.astype(bool)
