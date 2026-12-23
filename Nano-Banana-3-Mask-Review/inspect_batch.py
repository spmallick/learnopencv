"""Local batch review. Decisions are bound to the dataset and to the exact source bytes."""
import base64
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
from batch import ROOT, as_record, diagnostics, digest, subset, export
from reviewer import runs


def fingerprint(batch):
    rows = [(i, digest(frame["source"])) for i, frame in batch.images.items()]
    data = [rows, batch.categories, batch.jobs, [as_record(a) for a in batch.items]]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def write_browser(batch, folder):
    images = {}
    for i, frame in batch.images.items():
        path = frame["source"]
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        images[i] = dict(name=path.name, credit=frame["credit"], width=frame["width"],
                         height=frame["height"], src=f"data:{mime};base64," +
                         base64.b64encode(path.read_bytes()).decode())
    by_id = {a.id: a for a in batch.items}
    rows = diagnostics(batch)
    for row in rows:
        row["runs"] = runs(by_id[row["id"]].mask)
    data = dict(images=images, rows=rows, jobs=batch.jobs, key=fingerprint(batch))
    template = (ROOT / "batch.template").read_text(encoding="utf-8")
    value = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    path = Path(folder) / "batch-review.html"
    path.write_text(template.replace("/*DATA*/", value), encoding="utf-8")
    return path


def read_review(batch, path):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("version") != 1 or record.get("key") != fingerprint(batch):
        raise ValueError("Decisions belong to another batch.")
    accepted, used = [], {}
    for row, item in zip(record["decisions"], batch.items, strict=True):
        if row["id"] != item.id or row["status"] not in ("pending", "accept", "reject", "flag"):
            raise ValueError("Invalid review ID or status.")
        if row["status"] != "accept":
            continue
        edits = row["toggle"]
        if (any(type(n) is not int or not 0 <= n < item.mask.size for n in edits)
                or sorted(set(edits)) != edits):
            raise ValueError("Invalid edit positions.")
        mask = item.mask.copy()
        mask.ravel()[np.asarray(edits, dtype=np.intp)] ^= True
        if not mask.any() or int(mask.sum()) != row["area"]:
            raise ValueError("Empty mask or browser area mismatch.")
        # This tutorial's visible-pixel policy assigns each pixel to only one object.
        occupied = used.setdefault(item.image_id, np.zeros_like(mask))
        if np.any(mask & occupied):
            raise ValueError(f"Resolve overlapping accepted masks in image {item.image_id}.")
        occupied |= mask
        accepted.append(replace(item, mask=mask))
    return accepted


def import_review(batch, decisions, folder):
    selected = read_review(batch, decisions)
    if not selected:
        return None
    return export(subset(batch, selected), folder, "partial")
