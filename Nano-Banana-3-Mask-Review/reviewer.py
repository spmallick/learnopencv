"""Create a portable browser review sheet. Import decisions with load_decisions."""
import base64
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from masks import (DATA, ROOT, PAIRS, POINTS, CREDIT, LICENSE, SOURCE, box,
                   area, check_targets, digest, select)


def key(ids):
    params = (digest(DATA / "points.json") + digest(DATA / "logs_split.png") +
              digest(DATA / "response.png")).encode()
    return sha256(params + ids.tobytes()).hexdigest()


def runs(mask):
    """Flat half-open intervals in row-major order, only for the browser buffer."""
    steps = np.diff(np.r_[0, mask.ravel().astype(np.int8), 0])
    return np.flatnonzero(steps).tolist()


def panel(ids):
    samples = []
    for i, pts in enumerate(PAIRS, 1):
        r = select(ids, pts)
        samples.append(dict(label=r["label"], points=pts, n=r["components"],
                            masks={k: runs(m) for k, m in r["masks"].items()},
                            box=box(r["masks"]["pair"])))
    data = dict(image=base64.b64encode((DATA / "logs_split.png").read_bytes()).decode(),
                targets=samples, bars=POINTS["bands"], marks=[p[0] for p in PAIRS]+POINTS["others"],
                key=key(ids), w=ids.shape[1], h=ids.shape[0])
    return ((ROOT / "reviewer.template").read_text(encoding="utf-8")
            .replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
            .replace("@CREDIT@", CREDIT).replace("@SOURCE@", SOURCE).replace("@LICENSE@", LICENSE))


def write_reviewer(ids, target):
    p = Path(target)
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(panel(ids), encoding="utf-8")
    return p


def load_decisions(ids, path):
    """Reject stale or invalid edits. The reader explicitly selects the file."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("version") != 1 or record.get("key") != key(ids):
        raise ValueError("Review belongs to a different image, point set or decoder result.")
    rows = record["decisions"]
    if len(rows) != len(PAIRS):
        raise ValueError("Expected a decision for each of the ten targets.")
    selected = {}
    for i, (row, pts) in enumerate(zip(rows, PAIRS), 1):
        if row["log"] != i or row["status"] not in ("accept", "flag", "pending"):
            raise ValueError("Invalid decision or target order.")
        if row["status"] != "accept":
            continue
        mask = select(ids, pts)["masks"]["pair"].copy()
        edits = row["toggle"]
        if any(type(n) is not int or not 0 <= n < ids.size for n in edits):
            raise ValueError("Invalid edit coordinate.")
        if edits != sorted(set(edits)):
            raise ValueError("Expected unique sorted edit coordinates.")
        mask.ravel()[np.array(edits, dtype=np.intp)] ^= True
        if area(mask) != row["area"] or box(mask) != row["bbox"]:
            raise ValueError("Browser and Python disagree on edited area or box.")
        selected[i] = mask
    check_targets(selected)
    return selected
