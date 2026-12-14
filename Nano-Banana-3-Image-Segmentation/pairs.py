"""Check if two visible parts share an instance without connecting through a barrier."""

from collections import defaultdict
import json

import cv2
import numpy as np

from masks import ROOT, align, decode, read_image, TASKS

# The points were chosen on the photographs before obtaining any of the four maps.
# Each pair identifies a single physical object. Each extra point is a different object.
PROBES = json.loads((ROOT / "probes.json").read_text())


def add_bands(source, bands):
    """Rebuild the blocked input. Intervals use zero-based [start, stop) rows."""
    result = source.copy()
    for start, stop in bands:
        result[start:stop] = (188, 110, 23)  # BGR
    return result


def sample(ids, xy):
    """A 5 x 5 majority. An uncertain patch or a majority of background gives ID 0."""
    x, y = xy
    patch = ids[y - 2 : y + 3, x - 2 : x + 3]
    if patch.shape != (5, 5):
        raise ValueError("A test point is too close to the image edge.")
    counts = np.bincount(patch.ravel())
    label = int(counts.argmax())
    if counts[label] < 13:
        return 0, (x, y), int(counts[label])
    # Component tests need a pixel carrying the winning ID, even if the center differs.
    yy, xx = np.where(patch == label)
    nearest = np.argmin((xx - 2) ** 2 + (yy - 2) ** 2)
    return label, (x + int(xx[nearest]) - 2, y + int(yy[nearest]) - 2), int(counts[label])


def score(ids, probes):
    """Compare IDs only within one image. Never use spatial proximity to fix predictions."""
    groups = probes["pairs"] + [[pt] for pt in probes["others"]]
    readings = [[sample(ids, xy) for xy in group] for group in groups]
    owners = defaultdict(set)
    for index, group in enumerate(readings, 1):
        for label, _, _ in group:
            if label:
                owners[label].add(index)

    pairs = []
    for index, (upper, lower) in enumerate(readings[:len(probes["pairs"])], 1):
        a, (x, y), n = upper
        b, (u, v), m = lower
        same = a == b and a > 0
        connected = False
        if same:
            # Use the original aligned map. Erasing the band here would hide a false bridge.
            components = cv2.connectedComponents((ids == a).astype(np.uint8), connectivity=8)[1]
            connected = bool(components[y, x] == components[v, u])
        shared = sorted(owners[a] - {index}) if same else []
        pairs.append(dict(target=index, ids=[a, b], votes=[n, m], same=same,
                          connected=connected, shared_with=shared,
                          isolated=bool(same and not connected and not shared)))
    # Negative control: pair each upper point with each *other* lower point.
    wrong_matches = sum(
        top["ids"][0] != 0 and top["ids"][0] == bottom["ids"][1]
        for top in pairs for bottom in pairs if top["target"] != bottom["target"]
    )
    primary = [group[0][0] for group in readings]
    interior = np.concatenate([ids[start + 2 : stop - 2] for start, stop in probes["bands"]])
    return dict(
        wrong_matches=wrong_matches, wrong_pairs=len(pairs) * (len(pairs) - 1),
        primary=primary, detected=sum(v != 0 for v in primary),
        distinct=len(set(primary) - {0}), pairs=pairs,
        same=sum(p["same"] for p in pairs),
        separate=sum(p["same"] and not p["connected"] for p in pairs),
        isolated=sum(p["isolated"] for p in pairs),
        missed=sum(0 in p["ids"] for p in pairs),
        reused={str(k): sorted(v) for k, v in owners.items() if len(v) > 1},
        band_foreground=int(np.count_nonzero(interior)), band_pixels=int(interior.size),
    )


def check_scenes(labels):
    results = {}
    for scene, probes in PROBES.items():
        src = read_image(ROOT / "inputs" / (scene + ".png"))
        split = read_image(ROOT / "inputs" / (scene + "_split.png"))
        np.testing.assert_array_equal(add_bands(src, probes["bands"]), split)
        for key in (scene, scene + "_split"):
            results[key] = score(labels[key], probes)
            if key == scene:
                # The control photograph has no inserted barrier.
                del results[key]["band_foreground"], results[key]["band_pixels"]
    return results


def rescore(name, raw_path, separation):
    """Try another color separation on the very same response. No further requests."""
    spec = TASKS[name].copy()
    spec["discovery"] = dict(spec["discovery"], separation=separation)
    source = read_image(ROOT / "inputs" / spec["image"])
    native = decode(read_image(raw_path), spec)[0]
    return score(align(native, source.shape), PROBES[name.removesuffix("_split")])
