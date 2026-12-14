"""Recompute article measurements and figures from the supplied files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from annotate import ROOT, TASKS, bundled_raw, run, write_json
from controls import counters, ring
from pairs import check_scenes
from matting import hair_measurements
from masks import align, difference, nearest_labels, read_image, rgb_map, save, suggest_colors


def verify_inputs():
    manifest = json.loads((ROOT / "checksums.json").read_text())
    for relative, expected in manifest.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Changed input or prompt file: {relative}")
    return len(manifest)


def measure_bag(labels):
    """Use a second prediction as a probe, plus a hand-chosen 20 x 20 interior patch."""
    bag = labels["referring"] == 1
    if not bag.any():
        raise ValueError("No bag mask was found for the overlap test.")
    overlaps = {}
    for name in ("binary", "binary2", "binary3", "semantic", "semantic2", "semantic3", "instances"):
        people = labels[name] > 0 if name == "instances" else labels[name] == 1
        hits = int((people & bag).sum())
        overlaps[name] = dict(
            pixels=hits,
            percent=100 * hits / int(bag.sum()),
            patch=int(people[442:462, 439:459].sum()),
        )
    return dict(
        area=int(bag.sum()),
        overlaps=overlaps,
        box_comparison=difference(bag, labels["guided"] == 2),
    )


def dense_probe(fine):
    """Count different IDs at known centers. A matching count alone cannot prove alignment."""
    _, truth, centers = counters()
    rgb = rgb_map(read_image(bundled_raw("dense")))
    # Change only the RGB separation. Keep the support threshold fixed.
    coarse_colors = suggest_colors(rgb, minimum=0.002, separation=48)
    coarse = align(nearest_labels(rgb, coarse_colors)[0], truth.shape)
    result = {}
    for threshold, ids in ((48, coarse), (16, fine)):
        probes = [int(ids[y, x]) for x, y in centers]
        result[str(threshold)] = dict(
            unique_nonzero=len(set(probes) - {0}), missed=probes.count(0), probes=probes
        )
    return result


def partial_panoptic(semantic, instances, out):
    """Example policy for road and people only. Reserve 0 for excluded or uncertain areas."""
    # Road gets segment 1. Keep a person ID only where the two maps agree on class.
    pan = np.zeros(semantic.shape, dtype=np.uint8)
    pan[(semantic == 4) & (instances == 0)] = 1
    agreed = (semantic == 1) & (instances > 0)
    pan[agreed] = instances[agreed].astype(np.uint16) + 1
    segments = []
    for index in np.unique(pan):
        if index:
            segments.append(
                dict(
                    id=int(index),
                    category="road" if index == 1 else "person",
                    pixels=int((pan == index).sum()),
                )
            )
    save(out / "people-road-ids.png", pan)
    write_json(out / "people-road.json", {"void": 0, "segments": segments})
    return pan


def replay(out):
    """The offline path never calls the Gemini API."""
    verify_inputs()
    out = Path(out)
    labels, reports = {}, {}
    for name in TASKS:
        labels[name], reports[name] = run(name, out)
    return labels, reports


def analyze(labels, reports, out):
    out = Path(out)
    _, visible, whole = ring()
    results = {
        "wood": check_scenes(labels),
        "hair": hair_measurements(read_image(bundled_raw("hair"))),
        "bag": measure_bag(labels),
        "visible": difference(visible, labels["visible"]),
        "amodal": difference(whole, labels["amodal"]),
        "dense": dense_probe(labels["dense"]),
        "absent": int(np.count_nonzero(labels["absent"])),
        "bicycle": reports["bicycle"]["outer_fill_native"],
        "bag_polygons": reports["referring"]["polygon_audit"][1],
    }
    pan = partial_panoptic(labels["semantic"], labels["instances"], out)
    results["people_road"] = {
        "void": int((pan == 0).sum()),
        "road": int((pan == 1).sum()),
        "people": int((pan > 1).sum()),
    }
    write_json(out / "measurements.json", results)
    return results, pan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    ids, reports = replay(args.out)
    results, pan = analyze(ids, reports, args.out)
    from figures import render

    render(ids, reports, results, pan, args.out / "figures")
    print("Wrote measurements, masks, candidate annotations and figures to", args.out)
