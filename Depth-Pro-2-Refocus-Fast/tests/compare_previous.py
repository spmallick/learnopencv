"""Optional extraction check against the adjacent original Gaussian preview.

Pass --original-project /path/to/Depth-Pro-2-Refocus and --depth depth.yml from
either fast application's native DNN export. The original project is needed
only for this development check; it is not a dependency of the fast demo.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-project", required=True, type=Path)
    parser.add_argument("--depth", required=True, type=Path)
    parser.add_argument("--input", type=Path, default=ROOT / "assets/lipstick.png")
    args = parser.parse_args()
    sys.path.insert(0, str(args.original_project.resolve()))
    from refocus.preview import GaussianPreviewRenderer
    from refocus.render import RefocusRenderer

    spec = importlib.util.spec_from_file_location("fast_refocus", ROOT / "python/refocus.py")
    fast = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fast)
    image = cv.imread(str(args.input))
    storage = cv.FileStorage(str(args.depth), cv.FILE_STORAGE_READ)
    depth = storage.getNode("depth").mat()
    storage.release()
    full = fast.Renderer(image, depth)
    summary = {}
    for label, photo, distances in (("source", image, depth),
                                    ("preview", *fast.fit_preview(image, depth)[:2])):
        old = GaussianPreviewRenderer(RefocusRenderer(photo, distances, full.depth_range))
        new = fast.Renderer(photo, distances, full.depth_range)
        sx, sy = photo.shape[1] / image.shape[1], photo.shape[0] / image.shape[0]
        for subject, (x, y) in (("lipstick", (370, 305)), ("face", (1025, 425))):
            point = (int(np.floor(x * sx + .5)), int(np.floor(y * sy + .5)))
            focus = new.sample_focus(*point)
            previous, current = old.render(focus, 28, .025), new.render(focus, 28, .025)
            difference = np.abs(previous.astype(np.int16) - current.astype(np.int16))
            metrics = {"mean_absolute_error": float(difference.mean()),
                       "maximum_absolute_error": int(difference.max()),
                       "changed_pixels": int(np.any(difference, axis=2).sum())}
            summary[f"{label}-{subject}"] = metrics
            if metrics["maximum_absolute_error"] > 1:
                raise AssertionError(f"Extraction changed the fast renderer: {metrics}")
    print(json.dumps(summary, indent=2))
    print("VALIDATION PASSED: previous Gaussian preview preserved within one byte level")


if __name__ == "__main__":
    main()
