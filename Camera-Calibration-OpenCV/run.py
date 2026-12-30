"""Reproduce the LearnOpenCV camera calibration and held-out checks."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from calibration import (
    DATA, OUTLIER, SAMPLE, SIZE, compare_models, evaluate, observations,
    perspective_rms, pose_errors, read_image, read_manifest,
    save_csv, undistort,
)
from plot_errors import plot_errors
from coverage_plot import draw as draw_coverage


def run(out, source_dir=None, *, cached=False):
    # Check the original examples and the metadata used to investigate image 1.
    manifest = read_manifest()
    print("GoPro photo settings in the fixed-camera Wide folder",
          dict(Counter(v["setting"] for v in manifest)))
    fit, tests = observations(source_dir, cached=cached)
    print(f"Complete boards in {len(fit)} of 46 calibration and {len(tests)} of 171 test photos")
    if OUTLIER not in fit or not tests:
        raise RuntimeError("Missing target view or no test boards. Check the image set.")
    models = compare_models(fit)
    first = models["all_default"]
    largest = max(first.errors, key=first.errors.get)
    share = first.errors[OUTLIER] ** 2 / sum(e ** 2 for e in first.errors.values())
    print(f"Largest error in the first fit: {largest} ({first.errors[largest]:.3f} px)")
    print(f"Image 1 contributes {share:.2%} of the squared error.")
    print(f"One homography on image 1: {perspective_rms(fit[OUTLIER]):.3f} px")
    # Keep the diagnostic residuals separate from the original 40-view fit.
    # Here only the pose of image 1 is estimated, with 39-view intrinsics.
    standard = models["kept_default"]
    residuals = pose_errors(standard, fit[OUTLIER], np.ones(540, dtype=bool))
    gaps = np.linalg.norm(residuals, axis=1)
    print(f"Image 1 with refitted intrinsics: median {np.median(gaps):.2f}, max {gaps.max():.2f} px")
    rows = evaluate(models, tests)
    n_better = sum(r["kept_rational"] < r["kept_default"] for r in rows)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for key, model in models.items():
        scores = np.array([r[key] for r in rows])
        stats[key] = {
            "fit_views": len(model.errors), "fit_rms_px": model.rms,
            "test_views": len(scores), "test_median_px": float(np.median(scores)),
            "test_p90_px": float(np.percentile(scores, 90)),
            "test_pooled_rms_px": float(np.sqrt(np.mean(scores**2))),
        }
        print(f"{key:15s} fit {model.rms:.6f} px, median on new photos {np.median(scores):.4f} px")
    print(f"Rational model lower than the 39-view standard model on {n_better}/{len(rows)} photos.")
    report = dict(opencv=cv.__version__, numpy=np.__version__, models=stats,
                  squared_error_fraction=share, rational_lower=n_better)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save_csv(out / "test_results.csv", rows)
    save_csv(out / "calibration_errors.csv", [
        {"file": name, **{key: m.errors.get(name, "") for key, m in models.items()}}
        for name in fit
    ])
    rational = models["kept_rational"]
    np.savez(out / "camera.npz", K=standard.K, dist=standard.dist, K_rational=rational.K,
             dist_rational=rational.dist, size=SIZE)
    image_dir = Path(source_dir) if source_dir is not None else DATA / "GoPro"
    image = read_image(image_dir / SAMPLE)
    corrected = undistort(image, standard)
    if not cv.imwrite(str(out / "undistorted.jpg"), corrected, [cv.IMWRITE_JPEG_QUALITY, 90]):
        raise IOError("Could not save corrected photo")
    plot_errors(rows, out / "held-out-errors.png")
    draw_coverage(fit, tests, rows, out)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, default=Path("output"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--source-dir", type=Path, help="Detect boards in all 217 original Wide JPEGs")
    mode.add_argument("--cached", action="store_true", help="Use saved corner detections for both sets")
    args = ap.parse_args()
    try:
        run(args.output_dir, args.source_dir, cached=args.cached)
    except (FileNotFoundError, ValueError) as error:
        ap.error(str(error))
