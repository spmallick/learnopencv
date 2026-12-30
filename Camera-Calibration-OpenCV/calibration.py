"""GoPro checkerboard experiment by Minakshi Das and Satya Mallick, LearnOpenCV.

All coordinates are in the original 5184 x 3888 frame. See CREDITS.md for
source, licence and processing details for the photos and derived measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import struct

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SIZE = (5184, 3888)  # OpenCV expects width, height
PATTERN = (27, 20)   # inner corners, columns first
OUTLIER = "image (1).JPG"
SAMPLE = "image (144).JPG"


def board_points(pattern=PATTERN, square=1.0):
    """Model a flat target in square units. Physical scale only affects translation."""
    cols, rows = pattern
    xyz = np.zeros((cols * rows, 3), dtype=np.float32)
    xyz[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return xyz


def read_image(path):
    image = cv.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot open {path}")
    if image.shape[1::-1] != SIZE:
        raise ValueError(f"Expected an original {SIZE[0]} x {SIZE[1]} image at {path}")
    return image


def detect(image, pattern=PATTERN, scale=0.4):
    """Match the video experiment. Search small, then refine at full resolution."""
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    small = cv.resize(gray, None, fx=scale, fy=scale)
    found, corners = cv.findChessboardCornersSB(small, pattern)
    if not found:
        return None
    # Coordinates must be back in the original frame before cornerSubPix.
    start = (corners / scale).astype(np.float32)
    stop = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    refined = cv.cornerSubPix(gray, start, (11, 11), (-1, -1), stop)
    return refined.reshape(-1, 2)


def photo_setting(path):
    """Read only the GoPro PRES string from an original JPEG's APP6 segment.

    Reference for the key, type, size and repeat fields: https://github.com/gopro/gpmf-parser
    This small reader handles the HERO9 files in this dataset, not arbitrary camera files.
    """
    with Path(path).open("rb") as stream:
        if stream.read(2) != b"\xff\xd8":
            raise ValueError("Expected a JPEG file")
        while True:
            marker = stream.read(2)
            if len(marker) != 2 or marker[0] != 255 or marker[1] in (0xda, 0xd9):
                return None
            length = int.from_bytes(stream.read(2), "big")
            if length < 2:
                raise ValueError("Invalid JPEG segment length")
            raw = stream.read(length - 2)
            if marker == b"\xff\xe6" and raw.startswith(b"GoPro\0DEVC"):
                break

    def entries(data):
        offset = 0
        while offset + 8 <= len(data):
            tag, kind, width, count = struct.unpack_from(">4scBH", data, offset)
            start = offset + 8
            size = width * count
            if start + size > len(data):
                raise ValueError("Incomplete metadata entry")
            yield tag, kind, data[start:start + size]
            # The next key begins on a four-byte boundary.
            offset = start + ((size + 3) // 4) * 4

    for key, kind, payload in entries(raw[6:]):
        if key == b"DEVC" and kind == b"\0":
            for field, form, value in entries(payload):
                if field == b"PRES" and form == b"c":
                    return value.decode("ascii").rstrip("\0")
    return None


def read_manifest():
    with (DATA / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_points():
    """Read the original detected coordinates. The cache contains no model fit."""
    with np.load(DATA / "detected_corners.npz", allow_pickle=False) as z:
        fit = dict(zip(z["fit_files"].tolist(), z["fit_xy"], strict=True))
        test = dict(zip(z["test_files"].tolist(), z["test_xy"], strict=True))
    if set(fit) & set(test) or (len(fit), len(test)) != (40, 154):
        raise ValueError("Unexpected image split")
    return fit, test


def verify_photo(directory, row):
    """Verify the file identity before using its pixels and embedded lens setting."""
    path = Path(directory) / row["file"]
    if not path.is_file():
        tip = "Run python fetch_photos.py first." if Path(directory) == DATA / "GoPro" else "Check --source-dir."
        raise FileNotFoundError(f"Missing {path}. {tip}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"Input differs from the original JPEG at {path}")
    if photo_setting(path) != row["setting"]:
        raise ValueError(f"Unexpected GoPro setting for {path}")
    return path


def redetect(directory, *, fit_only=False):
    """Detect boards in the 46 selected originals or the entire 217-photo folder."""
    groups = {"fit": {}, "test": {}}
    misses = []
    for row in read_manifest():
        # The 171 other views must never enter the camera calibration.
        if fit_only and row["split"] != "fit":
            continue
        path = verify_photo(directory, row)
        points = detect(read_image(path))
        if points is None:
            misses.append(path.name)
        else:
            groups[row["split"]][path.name] = points
    print(f"Boards not found in {len(misses)} photos", ", ".join(misses))
    return groups["fit"], groups["test"]


def observations(source_dir=None, *, cached=False):
    """Choose which detections to recompute. Always fit the camera from scratch."""
    if source_dir is not None:
        if cached:
            raise ValueError("Choose either a full detection run or cached points")
        return redetect(source_dir)
    fit, tests = load_points()
    if cached:
        # The quick run still uses photo 144 to demonstrate undistortion.
        verify_photo(DATA / "GoPro", next(r for r in read_manifest() if r["file"] == SAMPLE))
    else:
        fit, _ = redetect(DATA / "GoPro", fit_only=True)
    return fit, tests


@dataclass
class Fit:
    rms: float
    K: np.ndarray
    dist: np.ndarray
    errors: dict[str, float]


def fit_camera(views, flags=0, size=SIZE, pattern=PATTERN, square=1.0):
    """Fit one camera and one pose per board. Keys preserve the image identities."""
    xyz = board_points(pattern, square)
    if len(views) < 3:
        raise ValueError("Use at least three distinct, tilted board views")
    points = [np.ascontiguousarray(p, dtype=np.float32).reshape(-1, 1, 2)
              for p in views.values()]
    if any(len(p) != len(xyz) or not np.isfinite(p).all() for p in points):
        raise ValueError("Every view needs one finite point per inner corner")
    rms, K, dist, _, _, _, _, per_view = cv.calibrateCameraExtended(
        [xyz] * len(points), points, size, None, None, flags=flags
    )
    errors = dict(zip(views, map(float, per_view.ravel()), strict=True))
    # All views have 540 points here, so each contributes the same weight.
    np.testing.assert_allclose(np.sqrt(np.mean(per_view ** 2)), rms, rtol=1e-7)
    return Fit(float(rms), K, dist, errors)


def compare_models(views):
    """Keep the excluded image explicit. Do not drop the biggest error by default."""
    all_views = fit_camera(views)
    selected = {k: v for k, v in views.items() if k != OUTLIER}
    standard = fit_camera(selected)
    rational = fit_camera(selected, flags=cv.CALIB_RATIONAL_MODEL)
    return {"all_default": all_views, "kept_default": standard, "kept_rational": rational}


def perspective_rms(points):
    """Fit a separate planar mapping with no radial terms, using every board corner."""
    xy = board_points()[:, :2].astype(np.float64)
    observed = points.reshape(-1, 2).astype(np.float64)
    H, _ = cv.findHomography(xy, observed, method=0)
    if H is None:
        raise ValueError("Could not fit a homography")
    projected = cv.perspectiveTransform(xy.reshape(-1, 1, 2), H).reshape(-1, 2)
    return pixel_rms(projected - observed)


def pixel_rms(delta):
    return float(np.sqrt(np.mean(np.sum(delta.reshape(-1, 2) ** 2, axis=1))))


def pose_errors(model, points, pose_mask):
    """Estimate the board pose on selected corners. Return all residual vectors."""
    xyz = board_points().astype(np.float64)
    xy = points.reshape(-1, 2).astype(np.float64)
    ok, rvec, tvec = cv.solvePnP(
        xyz[pose_mask], xy[pose_mask], model.K, model.dist, flags=cv.SOLVEPNP_ITERATIVE
    )
    if not ok or np.any((xyz @ cv.Rodrigues(rvec)[0].T + tvec.ravel())[:, 2] <= 0):
        raise ValueError("Invalid target pose")
    predicted = cv.projectPoints(xyz, rvec, tvec, model.K, model.dist)[0].reshape(-1, 2)
    if not np.isfinite(predicted).all():
        raise ValueError("Nonfinite projection")
    return predicted - xy


def evaluate(models, tests, swap=False):
    """Use 270 alternating intersections for pose and the other 270 for scoring."""
    xy = board_points()[:, :2]
    pose = (xy[:, 0] + xy[:, 1]) % 2 == int(swap)
    rows = []
    for name, points in tests.items():
        row = {"file": name}
        for key, model in models.items():
            delta = pose_errors(model, points, pose)
            row[key] = pixel_rms(delta[~pose])
        rows.append(row)
    return rows


def save_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def undistort(image, model):
    """Correct one original at the source dimensions with the video crop choice."""
    new_K, _ = cv.getOptimalNewCameraMatrix(model.K, model.dist, SIZE, alpha=0)
    return cv.undistort(image, model.K, model.dist, None, new_K)
