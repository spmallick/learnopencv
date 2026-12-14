"""Decode Nano Banana 3 mask images. Keep class IDs separate from instance IDs."""

from pathlib import Path
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = json.loads((ROOT / "prompts.json").read_text(encoding="utf-8"))


def read_image(path):
    """Preserve the alpha channel and reject absent, damaged or 16-bit inputs."""
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if data is None or data.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit image at {path}")
    return data


def save(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def rgb_map(image):
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4 and np.any(image[:, :, 3] < 255):
        raise ValueError("For a transparent cutout, select the alpha task.")
    return cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)


def nearest_labels(rgb, colors):
    """Index 0 is background. Also return the distance to the chosen RGB color."""
    if len(colors) > 254 or not colors:
        raise ValueError("Supply 1 to 254 foreground colors.")
    palette = [[0, 0, 0], *colors]
    if len(set(map(tuple, palette))) != len(palette):
        raise ValueError("Every color must be unique. Black is reserved.")
    labels = np.zeros(rgb.shape[:2], np.uint8)
    best = np.full(labels.shape, np.inf, np.float32)
    # Cast before subtracting. Unsigned 8-bit subtraction would wrap around.
    pixels = rgb.astype(np.float32)
    for i, color in enumerate(palette):
        delta = pixels - np.asarray(color, dtype=np.float32)
        distance = np.sum(delta * delta, axis=2)
        better = distance < best
        labels[better] = i
        best[better] = distance[better]
    return labels, np.sqrt(best)


def suggest_colors(rgb, minimum=0.0008, separation=48):
    """Propose a palette for a modest number of bright, flat, unknown colors.

    Quantize only for discovery. Use medians of the original pixels as prototypes.
    Tiny regions, repeated colors and JPEG fringes all need visual inspection.
    """
    small = rgb[::2, ::2].reshape(-1, 3)
    r, g, b = (small.astype(np.int32) // 16).T
    bins = r * 256 + g * 16 + b
    counts = np.bincount(bins, minlength=4096)
    found = [np.zeros(3)]
    for k in np.argsort(-counts, kind="stable"):
        if counts[k] < max(4, len(small) * minimum):
            break
        center = np.median(small[bins == k], axis=0)
        if min(np.linalg.norm(center - c) for c in found) >= separation:
            found.append(center)
    if len(found) == 1:
        raise ValueError("No dominant foreground colors. Review the original map.")
    return [c.astype(int).tolist() for c in found[1:]]


def decode(data, spec, threshold=128, colors=None):
    """Decode on the returned grid before any resizing. Report suspect pixels."""
    if not 1 <= threshold <= 255:
        raise ValueError("threshold must be in [1, 255]")
    mode = spec["mode"]
    if mode == "alpha":
        if data.ndim != 3 or data.shape[2] != 4:
            raise ValueError("This task requires an RGBA cutout.")
        plane = data[:, :, 3]
    elif mode in {"binary", "object"}:
        plane = cv2.cvtColor(rgb_map(data), cv2.COLOR_RGB2GRAY)
    elif mode in {"semantic", "guided", "instances"}:
        rgb = rgb_map(data)
        palette = colors or spec.get("palette") or suggest_colors(rgb, **spec.get("discovery", {}))
        ids, distance = nearest_labels(rgb, palette)
        # A diagnostic only. RGB distance is not a probability of correctness.
        return ids, palette, distance > 60
    else:
        raise ValueError(f"Unrecognized task mode {mode}")
    return (plane >= threshold).astype(np.uint8), [[255, 255, 255]], (plane > 32) & (plane < 223)


def align(labels, shape):
    """Place discrete IDs on the source grid. A shape match cannot prove alignment."""
    h, w = shape[:2]
    if abs((labels.shape[1] / labels.shape[0]) / (w / h) - 1) > 0.02:
        raise ValueError("Aspect ratio changed by more than 2%. Check for padding or cropping.")
    return cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)


def overlay(bgr, labels, palette, opacity=0.58):
    """Apply the label colors to the original pixels for a registration check."""
    colors = np.array([[0, 0, 0], *palette], np.uint8)[:, ::-1]
    colorized = colors[labels]
    result = cv2.addWeighted(bgr, 1 - opacity, colorized, opacity, 0)
    result[labels == 0] = bgr[labels == 0]
    return result


def external_fill(mask):
    """Deliberately lossy demonstration. Never use this as a hole-preserving export."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 1, cv2.FILLED)
    return filled


def difference(reference, candidate):
    a, b = reference.astype(bool), candidate.astype(bool)
    if a.shape != b.shape:
        raise ValueError("Masks must be on the same grid.")
    union = (a | b).sum()
    return dict(
        before=int(a.sum()),
        after=int(b.sum()),
        added=int((b & ~a).sum()),
        lost=int((a & ~b).sum()),
        iou=float((a & b).sum() / union) if union else None,
    )
