"""Use the same palette discovery, distance metric and resize rule as Part 1."""

import cv2
import numpy as np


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


def align(labels, shape):
    """Place discrete IDs on the source grid. A shape match cannot prove alignment."""
    h, w = shape[:2]
    if abs((labels.shape[1] / labels.shape[0]) / (w / h) - 1) > 0.02:
        raise ValueError("Aspect ratio changed by more than 2%. Check for padding or cropping.")
    return cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
