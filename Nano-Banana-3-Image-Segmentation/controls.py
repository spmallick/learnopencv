"""Exact visible and amodal references for an occluded annulus. No model involved."""

from pathlib import Path
import cv2
import numpy as np


def ring():
    # Pixel-center equations define the reference independently of either prompt.
    y, x = np.indices((768, 1152))
    radius_sq = (x - 576) ** 2 + (y - 384) ** 2
    whole = (radius_sq >= 152**2) & (radius_sq <= 298**2)
    cover = (x >= 491) & (x < 661) & (y >= 36) & (y < 732)
    canvas = np.full((768, 1152, 3), (241, 245, 248), np.uint8)
    canvas[whole] = (25, 117, 255)  # OpenCV uses BGR.
    canvas[cover] = (158, 74, 15)
    return canvas, whole & ~cover, whole


def counters():
    """A grid of thirty-six touching disks. The centers supply count probes."""
    y, x = np.indices((960, 960))
    board = np.full((960, 960, 3), (46, 35, 24), np.uint8)
    ids = np.zeros(board.shape[:2], np.uint8)
    centers = []
    for cy in range(110, 851, 148):
        for cx in range(110, 851, 148):
            centers.append((cx, cy))
            rad = ((x - cx) ** 2 + (y - cy) ** 2) / 74**2
            disk = rad < 1
            light = np.sqrt(1 - rad[disk])
            board[disk] = (0.59 + 0.41 * light[:, None]) * [24, 149, 255]
            ids[disk] = len(centers)
    return board, ids, centers


if __name__ == "__main__":
    for name, render in (("ring", ring), ("counters", counters)):
        path = Path(__file__).resolve().parent / "inputs" / (name + ".png")
        if not cv2.imwrite(str(path), render()[0]):
            raise OSError(path)
