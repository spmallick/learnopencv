"""Inspect the opacity of a saved Nano Banana 3 portrait at the returned resolution."""

import numpy as np

# Rectangle in the returned 920 x 1088 PNG. Right and bottom bounds are exclusive.
HAIR_BOX = (0, 585, 300, 785)
BACKGROUND_BGR = (68, 33, 28)


def composite(bgra, background=BACKGROUND_BGR, threshold=None):
    """Blend straight-alpha BGRA onto a BGR color, optionally binarizing alpha first."""
    if bgra.ndim != 3 or bgra.shape[2] != 4 or bgra.dtype != np.uint8:
        raise ValueError("Pass an 8-bit BGRA cutout with an alpha channel.")
    # Keep a singleton channel so a single opacity applies to all three color channels.
    a = bgra[:, :, 3:4].astype(np.uint16)
    if threshold is not None:
        if not 1 <= threshold <= 255:
            raise ValueError("Choose a threshold from 1 to 255.")
        a = (a >= threshold).astype(np.uint16) * 255
    # Round to the nearest 8-bit value. The weights sum to 255, so uint16 is sufficient.
    fg = bgra[:, :, :3].astype(np.uint16)
    bg = np.asarray(background, dtype=np.uint16)
    return ((fg * a + bg * (255 - a) + 127) // 255).astype(np.uint8)


def hair_measurements(bgra):
    """Count intermediate values in one explicitly selected crop, without interpolation."""
    x0, y0, x1, y1 = HAIR_BOX
    alpha = bgra[y0:y1, x0:x1, 3]
    if alpha.shape != (y1 - y0, x1 - x0):
        raise ValueError("Use the original portrait cutout for this fixed crop.")
    return dict(
        xyxy=list(HAIR_BOX),
        pixels=alpha.size,
        transparent=int((alpha == 0).sum()),
        partially_opaque=int(((alpha > 0) & (alpha < 255)).sum()),
        opaque=int((alpha == 255).sum()),
        kept_at_threshold={str(t): int((alpha >= t).sum()) for t in (64, 128, 192)},
    )
