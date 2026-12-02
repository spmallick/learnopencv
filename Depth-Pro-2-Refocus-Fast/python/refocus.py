"""Continuous Gaussian refocusing, with depth edges and near-over-far coverage.

This single renderer is the original app's successful fast preview. It preserves
focused source pixels and estimates the hidden background at object boundaries.
That estimate is useful for a demo; a single photograph cannot reveal occluded
colors or restore detail that was already out of focus in the source.
"""

import math
from numbers import Integral, Real

import cv2 as cv
import numpy as np

# Blur radiance, rather than encoded sRGB, to avoid dark mixed-color edges.
_ENCODED = np.arange(256, dtype=np.float32) / 255.0
_TO_LINEAR = np.where(_ENCODED <= 0.04045, _ENCODED / 12.92,
                      ((_ENCODED + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _number(value, name):
    """Reject nonnumeric controls before passing them into OpenCV arithmetic."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _encode(linear):
    """Return BGR bytes; explicit half-up rounding agrees with the C++ version."""
    linear = np.clip(linear, 0, 1)
    encoded = np.where(linear <= 0.0031308, linear * 12.92,
                       1.055 * linear ** (1.0 / 2.4) - 0.055)
    return np.floor(encoded * 255 + 0.5).astype(np.uint8)


def fit_preview(image, depth, max_width=960, max_height=620):
    """Fit the viewer without upscaling; resize reciprocal depth to keep infinity."""
    height, width = image.shape[:2]
    scale = min(1.0, max_width / width, max_height / height)
    size = (max(1, math.floor(width * scale + 0.5)), max(1, math.floor(height * scale + 0.5)))
    preview = cv.resize(image, size, interpolation=cv.INTER_AREA)
    inverse = np.zeros(depth.shape, np.float32)
    np.divide(1.0, depth, out=inverse, where=np.isfinite(depth))
    inverse = cv.resize(inverse, size, interpolation=cv.INTER_LINEAR)
    resized_depth = np.full(inverse.shape, np.inf, np.float32)
    np.divide(1.0, inverse, out=resized_depth, where=inverse > 0)
    return preview, resized_depth, size[0] / width


class Renderer:
    """Keep one image/depth pair and reuse geometry when the focus changes."""

    def __init__(self, image_bgr, depth, depth_range=None):
        image, depth = np.asarray(image_bgr), np.asarray(depth)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
            raise ValueError("image_bgr must be a nonempty uint8 BGR image")
        if depth.shape != image.shape[:2] or not (np.issubdtype(depth.dtype, np.integer)
                                                 or np.issubdtype(depth.dtype, np.floating)):
            raise ValueError("depth must be a numeric array matching the image")
        depth = depth.astype(np.float64)
        if np.any(np.isnan(depth)) or np.any(depth <= 0):
            raise ValueError("depth must contain positive distances or positive infinity")
        finite = np.isfinite(depth)
        if depth_range is None:
            near = float(np.min(depth[finite])) if np.any(finite) else 1.0
            far = float(np.max(depth))
        else:
            near, far = depth_range
            near = _number(near, "near depth")
            far = float(far)
            if near <= 0 or math.isnan(far) or far < near:
                raise ValueError("depth_range requires 0 < near <= far")
        self.image_bgr = np.array(image, copy=True, order="C")
        self.depth_range = (near, far)
        # Normalize inverse depth: 1 is nearest, 0 is farthest, including sky.
        inverse = np.zeros(depth.shape, np.float64)
        if far > near:
            inverse[finite] = near / depth[finite]
            inverse = np.clip((inverse - near / far) / (1 - near / far), 0, 1)
        self.inverse_depth = inverse.astype(np.float32)
        self._color = _TO_LINEAR[self.image_bgr]
        self._geometry = None  # Compute the reusable edge/background cache lazily.

    def _prepare(self):
        """Snap mixed edge depths to nearby surfaces and estimate hidden color."""
        if self._geometry is not None:
            return
        raw = self.inverse_depth
        color = self.image_bgr.astype(np.float32) / 255.0
        kernel = np.ones((5, 5), np.uint8)
        low, high = cv.erode(raw, kernel), cv.dilate(raw, kernel)
        yy, xx = np.nonzero(high - low > 0.08)
        geometry = raw.copy()
        if len(yy):
            values, weights = [], []
            height, width = raw.shape
            center = color[yy, xx]
            # A weighted median selects a real surface instead of averaging
            # foreground and background into a false intermediate depth.
            for dy in range(-3, 4):
                sy = np.clip(yy + dy, 0, height - 1)
                for dx in range(-3, 4):
                    sx = np.clip(xx + dx, 0, width - 1)
                    difference = np.sum((color[sy, sx] - center) ** 2, axis=1)
                    weights.append(np.exp(-difference / (2 * 0.08 ** 2)
                                          - (dx * dx + dy * dy) / 8.0))
                    values.append(raw[sy, sx])
            values, weights = np.asarray(values), np.asarray(weights)
            order = np.argsort(values, axis=0)
            ordered = np.take_along_axis(values, order, axis=0)
            cumulative = np.cumsum(np.take_along_axis(weights, order, axis=0), axis=0)
            median = np.argmax(cumulative >= cumulative[-1] * 0.5, axis=0)
            geometry[yy, xx] = ordered[median, np.arange(len(yy))]
        self._geometry = geometry
        self._background = self._color.copy()
        self._background_depth = geometry.copy()
        low, high = cv.erode(geometry, kernel), cv.dilate(geometry, kernel)
        # Relative jumps reject small relief within one object, such as fingers.
        boundary = high - low > np.maximum(0.04, 0.4 * high)
        seeds = boundary & (geometry <= low + 0.015)
        if not np.any(seeds):
            return
        far_distance, labels = cv.distanceTransformWithLabels(
            (~seeds).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_5, labelType=cv.DIST_LABEL_PIXEL)
        seed_color = np.zeros((int(labels.max()) + 1, 3), np.float32)
        seed_depth = np.zeros(int(labels.max()) + 1, np.float32)
        seed_color[labels[seeds]], seed_depth[labels[seeds]] = self._color[seeds], geometry[seeds]
        behind = seed_depth[labels]
        hidden = geometry > behind + 0.015
        self._background[hidden] = seed_color[labels[hidden]]
        self._background_depth[hidden] = behind[hidden]
        # Conservative local matting assigns mixed silhouette pixels to the
        # nearby foreground, while keeping their original source radiance.
        near_seeds = boundary & (geometry >= high - 0.015)
        near_distance, near_labels = cv.distanceTransformWithLabels(
            (~near_seeds).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_5, labelType=cv.DIST_LABEL_PIXEL)
        near_color = np.zeros((int(near_labels.max()) + 1, 3), np.float32)
        near_depth = np.zeros(int(near_labels.max()) + 1, np.float32)
        near_color[near_labels[near_seeds]] = self._color[near_seeds]
        near_depth[near_labels[near_seeds]] = geometry[near_seeds]
        candidate = ((far_distance <= 4) & (near_distance <= 4)
                     & (near_depth[near_labels] - behind > 0.08))
        cy, cx = np.nonzero(candidate)
        foreground, background = near_color[near_labels[cy, cx]], seed_color[labels[cy, cx]]
        observed = self._color[cy, cx]
        contrast = foreground - background
        norm = np.sum(contrast ** 2, axis=1)
        alpha = np.clip(np.sum((observed - background) * contrast, axis=1)
                        / np.maximum(norm, 1e-8), 0, 1)
        residual = np.sum((observed - (background + alpha[:, None] * contrast)) ** 2, axis=1)
        usable = (norm > 0.0025) & (residual < 0.005) & (alpha > 0.02) & (alpha < 0.98)
        cy, cx = cy[usable], cx[usable]
        geometry[cy, cx] = near_depth[near_labels[cy, cx]]
        self._background[cy, cx] = background[usable]
        self._background_depth[cy, cx] = behind[cy, cx]
        # Diffuse only estimated hidden pixels, avoiding nearest-seed seams.
        sigma = max(1.0, 0.01 * min(raw.shape))
        softened = cv.GaussianBlur(self._background, (0, 0), sigma)
        softened_depth = cv.GaussianBlur(self._background_depth, (0, 0), sigma)
        self._background[hidden] = softened[hidden]
        self._background_depth[hidden] = softened_depth[hidden]

    @staticmethod
    def _gaussian(field, sigma):
        """Reduce only very broad premultiplied fields, never the sharp photo."""
        if sigma <= 0.03:
            return field.copy()
        height, width = field.shape[:2]
        scale = 1
        while sigma / scale > 32 and min(height, width) // (scale * 2) >= 4:
            scale *= 2
        if scale == 1:
            return cv.GaussianBlur(field, (0, 0), sigma, borderType=cv.BORDER_REPLICATE)
        small = cv.resize(field, (max(1, width // scale), max(1, height // scale)), interpolation=cv.INTER_AREA)
        small = cv.GaussianBlur(small, (0, 0), sigma / scale, borderType=cv.BORDER_REPLICATE)
        return cv.resize(small, (width, height), interpolation=cv.INTER_LINEAR)

    def _scatter(self, alpha, sigma):
        """Interpolate neighboring blur radii continuously for each source pixel."""
        maximum = float(np.max(sigma))
        if maximum < 0.01:
            return self._color * alpha[..., None], alpha.copy()
        radii = (np.linspace(0, np.sqrt(maximum), 20, dtype=np.float32) ** 2 if maximum <= 64
                 else np.r_[np.float32(0), np.geomspace(0.25, maximum, 19).astype(np.float32)])
        lower = np.clip(np.searchsorted(radii, sigma, side="right") - 1, 0, len(radii) - 2)
        mix = np.clip((sigma - radii[lower]) / np.maximum(radii[lower + 1] - radii[lower], 1e-7), 0, 1)
        accumulated = np.zeros((*alpha.shape, 4), np.float32)
        for index, radius in enumerate(radii):
            weight = (np.where(lower == index, 1 - mix, 0)
                      + np.where(lower + 1 == index, mix, 0)) * alpha
            if np.any(weight > 1e-8):
                field = np.dstack((self._color * weight[..., None], weight))
                accumulated += self._gaussian(field, float(radius))
        return accumulated[..., :3], accumulated[..., 3]

    def render(self, focus, strength=7, focus_width=0.015):
        """Blur in image pixels, with the selected inverse-depth interval sharp."""
        focus, strength, focus_width = (_number(focus, "focus"), _number(strength, "strength"),
                                        _number(focus_width, "focus_width"))
        if not 0 <= focus <= 1 or not 0 <= strength <= 8192 or not 0 <= focus_width <= 1:
            raise ValueError("Require focus in [0,1], strength in [0,8192], focus_width in [0,1]")
        if strength == 0 or focus_width == 1:
            return self.image_bgr.copy()
        self._prepare()
        q = self._geometry
        sigma = strength * np.maximum(np.abs(q - focus) - focus_width, 0) / (1 - focus_width)
        if float(np.max(sigma)) < 0.01:
            return self.image_bgr.copy()
        far, near = (q < focus - focus_width).astype(np.float32), (q > focus + focus_width).astype(np.float32)
        sharp = 1 - far - near
        far_color, far_coverage = self._scatter(far, sigma)
        far_color /= np.maximum(far_coverage[..., None], 1e-6)
        background_sigma = strength * np.maximum(np.abs(self._background_depth - focus) - focus_width, 0) / (1 - focus_width)
        background = self._gaussian(self._background, float(np.max(background_sigma)))
        far_alpha = np.clip(far_coverage, 0, 1)
        far_alpha[far > 0.99] = 1  # A visible far surface must remain opaque.
        far_image = far_color * far_alpha[..., None] + background * (1 - far_alpha[..., None])
        result = self._color * sharp[..., None] + far_image * (1 - sharp[..., None])
        near_color, near_coverage = self._scatter(near, sigma)
        near_color /= np.maximum(near_coverage[..., None], 1e-6)
        near_alpha = np.clip(near_coverage, 0, 1)
        result = result * (1 - near_alpha[..., None]) + near_color * near_alpha[..., None]
        return _encode(result)

    def sample_focus(self, x, y):
        """Median of nearby matching depths avoids crossing a clicked silhouette."""
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) for v in (x, y)):
            raise ValueError("Focus coordinates must be integer pixels")
        if not 0 <= x < self.image_bgr.shape[1] or not 0 <= y < self.image_bgr.shape[0]:
            raise ValueError("Focus coordinates are outside the image")
        value = float(self.inverse_depth[y, x])
        patch = self.inverse_depth[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        return float(np.median(patch[np.abs(patch - value) <= 0.01]))

    def depth_preview(self):
        """Visualize the raw estimate, keeping render-only edge refinement separate."""
        gray = np.floor(self.inverse_depth * 255 + 0.5).astype(np.uint8)
        return cv.applyColorMap(gray, cv.COLORMAP_TURBO)
