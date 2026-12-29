from functools import lru_cache

import cv2
import mediapipe as mp
import numpy as np

from .mp_models import model_bytes


@lru_cache(maxsize=1)
def _segmenter():
    base = mp.tasks.BaseOptions(model_asset_buffer=model_bytes("selfie_segmenter_landscape.tflite"))
    options = mp.tasks.vision.ImageSegmenterOptions(
        base_options=base, output_confidence_masks=True, output_category_mask=False
    )
    return mp.tasks.vision.ImageSegmenter.create_from_options(options)


def background_blur(image):
    """Keep foreground pixels sharp and blur the background of a BGR image."""
    mirrored = cv2.flip(image, 1)
    rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
    result = _segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    # The landscape selfie model returns one foreground probability per pixel.
    confidence = result.confidence_masks[0].numpy_view().reshape(mirrored.shape[:2])
    guide = np.uint8(np.clip(confidence, 0, 1) * 255)
    blurred = cv2.ximgproc.jointBilateralFilter(guide, mirrored, 15, 5, 5)
    composite = np.where(confidence[:, :, None] > 0.1, mirrored, blurred)
    return cv2.flip(composite, 1)
