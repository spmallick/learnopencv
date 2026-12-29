from functools import lru_cache

import cv2
import mediapipe as mp

from .mp_models import model_bytes


@lru_cache(maxsize=1)
def _detector():
    # Load the short-range model once instead of rebuilding it for every frame.
    base = mp.tasks.BaseOptions(model_asset_buffer=model_bytes("blaze_face_short_range.tflite"))
    options = mp.tasks.vision.FaceDetectorOptions(base_options=base, min_detection_confidence=0.5)
    return mp.tasks.vision.FaceDetector.create_from_options(options)


def face_detect(image):
    """Return the number of detected faces, or None if no face was detected."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = _detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return len(result.detections) or None
