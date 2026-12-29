"""Cache the official MediaPipe model files and verify their published bytes."""

import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import cv2
import mediapipe as mp


_MODELS = {
    "face_landmarker.task": (
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
}


@lru_cache(maxsize=None)
def model_bytes(name):
    """Return verified bytes, downloading the pinned model on first use."""
    source, expected = _MODELS[name]
    directory = Path(os.getenv("MEDIAPIPE_MODEL_DIR") or Path.home() / ".cache" / "learnopencv" / "mediapipe")
    path = directory / name
    if path.is_file():
        data = path.read_bytes()
    else:
        url = "https://storage.googleapis.com/mediapipe-models/" + source
        with urlopen(url, timeout=60) as response:
            data = response.read(20_000_000)

    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected model checksum for {name}. Check {path} before retrying.")

    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        # Parallel app sessions should never see partially written models.
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
            out.write(data)
        try:
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)
    return data


@lru_cache(maxsize=1)
def face_landmarker():
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes("face_landmarker.task")),
        num_faces=1,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def detect_faces(bgr):
    """Return normalized landmark lists for the faces in one OpenCV frame."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return face_landmarker().detect(image).face_landmarks
