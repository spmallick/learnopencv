"""Cache the official MediaPipe model files and verify their published bytes."""

import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen


_MODELS = {
    "hand_landmarker.task": (
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
    "blaze_face_short_range.tflite": (
        "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
    ),
    "selfie_segmenter_landscape.tflite": (
        "image_segmenter/selfie_segmenter_landscape/float16/1/selfie_segmenter_landscape.tflite",
        "490e9ea734313e0de10fa0cd9e3c6133e36ea4db2b7a49bde9ef019f72796b8e",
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
