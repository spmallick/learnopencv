"""Download only the inspected FP32 Large export, outside the source folder."""

import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request


# Both the immutable revision and payload hash identify the accepted source.
MODEL_REPOSITORY = "Petrouil/DepthPro2-L-ONNX"
MODEL_REVISION = "70d3a3b9ca5c2821176cfed585451776455dfb68"
MODEL_SHA256 = "6bf9ee4905a5df54d1391c09d93335b7d79e15732f73b9d36d368d5f2a101e0f"
MODEL_URL = f"https://huggingface.co/{MODEL_REPOSITORY}/resolve/{MODEL_REVISION}/onnx/model.onnx"
MODEL_FILENAME = "depthpro2-l-dynamic.onnx"


def cache_directory() -> Path:
    """Allow a separate cache without adding model weights to the project."""
    override = os.environ.get("DEPTH_REFOCUS_CACHE")
    return (Path(override).expanduser().resolve() if override else
            Path.home() / ".cache" / "opencv-depth-refocus")


def sha256_file(path: Path) -> str:
    """Hash in chunks instead of allocating another model-sized buffer."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model() -> Path:
    """Return verified cached bytes or atomically install a verified download."""
    destination = cache_directory() / "models" / MODEL_FILENAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha256_file(destination) == MODEL_SHA256:
        return destination
    # A partial or unverified download must never become the final cache file.
    descriptor, name = tempfile.mkstemp(prefix="depthpro2-", suffix=".part", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        print("Downloading Depth Pro 2 Large ONNX (1339 MB)...", flush=True)
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response, temporary.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
        if sha256_file(temporary) != MODEL_SHA256:
            raise RuntimeError("The downloaded model failed its SHA-256 check; please retry.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
