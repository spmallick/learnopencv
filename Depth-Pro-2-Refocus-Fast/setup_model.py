"""Prepare the shared, pinned Large ONNX model once for both demo languages.

The bundled model_setup package downloads and prepares the inspected export.
No sibling project or learned weights are included in this project.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

import cv2 as cv

from model_setup.download import ensure_model, sha256_file
from model_setup.prepare_model import prepare_for_opencv


PROJECT = Path(__file__).resolve().parent
PREPARED_SHA256 = "8a3adef7b12102b26adb1abc438af09d1a5b462060c64a052dbd3ae0a9062389"


def write_manifest(model: Path, manifest: Path) -> None:
    """Replace the manifest only after a complete new YAML has been serialized."""
    # OpenCV FileStorage makes the same manifest readable from Python and C++.
    manifest.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".model-", suffix=".yml", dir=manifest.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        storage = cv.FileStorage(str(temporary), cv.FILE_STORAGE_WRITE)
        try:
            if not storage.isOpened():
                raise OSError(f"Cannot write model manifest in {manifest.parent}")
            storage.write("model", str(model))
            storage.write("input_width", 960)
            storage.write("input_height", 640)
            storage.write("sha256", PREPARED_SHA256)
        finally:
            storage.release()
        # A failed write or release leaves the previous working manifest intact.
        os.replace(temporary, manifest)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    # This helper deliberately supports one tested model and input size.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-model", type=Path,
                        help="Use an already prepared, checksummed Large 960x640 graph.")
    args = parser.parse_args()
    # An explicit path avoids downloading when this graph is already available.
    model = (args.prepared_model.expanduser().resolve() if args.prepared_model else
             prepare_for_opencv(ensure_model(), input_size=(960, 640)))
    if not model.is_file() or sha256_file(model) != PREPARED_SHA256:
        parser.error("Expected the prepared FP32 Large 960x640 graph; SHA-256 differs.")
    manifest = PROJECT / "models" / "model.yml"
    write_manifest(model, manifest)
    print(f"Prepared Depth Pro 2 Large: {model}")
    print(f"Shared model manifest: {manifest}")


if __name__ == "__main__":
    main()
