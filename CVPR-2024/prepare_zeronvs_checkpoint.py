"""Extract inference tensors from the original ZeroNVS research checkpoint."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch


SHA256 = "1ba72319293a78508c99c177566033ebabc2b93cb7d07f0b7b3e6866c726cc38"
CALLBACK = "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint"


class CallbackKey:
    """An inert placeholder for a legacy callback used as a dictionary key."""


def extract(source, output):
    if output.exists():
        raise FileExistsError(output)
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected the official ZeroNVS checkpoint. Check the download.")

    # The legacy checkpoint includes callback keys and NumPy scalars from training.
    # No Lightning callback needs to be instantiated or restored for inference.
    allowed = [
        (CallbackKey, CALLBACK),
        np.core.multiarray.scalar,
        np.dtype,
        type(np.dtype("float64")),
        type(np.dtype("float32")),
        type(np.dtype("int64")),
    ]
    with torch.serialization.safe_globals(allowed):
        data = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    state = data["state_dict"]
    if not state or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError("Expected a tensor state dictionary")
    with output.open("xb") as stream:
        torch.save({"state_dict": dict(state)}, stream)
    saved = torch.load(output, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    if saved.keys() != state.keys() or any(not torch.equal(v, saved[k]) for k, v in state.items()):
        raise ValueError("Tensor verification failed")
    print(f"Verified {len(state)} tensors in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.source, args.output)
