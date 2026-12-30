"""Adapt two pinned upstream build files in the new ZeroNVS workspace."""
import argparse
import hashlib
import shutil
from importlib.metadata import distribution
from pathlib import Path


def prepare(workspace):
    # New setuptools releases no longer ship pkg_resources. Use the same
    # version parser directly from packaging in this checkout of tiny-cuda-nn.
    setup = workspace / "tiny-cuda-nn/bindings/torch/setup.py"
    source_bytes = setup.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != "aca2b001a8a38d6e9cb95d2916c139906732a88ecb3c89f3236a8e83c36bf117":
        raise ValueError("Unexpected tiny-cuda-nn setup file. Check the revision.")
    setup.write_bytes(source_bytes.replace(
        b"from pkg_resources import parse_version",
        b"from packaging.version import parse as parse_version",
    ))

    destination = workspace / "compat"
    package = distribution("nerfacc")
    if package.version != "0.5.3":
        raise ValueError("This workaround only applies to nerfacc 0.5.3")
    source = Path(package.locate_file("nerfacc"))
    header = Path("cuda/csrc/include/utils_math.cuh")
    data = (source / header).read_bytes()
    if hashlib.sha256(data).hexdigest() != "c13f0236e61acc7aa6af08df76cb11d16f17711cfd1f51a1e6cba8dc20bbafce":
        raise ValueError("Unexpected nerfacc source. Check the wheel before proceeding.")

    # C++20 already provides std::lerp for scalars. Keep the CUDA vector overloads.
    scalar = b"float lerp(float a, float b, float t)"
    patched = data.replace(scalar, b"float nerfacc_lerp(float a, float b, float t)")
    if patched == data:
        raise ValueError("Scalar function not found")
    target = destination / "nerfacc"
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    (target / header).write_bytes(patched)
    print(f"Created a local copy in {target} without changing the installed package.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination)
