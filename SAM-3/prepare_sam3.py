"""Prepare the local Meta SAM 3.1 checkout for this example's CUDA environment."""

from hashlib import sha256
from pathlib import Path
import re
import subprocess


_REVISION = "660a5e9e1b8b4c02c0ad97229b88a09a6e4ff5b7"
# Verify both the upstream file and the result of each edit. A second run
# accepts an already prepared file but never overwrites a user's other edits.
_DIGESTS = {
    "pyproject.toml": (
        "255f5d8d1db011459878e3de296a6afc84e03a8dda2bfa756a4de304aaff6366",
        "8eb14aa5862dcb69ec59e33c9bd5ef8da83e1833d95313559ac7e88362145a86",
    ),
    "sam3/model_builder.py": (
        "d71d6d3e485ec3eae48bbc2ba676f401b5853d65c4195a91d077b04da38121c2",
        "ee772408c347cd3418402196035a3157682553f782ee01843e57328fbbeafd48",
    ),
    "sam3/model/decoder.py": (
        "3a2bfb30f0f4b5405a0c9a27dc21aed71aa6691032a56fa8d96b3f9af3a15b96",
        "4af057433a77782d00e152247fd6f06ccd474a7f534d16e5634da8c73dc4f906",
    ),
}


def _adapt(name: str, text: str) -> str:
    if name == "pyproject.toml":
        # This wheel provides the same decord import on Linux x86-64.
        return text.replace('"decord"', '"eva-decord==0.6.1"')
    if name == "sam3/model_builder.py":
        # The three builders read the same bundled vocabulary. Setuptools
        # no longer ships pkg_resources. Use the standard library instead.
        text = text.replace("import pkg_resources", "from importlib.resources import files")
        return re.sub(
            r'pkg_resources\.resource_filename\(\s*"sam3",\s*"assets/([^"]+)"\s*\)',
            r'str(files("sam3") / "assets" / "\1")',
            text,
        )
    if name == "sam3/model/decoder.py":
        # Let PyTorch fall back to its math kernel when Flash Attention
        # cannot run on the selected GPU. Leave the optional FA3 path alone.
        return text.replace(
            "with sdpa_kernel(SDPBackend.FLASH_ATTENTION):",
            "# Prefer Flash Attention. Older GPUs also need the math implementation.\n"
            "        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):",
        )
    raise ValueError(f"Unknown SAM file: {name}")


def prepare(source: Path) -> None:
    if not (source / ".git").is_dir() or source.is_symlink():
        raise RuntimeError("Clone the pinned Meta repository into vendor/sam3 first.")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    ).strip()
    if revision != _REVISION:
        raise RuntimeError(f"Expected Meta SAM revision {_REVISION}, found {revision}")

    changes = {}
    for name, (original, prepared) in _DIGESTS.items():
        path = source / name
        if path.resolve() != source.resolve() / name:
            raise RuntimeError(f"Unexpected link in {name}")
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        if digest == prepared:
            continue
        if digest != original:
            raise RuntimeError(f"Unexpected contents in {name}. Use a clean checkout.")
        updated = _adapt(name, data.decode("utf-8")).encode("utf-8")
        if sha256(updated).hexdigest() != prepared:
            raise RuntimeError(f"Unexpected result for {name}")
        changes[path] = updated

    # Check the complete set before changing any file in the editable install.
    for path, updated in changes.items():
        path.write_bytes(updated)
    print(f"SAM checkout ready. Updated {len(changes)} files.")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent / "vendor" / "sam3")
