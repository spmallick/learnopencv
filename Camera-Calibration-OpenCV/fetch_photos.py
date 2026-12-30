"""Install the 46 original photos in a repository checkout. The release already has them."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent / "data"
RELEASE = (
    "https://github.com/spmallick/learnopencv/releases/download/"
    "camera-calibration-reprojection-error-2026.12.30/Camera-Calibration-OpenCV.zip"
)
PREFIX = "Camera-Calibration-OpenCV/data/GoPro/"


def expected_photos():
    # Treat the checked-in manifest as the source of truth for names and file contents.
    with (DATA / "manifest.csv").open(encoding="utf-8", newline="") as fp:
        photos = {r["file"]: r["sha256"] for r in csv.DictReader(fp) if r["split"] == "fit"}
    selected = (DATA / "image_list.txt").read_text(encoding="utf-8").splitlines()
    if len(photos) != 46 or list(photos) != selected:
        raise ValueError("The calibration photo list and manifest do not agree")
    return photos


def missing(directory, expected):
    """Never overwrite a different image in an existing checkout."""
    needed = {}
    for name, digest in expected.items():
        path = directory / name
        if not path.exists():
            needed[name] = digest
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Move the existing file aside before trying again: {path}")
    return needed


def install(archive, directory, needed):
    # Read only known member names. No archive path is used as a destination.
    with ZipFile(archive) as bundle, tempfile.TemporaryDirectory(dir=directory) as tmp:
        for name, digest in needed.items():
            member = bundle.getinfo(PREFIX + name)
            if member.file_size > 16 * 1024 * 1024:
                raise ValueError(f"Unexpected image size for {name}")
            photo = bundle.read(member)
            if hashlib.sha256(photo).hexdigest() != digest:
                raise ValueError(f"Unexpected image contents for {name}")
            (Path(tmp) / name).write_bytes(photo)
        # Validate the whole set before adding anything to the user's photo folder.
        for name in needed:
            with (directory / name).open("xb") as output:
                output.write((Path(tmp) / name).read_bytes())


def fetch(archive=None, directory=DATA / "GoPro"):
    expected = expected_photos()
    needed = missing(directory, expected)
    if needed:
        directory.mkdir(parents=True, exist_ok=True)
        if archive is None:
            print("Downloading the LearnOpenCV release (about 307 MB)...", flush=True)
            with tempfile.TemporaryFile() as buffer:
                with urlopen(RELEASE, timeout=90) as response:
                    shutil.copyfileobj(response, buffer, length=1024 * 1024)
                buffer.seek(0)
                install(buffer, directory, needed)
        else:
            install(archive, directory, needed)
    if missing(directory, expected):
        raise IOError("Incomplete photo set")
    print(f"Verified all {len(expected)} originals in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an existing release ZIP without downloading")
    fetch(parser.parse_args().archive)
