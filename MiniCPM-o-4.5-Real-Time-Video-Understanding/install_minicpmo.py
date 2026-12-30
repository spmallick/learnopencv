"""Build the MiniCPM-o 4.5 helper with the media stack used by this notebook.

Run in a fresh Python 3.12 environment after installing the CUDA and audio
wheels. The upstream 1.0.6 release includes the correct Token2wav code for
this model but pins Pillow 10.4.0, MoviePy 2.1.2 and librosa 0.9.0.
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen


# The exact source distribution from https://pypi.org/project/minicpmo-utils/1.0.6/
SOURCE = (
    "https://files.pythonhosted.org/packages/30/51/"
    "45c5a9a6e1aa67748bd87392dce7335eb48de048e10530cd94ea3761f680/"
    "minicpmo_utils-1.0.6.tar.gz"
)
VERSION = "1.0.6+learnopencv.2"
DIGEST = "3b35de45a46db449079d96fc96723df4151ab8db319888016edfd9475f9406c3"


def prepare_helper(archive, directory):
    """Verify the source before unpacking and change only this temporary copy."""
    if sha256(archive).hexdigest() != DIGEST:
        raise ValueError("Unexpected minicpmo-utils source digest. Installation stopped.")
    with tarfile.open(fileobj=BytesIO(archive), mode="r:gz") as package:
        package.extractall(directory, filter="data")

    source = directory / "minicpmo_utils-1.0.6"
    metadata = source / "pyproject.toml"
    project = metadata.read_text(encoding="utf-8")
    # Give the local build its own version. Keep the wheel metadata consistent
    # with the dependencies pip will actually install in this environment.
    changes = {
        "transformers>=4.51.0,<4.53.0": "transformers==5.27.1",
        'version = "1.0.6"': f'version = "{VERSION}"',
        "pillow==10.4.0": "pillow==13.0.0",
        "librosa==0.9.0": "librosa==0.11.0",
        "decord==0.6.0;": "eva-decord==0.6.1;",
        '  "moviepy==2.1.2",': '  "resampy==0.4.3",',
    }
    for old, new in changes.items():
        if project.count(old) != 1:
            raise ValueError(f"Unexpected helper metadata for {old}")
        project = project.replace(old, new)
    metadata.write_text(project, encoding="utf-8")

    # The notebook already selects FFmpeg for video audio. Use the same path
    # if librosa cannot read a video directly, instead of importing MoviePy.
    helpers = source / "src" / "minicpmo" / "utils.py"
    code = helpers.read_text(encoding="utf-8")
    start = code.index("                try:\n                    from moviepy import")
    end = code.index("\n    else:\n        with warnings.catch_warnings()", start)
    code = code[:start] + '''                streams = subprocess.check_output([
                    "ffprobe", "-v", "error", "-select_streams", "a",
                    "-show_entries", "stream=index", "-of", "csv=p=0", video_path,
                ])
                if not streams.strip():
                    return None
                return get_audio_segments(
                    timestamps, duration, video_path, sr=sr,
                    adjust_length=adjust_length, use_ffmpeg=True,
                )''' + code[end:]
    # Preserve the original resampler when an input is not already 16 kHz.
    code = code.replace("sr=sr, mono=True)", 'sr=sr, mono=True, res_type="kaiser_best")')
    helpers.write_text(code, encoding="utf-8")
    return source


def main():
    requirements = Path(__file__).with_name("requirements.txt")
    with urlopen(SOURCE, timeout=60) as response:
        archive = response.read(1024 * 1024)
    with TemporaryDirectory() as workspace:
        source = prepare_helper(archive, Path(workspace))
        # Build first, then let pip resolve and check the full dependency set.
        # A wheel avoids leaving a reference to a deleted source tree in pip freeze.
        pip = [sys.executable, "-m", "pip"]
        subprocess.run(
            [*pip, "wheel", "--no-deps", "--wheel-dir", workspace, str(source)],
            check=True,
        )
        subprocess.run(
            [*pip, "install", "--find-links", workspace, "-r", str(requirements),
             f"minicpmo-utils[all]=={VERSION}"],
            check=True,
        )


if __name__ == "__main__":
    main()
