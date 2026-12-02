"""Exercise both real CLIs, including native DNN, from an unrelated directory.

Inference is run once per language. Further clicks reuse the exported distance
map, so that differences in the renderer can be measured independently of DNN.
All outputs are written outside the source tree unless --output-dir is supplied.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2 as cv
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {"refocused.png", "depth.png", "depth.yml", "report.json"}


def read_depth(path):
    """Read the same lossless float matrix exchanged by the two applications."""
    storage = cv.FileStorage(str(path), cv.FILE_STORAGE_READ)
    try:
        value = storage.getNode("depth").mat()
    finally:
        storage.release()
    if value is None:
        raise AssertionError(f"No depth matrix in {path}")
    return value


def run_cli(command, image, destination, cwd, focus, *, model=None, depth=None, strength=28):
    """Run actual application behavior and check the promised output contract."""
    arguments = [*command, "--input", str(image), "--focus", *map(str, focus),
                 "--strength", str(strength), "--focus-width", "0.025", "--output-dir", str(destination),
                 "--no-display", "--validate"]
    arguments += ["--depth", str(depth)] if depth else ["--model", str(model)]
    result = subprocess.run(arguments, cwd=cwd, text=True, capture_output=True, timeout=600)
    if result.returncode or "VALIDATION PASSED" not in result.stdout.upper():
        raise AssertionError(f"CLI failed: {arguments}\n{result.stdout}\n{result.stderr}")
    files = {path.name for path in destination.iterdir() if path.is_file()}
    if files != EXPECTED:
        raise AssertionError(f"Wrong outputs in {destination}: {sorted(files)}")
    source = cv.imread(str(image))
    for name in ("refocused.png", "depth.png"):
        output = cv.imread(str(destination / name))
        if output is None or output.shape != source.shape:
            raise AssertionError(f"Wrong dimensions in {destination / name}")
    distances = read_depth(destination / "depth.yml")
    if distances.shape != source.shape[:2] or distances.dtype != np.float32:
        raise AssertionError("Depth must be source-sized float32")
    if np.any(np.isnan(distances)) or np.any(distances <= 0):
        raise AssertionError("Depth must be positive or positive infinity")
    report = json.loads((destination / "report.json").read_text())
    if Path(report["input"]).resolve() != image.resolve():
        raise AssertionError(f"Saved input path changed in {destination}")
    if not str(report["opencv"]).startswith("5."):
        raise AssertionError(f"Unexpected runtime: {report['opencv']}")
    if not np.isfinite(report["focus"]) or not 0 <= report["focus"] <= 1:
        raise AssertionError(f"Invalid focus in {destination}")
    if list(report["focus_point"]) != list(focus):
        raise AssertionError(f"Focus coordinates changed in {destination}")
    return report


def compare_images(first, second):
    """Allow rounding differences, while rejecting visible renderer divergence."""
    left, right = cv.imread(str(first)), cv.imread(str(second))
    difference = np.abs(left.astype(np.int16) - right.astype(np.int16))
    metrics = {"mean_absolute_error": float(difference.mean()),
               "p99_absolute_error": float(np.percentile(difference, 99)),
               "maximum_absolute_error": int(difference.max())}
    if metrics["mean_absolute_error"] > 0.25 or metrics["p99_absolute_error"] > 2:
        raise AssertionError(f"Image mismatch {first} / {second}: {metrics}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp", type=Path, required=True, help="Built depth_refocus_fast executable")
    parser.add_argument("--python", type=Path, default=Path(sys.executable), help="Python with OpenCV 5")
    parser.add_argument("--model", type=Path, default=ROOT / "models/model.yml")
    parser.add_argument("--input", type=Path, default=ROOT / "assets/lipstick.png")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve() if args.output_dir else Path(tempfile.mkdtemp(prefix="refocus-parity-"))
    output.mkdir(parents=True, exist_ok=True)
    image, model = args.input.resolve(), args.model.resolve()
    # Preserve a venv interpreter's symlink: resolving it would select base Python.
    commands = {"python": [str(args.python.absolute()), str(ROOT / "python/app.py")],
                "cpp": [str(args.cpp.resolve())]}
    # These source-image pixels select lipstick, face, and distant background.
    focus_points = {"lipstick": (370, 305), "face": (1025, 425), "background": (1450, 120)}
    summary = {"input": str(image), "model": str(model), "native": {}, "rendering": {}}
    with tempfile.TemporaryDirectory(prefix="refocus-unrelated-cwd-") as temporary:
        cwd = Path(temporary)
        for language, command in commands.items():
            destination = output / f"{language}-native"
            summary["native"][language] = run_cli(command, image, destination, cwd,
                                                    focus_points["lipstick"], model=model)
        # Both native engines must reproduce the same inverse-distance field.
        python_depth = read_depth(output / "python-native/depth.yml")
        cpp_depth = read_depth(output / "cpp-native/depth.yml")
        if not np.array_equal(np.isinf(python_depth), np.isinf(cpp_depth)):
            raise AssertionError("Native engines disagree on infinite depth")
        finite = np.isfinite(python_depth)
        relative = np.abs(python_depth[finite] - cpp_depth[finite]) / python_depth[finite]
        summary["native_depth"] = {"mean_relative_error": float(relative.mean()),
                                   "maximum_relative_error": float(relative.max())}
        if not np.allclose(python_depth, cpp_depth, rtol=2e-4, atol=2e-5):
            raise AssertionError(f"Native depth mismatch: {summary['native_depth']}")
        # Feed an identical exported depth to isolate floating-point rendering.
        common_depth = output / "python-native/depth.yml"
        for label, point in focus_points.items():
            reports = {}
            for language, command in commands.items():
                destination = output / f"{language}-{label}"
                reports[language] = run_cli(command, image, destination, cwd, point, depth=common_depth)
            if abs(reports["python"]["focus"] - reports["cpp"]["focus"]) > 1e-6:
                raise AssertionError(f"Focus sampling differs: {reports}")
            summary["rendering"][label] = compare_images(
                output / f"python-{label}/refocused.png", output / f"cpp-{label}/refocused.png")
            compare_images(output / f"python-{label}/depth.png", output / f"cpp-{label}/depth.png")
        source = cv.imread(str(image))
        unusual_input = cwd / "kid's \"lipstick\" — café 🌷.png"
        shutil.copyfile(image, unusual_input)
        for language, command in commands.items():
            lipstick = cv.imread(str(output / f"{language}-lipstick/refocused.png"))
            face = cv.imread(str(output / f"{language}-face/refocused.png"))
            changed = np.abs(lipstick.astype(np.int16) - face.astype(np.int16))
            switch_error = float(changed.mean())
            if switch_error < 1 or float(np.any(changed > 2, axis=2).mean()) < 0.1:
                raise AssertionError(f"Focus switch had no material effect: {language}")
            summary["rendering"][f"{language}_focus_switch_mean_difference"] = switch_error
            # Interior pixels on the selected surface retain source detail.
            for label, rendered in (("lipstick", lipstick), ("face", face)):
                x, y = focus_points[label]
                region = np.s_[y - 4:y + 5, x - 4:x + 5]
                difference = np.abs(rendered[region].astype(np.int16) - source[region].astype(np.int16))
                if int(difference.max()) > 1:
                    raise AssertionError(f"Selected interior lost sharp source pixels: {language}/{label}")
            destination = output / f"{language}-zero"
            run_cli(command, image, destination, cwd, focus_points["lipstick"],
                    depth=common_depth, strength=0)
            if not np.array_equal(source, cv.imread(str(destination / "refocused.png"))):
                raise AssertionError(f"Zero blur changed source pixels: {language}")
            # A chosen file can contain spaces, punctuation, and UTF-8 characters.
            destination = output / f"{language}-unicode"
            run_cli(command, unusual_input, destination, cwd, focus_points["lipstick"],
                    depth=common_depth, strength=0)
            if not np.array_equal(source, cv.imread(str(destination / "refocused.png"))):
                raise AssertionError(f"Unicode-path input changed source pixels: {language}")
            missing = subprocess.run([*command, "--input", str(cwd / "missing.png"), "--no-display"],
                                     cwd=cwd, text=True, capture_output=True, timeout=30)
            if missing.returncode == 0:
                raise AssertionError(f"Missing input accepted: {language}")
    (output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"VALIDATION PASSED: native DNN and Python/C++ parity. Results: {output}")


if __name__ == "__main__":
    main()
