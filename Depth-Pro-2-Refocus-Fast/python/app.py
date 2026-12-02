"""Click to refocus using one native OpenCV DNN prediction and one fast renderer."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2 as cv
import numpy as np

from refocus import Renderer, fit_preview

PROJECT = Path(__file__).resolve().parents[1]
WINDOW = "Depth Pro 2 - Fast Refocus (Python)"


def predict(image, model_path):
    """Load the prepared graph once; resize and restore inverse depth consistently."""
    model_path = model_path.expanduser().resolve()
    model_size = (960, 640)
    if model_path.suffix.lower() != ".onnx":
        manifest = cv.FileStorage(str(model_path), cv.FILE_STORAGE_READ)
        if not manifest.isOpened():
            raise FileNotFoundError(f"Missing model manifest: {model_path}. Run setup_model.py first.")
        graph = Path(manifest.getNode("model").string()).expanduser()
        model_size = (int(manifest.getNode("input_width").real()),
                      int(manifest.getNode("input_height").real()))
        manifest.release()
        model_path = graph if graph.is_absolute() else model_path.parent / graph
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing prepared ONNX graph: {model_path}")
    if min(model_size) < 32 or any(v % 32 for v in model_size):
        raise ValueError("Model dimensions must be positive multiples of 32")
    # OpenCV 5.0 names its native graph engine ENGINE_NEW; 5.1 renames it.
    engine = getattr(cv.dnn, "ENGINE_NEW", None)
    if engine is None:
        engine = cv.dnn.ENGINE_OPENCV
    net = cv.dnn.readNetFromONNX(str(model_path), engine)
    height, width = image.shape[:2]
    scale = min(model_size[0] / width, model_size[1] / height)
    rw, rh = (max(1, min(limit, math.floor(value * scale + 0.5)))
              for value, limit in ((width, model_size[0]), (height, model_size[1])))
    resized = cv.resize(image, (rw, rh), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
    left, top = (model_size[0] - rw) // 2, (model_size[1] - rh) // 2
    padded = cv.copyMakeBorder(resized, top, model_size[1] - rh - top,
                               left, model_size[0] - rw - left, cv.BORDER_REPLICATE)
    # Normalization is already in this graph: supply RGB floats in [0,1].
    net.setInput(cv.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True, crop=False), "pixel_values")
    net.setInput(np.array([model_size[0]], np.float32), "f_px")
    started = time.perf_counter()
    raw = net.forward("depth_meters").reshape(model_size[1], model_size[0])
    seconds = time.perf_counter() - started
    if np.any(np.isnan(raw)) or np.any(np.isfinite(raw) & (raw <= 0)):
        raise RuntimeError("Depth model returned NaN or non-positive distances")
    # Either infinity sign from division by signed zero means zero inverse depth.
    cropped = raw[top:top + rh, left:left + rw]
    inverse = np.zeros(cropped.shape, np.float32)
    np.divide(1.0, cropped, out=inverse, where=np.isfinite(cropped))
    inverse = cv.resize(inverse, (width, height), interpolation=cv.INTER_LINEAR)
    depth = np.full(inverse.shape, np.inf, np.float32)
    np.divide(1.0, inverse, out=depth, where=inverse > 0)
    if not np.any(np.isfinite(depth)):
        raise RuntimeError("Depth model returned no finite surfaces")
    return depth, seconds


def write_image(path, image):
    """Check the encoder's return value so a failed Save is visible."""
    if not cv.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def save(renderer, depth, point, focus, strength, focus_width, args, inference_seconds):
    """Export at source resolution, reusing depth rather than running DNN again."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = renderer.render(focus, strength, focus_width)
    elapsed = time.perf_counter() - started
    write_image(args.output_dir / "refocused.png", result)
    write_image(args.output_dir / "depth.png", renderer.depth_preview())
    storage = cv.FileStorage(str(args.output_dir / "depth.yml"), cv.FILE_STORAGE_WRITE)
    if not storage.isOpened():
        raise OSError(f"Cannot write depth.yml in {args.output_dir}")
    storage.write("depth", depth)
    storage.release()
    report = dict(input=str(args.input.resolve()), opencv=cv.__version__, focus_point=list(point),
                  focus=focus, strength=strength, focus_width=focus_width,
                  inference_seconds=inference_seconds, render_seconds=elapsed)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.validate:
        if result.shape != renderer.image_bgr.shape or result.dtype != np.uint8:
            raise RuntimeError("Unexpected rendered image format")
        if not np.array_equal(renderer.render(focus, 0, focus_width), renderer.image_bgr):
            raise RuntimeError("Zero-blur rendering did not preserve the source image")
        print("VALIDATION PASSED", flush=True)
    print(f"Saved {args.output_dir / 'refocused.png'} ({elapsed:.3f}s rendering)", flush=True)
    return report


def show(image, depth, source, args, inference_seconds):
    """A synchronous event loop keeps this demo small and easy to follow."""
    preview, preview_depth, scale = fit_preview(image, depth)
    renderer = Renderer(preview, preview_depth, source.depth_range)
    height, width = preview.shape[:2]
    initial = args.focus or (image.shape[1] // 2, image.shape[0] // 2)
    point = tuple(min(limit - 1, math.floor(value * scale + 0.5))
                  for value, limit in zip(initial, (width, height)))
    state = dict(point=point, focus=renderer.sample_focus(*point), dirty=True, mode="refocus")

    def click(event, x, y, flags, parameter):
        if event == cv.EVENT_LBUTTONDOWN and 0 <= x < width and 0 <= y < height:
            state.update(point=(x, y), focus=renderer.sample_focus(x, y), dirty=True, mode="refocus")

    cv.namedWindow(WINDOW, cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(WINDOW, click)
    # Trackbars only change numbers; the main loop renders once after changes.
    blur = math.floor(args.strength + 0.5)
    focus_width = math.floor(args.focus_width * 1000 + 0.5)
    cv.createTrackbar("Blur", WINDOW, blur, max(100, blur), lambda _: None)
    cv.createTrackbar("Focus width", WINDOW, focus_width, max(100, focus_width),
                       lambda _: None)
    previous = None
    while True:
        controls = (cv.getTrackbarPos("Blur", WINDOW), cv.getTrackbarPos("Focus width", WINDOW) / 1000.0)
        if controls != previous:
            state["dirty"] = True
            previous = controls
        if state["dirty"]:
            view = (renderer.image_bgr.copy() if state["mode"] == "original" else
                    renderer.depth_preview() if state["mode"] == "depth" else
                    renderer.render(state["focus"], *controls))
            cv.circle(view, state["point"], 7, (255, 255, 255), 2, cv.LINE_AA)
            canvas = cv.copyMakeBorder(view, 0, 60, 0, 0, cv.BORDER_CONSTANT, value=(25, 25, 25))
            cv.putText(canvas, "Click to focus | O Original | D Depth | R Reset | S Save | Q Quit",
                       (10, height + 23), cv.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv.LINE_AA)
            cv.putText(canvas, f"Focus: {state['focus']:.4f} | {state['mode']}", (10, height + 47),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv.LINE_AA)
            cv.imshow(WINDOW, canvas)
            state["dirty"] = False
        key = cv.waitKey(20) & 0xFF
        if key in (27, ord("q")) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("o"), ord("d")):
            selected = "original" if key == ord("o") else "depth"
            state.update(mode="refocus" if state["mode"] == selected else selected, dirty=True)
        elif key == ord("r"):
            point = (width // 2, height // 2)
            state.update(point=point, focus=renderer.sample_focus(*point), mode="refocus", dirty=True)
            cv.setTrackbarPos("Blur", WINDOW, 7)
            cv.setTrackbarPos("Focus width", WINDOW, 15)
        elif key == ord("s"):
            point = tuple(min(limit - 1, math.floor(value / scale + 0.5))
                          for value, limit in zip(state["point"], (image.shape[1], image.shape[0])))
            save(source, depth, point, state["focus"], controls[0] / scale, controls[1], args, inference_seconds)
    cv.destroyAllWindows()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT / "assets" / "lipstick.png")
    parser.add_argument("--model", type=Path, default=PROJECT / "models" / "model.yml",
                        help="Prepared ONNX file or setup_model.py YAML manifest")
    parser.add_argument("--depth", type=Path, help="Reuse a source-sized FileStorage 'depth' matrix for testing")
    parser.add_argument("--focus", nargs=2, type=int, metavar=("X", "Y"), help="Source-image pixel coordinates")
    parser.add_argument("--strength", type=float, default=7,
                        help="Blur in source pixels headlessly, viewer pixels in GUI (default: 7)")
    parser.add_argument("--focus-width", type=float, default=0.015,
                        help="Sharp inverse-depth interval half-width (default: 0.015)")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs")
    parser.add_argument("--no-display", action="store_true", help="Export without opening a window")
    parser.add_argument("--validate", action="store_true", help="Check output format and exact zero-blur preservation")
    args = parser.parse_args(argv)
    if not math.isfinite(args.strength) or not 0 <= args.strength <= 8192:
        parser.error("--strength must be a finite value in [0,8192]")
    if not math.isfinite(args.focus_width) or not 0 <= args.focus_width <= 1:
        parser.error("--focus-width must be a finite value in [0,1]")
    return args


def main(argv=None):
    args = parse_args(argv)
    if int(cv.__version__.split(".")[0]) != 5:
        raise RuntimeError(f"This native DNN demo requires OpenCV 5.x; found {cv.__version__}")
    image = cv.imread(str(args.input), cv.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {args.input}")
    point = tuple(args.focus or (image.shape[1] // 2, image.shape[0] // 2))
    if not 0 <= point[0] < image.shape[1] or not 0 <= point[1] < image.shape[0]:
        raise ValueError("Focus coordinates are outside the image")
    if args.depth:
        storage = cv.FileStorage(str(args.depth), cv.FILE_STORAGE_READ)
        depth = storage.getNode("depth").mat()
        storage.release()
        if depth is None:
            raise ValueError(f"Missing 'depth' matrix in {args.depth}")
        inference_seconds = 0.0
    else:
        print("Predicting depth once with native OpenCV DNN...", flush=True)
        depth, inference_seconds = predict(image, args.model)
        print(f"Depth inference: {inference_seconds:.3f}s", flush=True)
    renderer = Renderer(image, depth)
    focus = renderer.sample_focus(*point)  # Validate coordinates before opening a window.
    if args.no_display:
        save(renderer, depth, point, focus, args.strength, args.focus_width, args, inference_seconds)
    else:
        show(image, depth, renderer, args, inference_seconds)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, cv.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
