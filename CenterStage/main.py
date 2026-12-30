"""Center Stage with a full-range MediaPipe face detector and a virtual camera."""

import hashlib
import os
import platform
import tempfile
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import cv2
import mediapipe as mp
import pyvirtualcam
from pyvirtualcam import PixelFormat
from vidstab import VidStab


gb_zoom = 1.4
MODEL_NAME = "face_detection_full_range_sparse.tflite"
MODEL_SHA256 = "2c3728e6da56f21e21a320433396fb06d40d9088f2247c05e5635a688d45dfe1"


@lru_cache(maxsize=1)
def model_bytes():
    """Cache the same sparse model bundled with the full-range Solutions graph."""
    directory = Path(os.getenv("MEDIAPIPE_MODEL_DIR") or Path.home() / ".cache" / "learnopencv" / "mediapipe")
    path = directory / MODEL_NAME
    if path.is_file():
        data = path.read_bytes()
    else:
        url = "https://storage.googleapis.com/mediapipe-assets/" + MODEL_NAME
        with urlopen(url, timeout=60) as response:
            data = response.read(2_000_000)

    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError(f"Unexpected model checksum. Check {path} before retrying.")

    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        # Publish a complete file so another process never reads a partial download.
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            temporary = Path(temp) / MODEL_NAME
            temporary.write_bytes(data)
            os.replace(temporary, path)
    return data


def create_detector():
    """Use the thresholds of the original full-range MediaPipe graph."""
    base = mp.tasks.BaseOptions(model_asset_buffer=model_bytes())
    # The full-range graph used 0.6 in its detection calculator, even when
    # the old Python wrapper received 0.5. A lower value changes the zoom.
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=base,
        min_detection_confidence=0.6,
        min_suppression_threshold=0.3,
    )
    return mp.tasks.vision.FaceDetector.create_from_options(options)


def zoom_at(image, coord=None, zoom_type=None):
    """Scale the frame around the detected nose or the image center."""
    global gb_zoom
    # Move one step toward the close-up when the ears are less than 120 pixels apart.
    if zoom_type == 'transition' and gb_zoom < 3.0:
        gb_zoom = gb_zoom + 0.1

    # Ease back to the starting zoom when the subject moves closer or leaves.
    if gb_zoom != 1.4 and zoom_type is None:
        gb_zoom = gb_zoom - 0.1

    height, width = image.shape[:2]
    center = (width / 2, height / 2) if coord is None else tuple(coord)
    rot_mat = cv2.getRotationMatrix2D(center, 0, gb_zoom)
    return cv2.warpAffine(image, rot_mat, (width, height), flags=cv2.INTER_LINEAR)


def frame_manipulate(img, detector=None):
    """Process a BGR frame. A video loop can reuse a detector across frames."""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    # Close a one-off detector here. The video loop owns its shared detector.
    context = create_detector() if detector is None else nullcontext(detector)
    with context as active:
        detections = active.detect(frame).detections

    height, width = img.shape[:2]
    coordinates = None
    zoom_transition = None
    for detection in detections:
        # Preserve the example's multiple-face rule. The last face sets the
        # center, and any face with closely spaced ears triggers a zoom.
        nose = detection.keypoints[2]
        right_ear, left_ear = detection.keypoints[4:6]
        coordinates = [int(nose.x * width), int(nose.y * height)]
        if int(left_ear.x * width) - int(right_ear.x * width) < 120:
            zoom_transition = 'transition'

    return zoom_at(img, coord=coordinates, zoom_type=zoom_transition)


def main():
    stabilizer = VidStab()
    device = "/dev/video2" if platform.system() == "Linux" else None

    # Initialize once and keep the live loop free of network and model setup.
    with create_detector() as detector:
        cap = cv2.VideoCapture(0)
        try:
            if not cap.isOpened():
                raise RuntimeError("Could not open input camera 0.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 120)

            with pyvirtualcam.Camera(1280, 720, 120, device=device, fmt=PixelFormat.BGR) as cam:
                print('Virtual camera device: ' + cam.device)
                while True:
                    success, img = cap.read()
                    if not success or img is None:
                        break
                    zoomed = frame_manipulate(img, detector)
                    # Stabilize after the zoom, then restore the virtual camera's frame size.
                    stable = stabilizer.stabilize_frame(
                        input_frame=zoomed, smoothing_window=2, border_size=-20
                    )
                    if stable is None:
                        continue
                    output = cv2.resize(stable, (1280, 720), interpolation=cv2.INTER_CUBIC)
                    cam.send(output)
                    cam.sleep_until_next_frame()
        finally:
            cap.release()


if __name__ == '__main__':
    main()
