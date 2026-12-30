import hashlib
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import requests
import torch
from omegaconf import DictConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode

# The checkpoint is deserialized at startup. Require restricted weight loading.
os.environ["ULTRALYTICS_SAFE_LOAD"] = "1"
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
# The original Space includes OmegaConf training metadata in its checkpoint.
ORIGINAL_SHA256 = "ce9a23590d666fcca004d3a2330f3e30b229bbe9df0dbf4b0fd390c20fbe67fe"


def load_detector(weights):
    if not weights.is_file():
        raise FileNotFoundError(f"Place the trained best.pt beside app.py. See README.md: {weights}")
    with weights.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest == ORIGINAL_SHA256:
        # Limit the extra metadata classes to these exact, known model bytes.
        metadata = [DictConfig, ContainerMetadata, Metadata, AnyNode, defaultdict, Any, dict, set]
        with torch.serialization.safe_globals(metadata):
            return YOLO(str(weights))
    return YOLO(str(weights))


model = load_detector(ROOT / "best.pt")

file_urls = [
    'https://www.dropbox.com/s/b5g97xo901zb3ds/pothole_example.jpg?dl=1',
    'https://www.dropbox.com/s/86uxlxxlm1iaexa/pothole_screenshot.png?dl=1',
    'https://www.dropbox.com/s/7sjfwncffg8xej2/video_7.mp4?dl=1'
]


# If a hosting page replaces a file, omit that example and keep uploads working.
EXAMPLE_DIGESTS = {
    "image_0.jpg": "336a12473d3c460e98ae486567b6ee0e0599e15bbf20755795662289d25d51a0",
    "image_1.jpg": "3d747a1f974b8bfa144c298a78e40571d828bbb6c904e7be030591b40c79b892",
    "video.mp4": "919e4ff5f44e76e718cc55b7b2eaf7cd13a97d6824fe420af514fea98576b0d7",
}


def download_file(url, save_name):
    target = ROOT / save_name
    if not target.is_file():
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != EXAMPLE_DIGESTS[save_name]:
                return None
            target.write_bytes(response.content)
        except (requests.RequestException, OSError):
            # The example files are optional. Users can still upload their own.
            return None
    return str(target)


images = [download_file(url, f"image_{i}.jpg") for i, url in enumerate(file_urls[:2])]
path = [[name] for name in images if name] or None
example_video = download_file(file_urls[2], "video.mp4")
video_path = [[example_video]] if example_video else None


def show_preds_image(image_path):
    image = cv2.imread(image_path)
    outputs = model.predict(source=image_path)
    results = outputs[0].cpu().numpy()
    for i, det in enumerate(results.boxes.xyxy):
        cv2.rectangle(
            image,
            (int(det[0]), int(det[1])),
            (int(det[2]), int(det[3])),
            color=(0, 0, 255),
            thickness=2,
            lineType=cv2.LINE_AA
        )
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

inputs_image = [
    gr.components.Image(type="filepath", label="Input Image"),
]
outputs_image = [
    gr.components.Image(type="numpy", label="Output Image"),
]
interface_image = gr.Interface(
    fn=show_preds_image,
    inputs=inputs_image,
    outputs=outputs_image,
    title="Pothole detector",
    examples=path,
    cache_examples=False,
)

def show_preds_video(video_path):
    cap = cv2.VideoCapture(video_path)
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_copy = frame.copy()
            outputs = model.predict(source=frame)
            results = outputs[0].cpu().numpy()
            for i, det in enumerate(results.boxes.xyxy):
                cv2.rectangle(
                    frame_copy,
                    (int(det[0]), int(det[1])),
                    (int(det[2]), int(det[3])),
                    color=(0, 0, 255),
                    thickness=2,
                    lineType=cv2.LINE_AA
                )
            yield cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


inputs_video = [
    gr.components.Video(label="Input Video"),

]
outputs_video = [
    gr.components.Image(type="numpy", label="Output Image"),
]
interface_video = gr.Interface(
    fn=show_preds_video,
    inputs=inputs_video,
    outputs=outputs_video,
    title="Pothole detector",
    examples=video_path,
    cache_examples=False,
)

demo = gr.TabbedInterface(
    [interface_image, interface_video],
    tab_names=['Image inference', 'Video inference']
).queue()


if __name__ == "__main__":
    demo.launch()
