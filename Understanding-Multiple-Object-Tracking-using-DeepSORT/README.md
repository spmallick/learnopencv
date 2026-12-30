# Understanding Multiple Object Tracking using DeepSORT

This directory contains code for the article [Understanding Multiple Object Tracking using DeepSORT](https://learnopencv.com/understanding-multiple-object-tracking-using-deepsort/)


[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://www.dropbox.com/sh/9b950v9rpe70pr0/AAAeXNIf21ZBxkMBtVc69XDqa?dl=1)

<img src="https://learnopencv.com/wp-content/uploads/2022/06/04-football-demo.gif" alt="Multiple Object Tracking using DeepSort" width="800">

## Run the bundled tracker

Use the current GitHub checkout from this folder. These steps were tested on
Linux x86-64 with Python 3.12 and CPU inference. The notebook and older
download above have separate setup instructions. If you use Apple silicon,
the PyTorch wheels in this range require macOS 14 or later. I checked wheel
availability on that platform and ran the examples on Linux.

The tracker reads the bundled `yolov5m.pt` and `model_data/mars-small128.pb`
from its working directory. Use only trusted model files. The loader accepts
the layers used in the bundled YOLOv5m checkpoint with PyTorch's restricted
loading enabled.

The repository already contains sample results in `yolov5/runs`. The tracker
overwrites the output video and appends to the tracking log. Start with a
fresh working directory for each run to keep those results intact.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r yolov5/requirements.txt
run_dir="$(mktemp -d)"
(
  cd yolov5
  cp -R deep_sort models utils model_data data detect.py detect_track.py export.py \
    requirements.txt yolov5m.pt sprint.mp4 football-video.mp4 "$run_dir/"
)
cd "$run_dir"
python detect_track.py --device cpu --weights yolov5m.pt --img 640 --source sprint.mp4 --save-txt --classes 0
python detect_track.py --device cpu --weights yolov5m.pt --img 640 --source football-video.mp4 --save-txt --classes 0 32
```

The first command tracks people. The second includes sports balls. Find the
videos and tracking logs under `$run_dir/runs`, with a matching `.mp4` and
`.txt` for each input. Copy the results you want to keep out of the temporary
directory.

Use the versions in `yolov5/requirements.txt`. The OpenCV pin keeps video
decoding consistent with the tested examples. TensorFlow 2.22.1 failed to
import with NumPy 2.6, and the bundled training logger and TorchScript
exporter still need `torch.jit.trace`.

---

<p align="center">
  <a href="https://bigvision.ai/">
    <img src="https://bigvision.ai/logos/logo.png" alt="BigVision.AI" width="300">
  </a>
</p>

<h2 align="center">Build Production-Ready Computer Vision &amp; AI Solutions</h2>

<p align="center">
  LearnOpenCV is maintained by <a href="https://bigvision.ai/"><strong>BigVision.AI</strong></a>, a computer vision and AI consulting company. We help organizations design, build, optimize, and deploy production-ready AI solutions. Our team has deep expertise in computer vision, deep learning, multimodal AI, and edge deployment, with experience solving complex technical challenges across industries.
</p>

<p align="center">
  Have a project in mind? Talk with our expert AI solution builders.
</p>

<p align="center">
  <a href="https://bigvision.ai/expert-ai-solution-builders?utm_source=locv-github">
    <img src="https://img.shields.io/badge/Get%20in%20Touch-087EA4?style=for-the-badge" alt="Get in Touch with BigVision.AI">
  </a>
</p>
