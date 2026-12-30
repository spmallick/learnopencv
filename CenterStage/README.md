# Center Stage


<img src="https://learnopencv.com/wp-content/uploads/2022/08/Center-Stage-for-Zoom-Calls-using-Mediapipe-feature.gif" alt="Zoom Center using MediaPipe feature image" width="800">

This repository contains code for [Center Stage for Zoom Calls using MediaPipe](https://learnopencv.com/center-stage-for-zoom-calls-using-mediapipe/)


## Installation and Implementation

### Environment setup

Run these commands from the `CenterStage` directory with Python 3.12.

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

The example uses MediaPipe Tasks 1.5.0, OpenCV Contrib 4.11.0.86 and VidStab 1.7.4. Use the single OpenCV package in the requirements file. The first run downloads the [full-range sparse face model](https://storage.googleapis.com/mediapipe-assets/face_detection_full_range_sparse.tflite) and verifies its SHA-256 checksum. For offline use, save it as `face_detection_full_range_sparse.tflite` in `~/.cache/learnopencv/mediapipe/` or set `MEDIAPIPE_MODEL_DIR` to its directory.

The [original detector graph](https://github.com/google-ai-edge/mediapipe/blob/v0.8.10.1/mediapipe/modules/face_detection/face_detection_full_range.pbtxt) used a 0.6 score threshold. The example keeps that threshold and zooms in when the detected ear positions are less than 120 pixels apart horizontally.

To test the zoom rule, checksum rejection and camera cleanup without a webcam or a network connection, run the following command from the same directory.

```bash
python -m unittest discover -s tests -v
```

### Virtual camera setup

Use a [pyvirtualcam backend](https://github.com/letmaik/pyvirtualcam#installation) for your system. On Linux, install [v4l2loopback](https://github.com/umlaeute/v4l2loopback) and configure its output to match `/dev/video2` in `main.py`. Use a free virtual device distinct from the physical camera. Adapt the output path if your device number differs.

### Run the example

```bash
python main.py
```

The script opens camera 0 and requests 1280 × 720 video at 120 fps. Actual input speed depends on your camera and system. Select the virtual camera as the input in your call. Press Ctrl+C to stop the script.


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
