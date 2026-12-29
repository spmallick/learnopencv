# Zoom Gestures 

<img src="https://learnopencv.com/wp-content/uploads/2022/06/Gesture-Control-in-Zoom-Meeting-MediaPipe.jpg" alt="Zoom Gesture using MediaPipe feature image" width="800">

This repository contains code for [Gesture Control in Zoom Calls using MediaPipe](https://learnopencv.com/gesture-control-in-zoom-call-using-mediapipe/)

## Installation and Implementation

### Environment Setup
```bash
python3 -m venv zoom-gestures
source zoom-gestures/bin/activate
pip3 install -r requirements.txt
```

Use Python 3.12. The first run downloads the official MediaPipe [hand](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task), [face](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite) and [landscape selfie](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/1/selfie_segmenter_landscape.tflite) models as each feature is used. For offline use, save these three files under their original names in `~/.cache/learnopencv/mediapipe` or set `MEDIAPIPE_MODEL_DIR` to your model directory. The loader checks the SHA-256 hashes before inference.

Test the preview before joining a call. The single-face check can miss people or temporarily hide the video when detection fails.

### Virtual Camera Setup

Install [v4l2loopback](https://github.com/umlaeute/v4l2loopback.git)

```bash
sudo modprobe v4l2loopback
```

### Run the main file

```bash
python3 main.py
```

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://www.dropbox.com/sh/y32jehs8s6xklrk/AACfMVxK6_0Bd6UxlkOGT8bZa?dl=1)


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
