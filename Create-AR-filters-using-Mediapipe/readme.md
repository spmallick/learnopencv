# Create Snapchat/Instagram Filters Using Medipipe

**This repository contains code for [Create Snapchat/Instagram Filters Using Medipipe](https://learnopencv.com/create-snapchat-instagram-filters-using-mediapipe/) blogpost**.


## Install requirements

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/6ic5oiih2jwufp4/AABBQmu-wi61_ZFkHnKdHGmNa?dl=1)


```
pip install -r requirements.txt
```

Use Python 3.12. On first use the example downloads the [MediaPipe Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) from Google and verifies its SHA-256 checksum. For offline use, put `face_landmarker.task` in `~/.cache/learnopencv/mediapipe` or set `MEDIAPIPE_MODEL_DIR` to the directory containing it.

## Run Script
```
python apply_filter.py
```

## Sample Output

![](https://learnopencv.com/wp-content/uploads/2022/04/Create-Snapchat-Filters-using-MediaPipe.gif)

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
