
## Introduction to Video Classification & Human Activity Recognition

**This repository contains code for [Introduction to Video Classification & Human Activity Recogntion](https://learnopencv.com/introduction-to-video-classification-and-human-activity-recognition/) blogpost**.

<div align="middle">
<img src="https://learnopencv.com/wp-content/uploads/2021/01/A-person-doing-a-backflip.gif" alt="Video Classification" width="950">
</div>

<br>

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/4id6pk0if1jdvzh/AADvpboXF4WVAnvkSciYFIm_a?dl=1)

[<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab" width="200">](https://colab.research.google.com/drive/1Yxsyc7qTr7KjTyz8qa6mJqb3TagthWK-?usp=sharing)

## Local Setup

Use Python 3.12 and run the notebook from this directory. The data download cell uses `wget` and `unrar`. Skip it if the UCF50 class folders are already in `UCF50/`. Install Graphviz for the optional model diagram.

The prediction cells accept local MP4s in `Youtube_Videos/` named after the sample video IDs. To work offline, supply `8u0qjmHIOcE.mp4`, `ceRjxW4MpOY.mp4`, `ayI-e3cJM-0.mp4`, `XqqpZS0c1K0.mp4` and `WHBu6iePxKc.mp4`. For missing files, yt-dlp needs network access and may require a supported JavaScript runtime. Only download videos you have permission to use.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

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
