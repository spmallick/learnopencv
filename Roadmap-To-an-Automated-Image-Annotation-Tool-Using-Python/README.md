# Roadmap To an Automated Image Annotation Tool Using Python

This repository contains code for the blog post [Roadmap-To-an-Automated-Image-Annotation-Tool-Using-Python](https://learnopencv.com/automated-image-annotation-tool-using-opencv-python/).

<img src="https://learnopencv.com/wp-content/uploads/2022/11/basic-annotation-flow-image-contour-based-opencv-contour-analysis-1024x435.jpg" alt="Annotation using OpenCV" width="900">

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/scl/fo/b5petr9sayird4yia81xr/h?dl=1&rlkey=l8tmchtivg3x1horrbwq5nro0)

## Install Requirements

```
pip install -r requirements.txt
```

Run either Streamlit app from this directory and upload a PNG or JPEG. Use the threshold settings or the HSV sliders to inspect the resulting mask.

```shell
streamlit run streamlit-threshold.py
streamlit run streamlit-hsv-segment.py
```

To annotate the included video without opening any windows, run `python gray_scale_video.py --no-display --output stags-comparison.mp4`. The headless OpenCV package writes the comparison video directly. A desktop OpenCV build can also show preview windows if you omit `--no-display`.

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
