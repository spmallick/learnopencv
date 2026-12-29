# Driver Drowsines Detection using Mediapipe in Python

**This repository contains code for the blog post [Driver Drowsines Detection using Mediapipe in Python](https://learnopencv.com/driver-drowsiness-detection-using-mediapipe-in-python/)**.

In this post, we will:

* Learn how to detect eye landmarks using the MediaPipe Face Landmarker in Python.
* Introduce and demonstrate the Eye Aspect Ratio (EAR) technique.
* Create a Drowsiness Detection web application using streamlit.
* Use streamlit-webrtc to help transmit real-time video/audio streams over the network.
* Deploy it on a cloud service.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/scl/fo/5uqodfo3b668xbtqzqqt0/h?dl=1&rlkey=cb2gkzoeobpvyv74299rbdg8c)

<img src = 'app_image/page_SS.jpg'>

## Run the example

Use a Python 3.12 environment. From this folder, run `python -m pip install -r requirements.txt` followed by `streamlit run streamlit_app.py`. To try the two included eye images without a camera, run `Blog-Code-Demo.ipynb` in a Jupyter kernel using the same environment.

The first run downloads Google's [Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) and verifies its SHA-256 checksum. For an offline run, put `face_landmarker.task` in `~/.cache/learnopencv/mediapipe` or set `MEDIAPIPE_MODEL_DIR` to a directory containing it. Inference runs locally.

The eye aspect ratio can change with the face model, lighting and camera position. Check the threshold on your own examples. This tutorial is a demonstration and should never be relied on to determine whether someone is safe to drive.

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
