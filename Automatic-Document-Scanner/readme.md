# Automatic Document Scanner using OpenCV

**This repository contains code for [Automatic Document Scanner using OpenCV](https://learnopencv.com/automatic-document-scanner-using-opencv/) blog post**.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/i338audbv9yaptp/AABKAptWYRt8UMFZRz-QXrFPa?dl=1)

In this post, you will learn the following,

* Morphology
* Canny Edge Detection
* Contours
* Corner Detection using Douglas-Peucker algorithm
* Homography
* Perspective Transform

## Install requirements
```
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Use Python 3.12. From this folder, start the document scanner with
`python -m streamlit run app.py`. Upload a JPEG or PNG. If the automatic crop
misses the document, select **Adjust Manually**, mark the four corners,
click the first corner again to finish and choose **Get Scanned**. **Download Output** saves
the result as a PNG.

### Input

<img src = 'inputs/scanned-form.jpg'>

### Output:

<img src = 'grabcutop/aligned.jpg'>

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
