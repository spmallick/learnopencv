
# CenterNet model Inference using TensorFlow
**This repository contains the code for 
[CenterNet: Objects as Points - Anchor-free Object Detection Explained](https://learnopencv.com/centernet-anchor-free-object-detection-explained/) blogpost**.

<img src="https://learnopencv.com/wp-content/uploads/2022/10/CenterNet-Objects-as-Points-Feature.gif" alt="CenterNet: Objects as Points - Anchor-free Object Detection Explained" width="900">

Use readily available Google Colab notebook [<img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab">](https://colab.research.google.com/github/spmallick/learnopencv/blob/master/centernet-with-tf-hub/CenterNet-with-TF-Hub.ipynb)  or download the code below to work on your local system. 

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/scl/fo/gkihw6nkg569ga048gmit/h?dl=1&rlkey=wwtnu60uk2onota1bqrektagz)

## Requirements
```
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Tested with Python 3.12 on Linux. Run the cells in the [CenterNet notebook](CenterNet-with-TF-Hub.ipynb) in order. KaggleHub downloads the original [ResNet-101](https://www.kaggle.com/models/tensorflow/centernet-resnet/TensorFlow2/101v1-fpn-512x512) and [Hourglass-104](https://www.kaggle.com/models/tensorflow/centernet-hourglass/TensorFlow2/512x512) models on the first run. TensorFlow 2.20 loads the cached SavedModels directly. Allow about 1 GB for the model downloads and additional space for the extracted files.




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
