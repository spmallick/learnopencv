## Classification With Localization: Convert any Keras Classifier to a Detector.

**This repository contains code for [Classification With Localization: Convert any Keras Classifier to a Detector](https://www.learnopencv.com/classification-with-localization/) blogpost**.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/39hx6b0llfhr9q7/AAAvjhW-MFFDvD6e9brvnWt5a?dl=1)

Open the [updated notebook in Colab](https://colab.research.google.com/github/spmallick/learnopencv/blob/master/Classification-with-localization-convert-any-keras-classifier-into-a-detector/%5BLearnOpenCV%5D_Classification_With_Localization_Notebook.ipynb).

## Local Setup

Tested with Python 3.12.x.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Run the notebook cells in order. TensorFlow 2.20 and Keras 3.16 use NumPy 2.2.6 here. The first run downloads the [three-class Caltech subset](https://zenodo.org/records/4126613) and the NASNetMobile ImageNet weights. OpenCV and NumPy transform the photographs and the four corners of each box together. The optional model diagram uses Graphviz if `dot` is installed.

Training allows up to 500 epochs with early stopping. Set `epochs=1` in the training cell for a quick check. The notebook saves `caltech.h5` and reloads it for inference.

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
