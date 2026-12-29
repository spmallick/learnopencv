# PyTorch to CoreML model conversion

**This repository contains the code for [PyTorch to CoreML model conversion](https://learnopencv.com/pytorch-to-coreml-model-conversion/) blog post**.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/flirha33aorrlrz/AADu-XLuR_BQFO5ZhgYNPaZIa?dl=1)

## Installation

In this folder, set up a Python 3.12 environment. We tested the conversion and prediction steps on Apple silicon.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the script

```sh
python torch_to_coreml.py --model_name resnet18 --simplify
```

The first run downloads the ImageNet V1 weights. The command writes `resnet18.onnx`, `resnet18_simplified.onnx` and `resnet18.mlmodel` in the working directory. Omit `--simplify` to convert the original ONNX graph. The default input is a single 224 × 224 RGB image. Use `--input_size` to change the side length for a model that accepts another size.

The script compares ONNX Runtime predictions with PyTorch, rebuilds the selected ONNX graph with `onnx2torch` and checks that it still agrees with the original model. It then traces the graph for Core ML Tools and writes an iOS 13 neural network with features `input` and `output`. On macOS it also runs the saved Core ML model on the CPU and checks its predictions.

We tested `resnet18`, `resnet50` and `mobilenet_v3_large` with and without simplification. Other classifiers need ImageNet V1 weights, a single tensor output and operators supported by both converters. Core ML Tools 9.0 warns that its latest tested PyTorch version is 2.7. The checks above passed with the pinned PyTorch 2.13.0.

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
