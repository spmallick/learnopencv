# How to convert a model from PyTorch to TensorRT and speed up inference

**This repository contains code for [How to convert a model from PyTorch to TensorRT and speed up inference](https://www.learnopencv.com/how-to-convert-a-model-from-pytorch-to-tensorrt-and-speed-up-inference/) blogpost**.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/mn3vommt37lngnf/AACwN2fUsPFM1XOGlZgWbqqPa?dl=1)

### Export ResNet50 from PyTorch

Run these commands in this project directory. They create a new `resnet50.onnx` in the current directory. Keep a copy of any existing model you want to retain. The first run downloads the Torchvision ResNet50 weights.

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python pytorch_model.py
```

PyTorch 2.13.0 and Torchvision 0.28.0 export a single opset 18 file for a batch of one 224 × 224 image. The example uses `dynamo=False` to keep the pooling and flatten operations compatible with the TensorRT 8.6 parser. The supplied photo should give `cup` (index 968) as the top prediction. Confidence values can vary slightly across engines.

### Run the Python TensorRT example

Use an NVIDIA GPU and a compatible [TensorRT installation](https://developer.nvidia.com/tensorrt). This example uses TensorRT 8.6 binding APIs that predate TensorRT 10. The tested Linux setup used TensorRT 8.6.1, CUDA 12.9, cuDNN 8.9, Python 3.10 and PyCUDA 2026.1. The TensorRT 8.6 Python bindings require a separate environment from the Python 3.12 example above.

Install the Python 3.10 TensorRT bindings from the matching SDK in this environment and make the CUDA, cuDNN and TensorRT libraries available to the dynamic linker. Use CPU PyTorch here for image preparation and postprocessing. TensorRT executes the network on the GPU.

```bash
python3.10 -m venv venv-trt
source venv-trt/bin/activate
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt pycuda==2026.1
# Install the matching TensorRT bindings in this environment before inference.
python trt_inference.py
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
