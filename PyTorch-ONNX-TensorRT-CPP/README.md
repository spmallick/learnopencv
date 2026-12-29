# How To Run Inference Using TensorRT C++ API

**This repository contains code for [How To Run Inference Using TensorRT C++ API](https://learnopencv.com/how-to-run-inference-using-tensorrt-c-api/) blogpost**.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/25lt4zpeww9mmbg/AAC4iNJsUSNoUa1JUprhIQTQa?dl=1)

### Export ResNet50 from PyTorch

Run these commands in this project directory. They create a new `resnet50.onnx` in the current directory. Keep a copy of any existing model you want to retain. The first run downloads the Torchvision ResNet50 weights.

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python pytorch_model.py
```

PyTorch 2.13.0 and Torchvision 0.28.0 export a single opset 18 file for a batch of one 224 × 224 image. The example uses `dynamo=False` to keep the pooling and flatten operations compatible with the TensorRT 8.6 parser. The supplied photo should give `cup` (index 968) as the top prediction. Confidence values can vary slightly across engines.

### Run the C++ TensorRT example

Use an NVIDIA GPU, a compatible CUDA toolkit and cuDNN, the TensorRT SDK with the ONNX parser, CMake and a C++17 compiler. The example uses OpenCV's CUDA image processing, including `cudaarithm` and `cudawarping`. It was tested on Linux with TensorRT 8.6.1, CUDA 12.9, cuDNN 8.9 and a CUDA build of OpenCV 5.0.0. The TensorRT binding APIs used here predate TensorRT 10.

Set `OpenCV_DIR` to the directory containing `OpenCVConfig.cmake` and `TensorRT_DIR` to the SDK root containing `include/` and `lib/`. Make the runtime libraries available to your dynamic linker. Run the executable from the project directory so it can read `imagenet_classes.txt`.

```bash
cmake -S . -B build -DOpenCV_DIR="$OpenCV_DIR" -DTensorRT_DIR="$TensorRT_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/trt_sample resnet50.onnx turkish_coffee.jpg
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
