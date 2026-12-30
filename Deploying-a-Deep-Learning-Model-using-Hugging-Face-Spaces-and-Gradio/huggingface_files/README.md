---
title: Pothole Yolov8 Nano
emoji: 🌖
colorFrom: pink
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

## Run the pothole demo

Use Python 3.12 and a fresh environment. From the `huggingface_files`
directory, install the dependencies and put the trained weights beside
`app.py`. The [original Space](https://huggingface.co/spaces/sovitrath/pothole_yolov8_nano/tree/5275606c421b18828b284aec1da456c5968e4a5d)
contains the checkpoint, which is omitted from this Git repository.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
curl --fail --location --output best.pt https://huggingface.co/spaces/sovitrath/pothole_yolov8_nano/resolve/5275606c421b18828b284aec1da456c5968e4a5d/best.pt
echo 'ce9a23590d666fcca004d3a2330f3e30b229bbe9df0dbf4b0fd390c20fbe67fe  best.pt' | shasum -a 256 -c -
python app.py
```

Only use weights you trust. When deploying, upload `best.pt` separately
to your Space. The local Git ignore rules exclude model files. The demo
downloads two example images and one video on first use. You can also
supply `image_0.jpg`, `image_1.jpg` and `video.mp4` in this directory.

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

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
