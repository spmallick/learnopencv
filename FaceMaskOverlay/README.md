# Using Facial Landmarks for Overlaying Faces with Medical Masks

**This repository contains the code for [Using Facial Landmarks for Overlaying Faces with Masks](https://www.learnopencv.com/using-facial-landmarks-for-overlaying-faces-with-masks/) blog post**.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/zriu09eaunjp0lu/AADXO9ccFm1ELWvNh2YWqQAJa?dl=1)

Most of the code is based on the [HRNet-Facial-Landmark-Detection](https://github.com/HRNet/HRNet-Facial-Landmark-Detection) repository, huge thanks to  them.

## Quick start

### Environment

Use a fresh Python 3.12 environment. The demo uses OpenCV 4 to read the
Caffe face detector. The original article used Python 3.6 and PyTorch 1.0.0.
We tested the bundled weights with PyTorch 2.13.0, 2.14.1 and 2.15.0 on
Linux with CPU inference. PyTorch 2.16 cannot load this legacy checkpoint
with restricted weight loading enabled. Keep that safeguard enabled.

### Installation

From the `FaceMaskOverlay` directory on Linux, run these commands.

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

The repository includes `HR18-300W.pth`, the face detector files in
`detection/`, and the annotated masks in `masks/`. Use a trusted copy of
the weights. The demo opens the default camera and displays the results.
Press Escape to exit.

### Run Demo

To run the demo, you need to execute the following command in your terminal:

```bash
python3 overlay_with_mask.py --cfg experiments/300w/face_alignment_300w_hrnet_w18.yaml --landmark_model HR18-300W.pth --mask_image masks/anti_covid.png
```

Try out different masks from the `masks` folder or use yours, but don't forget to annotate them first.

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
