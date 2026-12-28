# Ultralytics YOLO26-OCR: A Hands-On Guide to Crop-Free OCR

This folder contains the notebook and assets for the LearnOpenCV blog post [Ultralytics YOLO26-OCR: A Hands-On Guide to Crop-Free OCR](https://learnopencv.com/ultralytics-yolo26-ocr-a-hands-on-guide-to-crop-free-ocr/).

YOLO26-OCR is Ultralytics' unified, crop-free text reader: one model finds the words and reads them in a single pass, across nine writing systems, with no separate detector or per-language switch. In this post we run it on twelve real photos and documents, step through the five model sizes, read a PDF and a short video, and export the model for CPU and GPU. Everything runs in a free Colab notebook.

<p align="center">
  <a href="https://learnopencv.com/ultralytics-yolo26-ocr-a-hands-on-guide-to-crop-free-ocr/">
    <img src="yolo26-ocr-featured.webp" alt="Ultralytics YOLO26-OCR" width="900">
  </a>
</p>

<p align="center">
  <a href="https://learnopencv.com/ultralytics-yolo26-ocr-a-hands-on-guide-to-crop-free-ocr/"><img src="https://img.shields.io/badge/Read%20the%20Blog-087EA4?style=for-the-badge" alt="Read the Blog"></a>
  &nbsp;
  <a href="https://colab.research.google.com/github/spmallick/learnopencv/blob/master/YOLO26-OCR-Crop-Free-Text-Recognition/YOLO26_OCR_Tutorial.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
</p>

## Run it

Open `YOLO26_OCR_Tutorial.ipynb` in Google Colab with the badge above, pick a T4 GPU runtime, and run all cells. The notebook installs a pinned `ultralytics` (>= 8.4.253), reads the sample images from this folder's `assets/` directory, and reproduces every figure in the post: the twelve per-example reads, the PDF and video demos, the five-size comparison, and the OpenVINO and TensorRT exports. No API key is needed, and it is friendly for a first read.

## What's inside

* `YOLO26_OCR_Tutorial.ipynb` — the full, runnable notebook. Each example has a short note on what it shows and a one-line takeaway, so you can follow it top to bottom even on a first pass.
* `assets/` — the twelve sample images the notebook runs on, each credited below.

## Image credits

All sample images are openly licensed. Sources:

| Image | Source | License |
|-------|--------|---------|
| `receipt.jpg` | Peter Merholz, via Wikimedia Commons | CC BY-SA 2.0 |
| `invoice.jpg` | Xuan Shi Sheng, via Wikimedia Commons | CC0 |
| `sign_japanese.jpg` | LERK, via Wikimedia Commons | CC BY-SA 3.0 |
| `sign_hindi.jpg` | Suyash Dwivedi, via Wikimedia Commons | CC BY-SA 4.0 |
| `sign_chinese.jpg` | APCAAM, via Wikimedia Commons | CC BY-SA 3.0 |
| `sign_korean.jpg` | Mario Sanchez Prada, via Wikimedia Commons | CC BY-SA 2.0 |
| `sign_english.jpg` | Tony 1212, via Wikimedia Commons | CC BY 4.0 |
| `medicine_box.jpg` | U.S. Food and Drug Administration, via Wikimedia Commons | Public domain |
| `sign_thai.jpg` | Chainwit., via Wikimedia Commons | CC BY 4.0 |
| `newspaper.jpg` | Frank Leslie's Illustrated Newspaper (1863), via Wikimedia Commons | Public domain |
| `street_plates.jpg` | Bart Everson, via Wikimedia Commons | CC BY 2.0 |
| `sign_arabic.jpg` | Marsupium, via Wikimedia Commons | CC BY-SA 4.0 |

## References

* [Ultralytics YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/)
* [Ultralytics OCR guide](https://docs.ultralytics.com/guides/ocr/)
* [Ultralytics GitHub repository](https://github.com/ultralytics/ultralytics)

## License

Code in this folder is released under the MIT License. Ultralytics YOLO26 is distributed under the AGPL-3.0 license (see the Ultralytics repository); using the model to produce the figures here does not change that. Sample images belong to their sources, listed above.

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
