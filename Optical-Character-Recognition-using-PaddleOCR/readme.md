# Optical Character Recognition using PaddleOCR.

<img src="https://learnopencv.com/wp-content/uploads/2022/06/Big-Vission-Landing-page-for-Blog-1.jpg" alt="PaddleOCR Feature Image">

This repository contains code of our blog post [Optical Character Recognition using PaddleOCR](https://learnopencv.com/optical-character-recognition-using-paddleocr/).

We will use PaddleOCR to perform OCR on various scenarios like Receipts, ID-cards, Road signs and more. This repository also focuses on comparing various models provided by PaddleOCR that are PP-OCRv3, PP-OCRv2, SRN and NRTR.

## Local PaddleOCR code

For the bundled `PaddleOCR/` sources, use a separate Python 3.12 environment. We tested the following CPU setup on Linux. Run the commands from this tutorial folder.

```sh
cd PaddleOCR
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install paddlepaddle==3.3.1 -r requirements.txt
python -m unittest discover -s tests -p "test_iaa_augment.py"
```

The detection configs keep their `IaaAugment` name. OpenCV and NumPy now implement the operations in those files. They support `Fliplr` with `p`, `Affine` with `rotate` and `Resize` with `size` as a scale or range. Custom configurations using other imgaug options need their own transforms. The tests check that the text polygons move with the pixels.

## Notebook requirements
- python-Levenshtein
- paddlepaddle-gpu
- paddleocr

## Notebooks
This repository contains two different notebooks for performing both the tasks as explained above.

- **[OCR_inference.ipynb](https://colab.research.google.com/github/sanyam83/learnopencv/blob/master/Optical%20Character%20Recognition%20using%20PaddleOCR/OCR_inference.ipynb)**: This notebook contains inference code of PaddleOCR. In this, PP-OCRv3 along with text detector, recognizer and angle classifier are tested on various real life scenarios.

- **[OCR_comparison.ipynb](https://colab.research.google.com/github/sanyam83/learnopencv/blob/master/Optical%20Character%20Recognition%20using%20PaddleOCR/OCR_comparison.ipynb)**: This notebook conatins the comparison code of the models provided by PaddleOCR toolkit. In this PP-OCRv3, PP-OCRv2, SRN and NRTR are tested on COCO text dataset. 


[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://www.dropbox.com/sh/lp03r43e3gneq9o/AAAlSOXQQihAGpCk4SD2DG2ea?dl=1)


## Output Examples

<img src="https://learnopencv.com/wp-content/uploads/2022/06/06-receipt1-output.jpg" alt="Invoice OCR output">

<img src="https://learnopencv.com/wp-content/uploads/2022/06/10-id-card-output.jpg" alt="OCR on ID card">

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
