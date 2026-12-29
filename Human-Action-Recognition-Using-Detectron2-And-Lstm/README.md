
# Human Action Recognition using Detectron2 and LSTM

**This repository contains code for [Human Action Recognition using Detectron2 and LSTM](https://learnopencv.com/human-action-recognition-using-detectron2-and-lstm/) blogpost**.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/by7lb7c16u7l1kn/AACeWs1gepOp0N1VfB5kdkvCa?dl=1)

This is an application built to show how human action classification can be done using 2D Pose Estimation and LSTM RNN machine learning models. 

2D pose estimation is done using Facebook AI Research's Detectron2. A LSTM model is used to classify actions from 2D pose estimation output from a sequence of consecutive frames on a video. 

[Run the app in Colab](https://colab.research.google.com/github/spmallick/learnopencv/blob/master/Human-Action-Recognition-Using-Detectron2-And-Lstm/human_action_classification.ipynb) or [train the LSTM](https://colab.research.google.com/github/spmallick/learnopencv/blob/master/Human-Action-Recognition-Using-Detectron2-And-Lstm/lstm_train.ipynb).

## Installation

From this folder, create a Python 3.12 environment. For NVIDIA GPUs, choose [PyTorch wheels](https://pytorch.org/get-started/locally/) compatible with your driver for torch 2.13.0 and torchvision 0.28.0 before installing the requirements.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

LSTM training and evaluation use PyTorch Lightning 2.6.6. Only the video application needs Detectron2. Build it after installing PyTorch using a compatible C++ compiler and, for GPU builds, the CUDA toolkit.

```sh
python -m pip install wheel
python -m pip install --no-build-isolation git+https://github.com/facebookresearch/detectron2.git@8b61e102e7708427e039ecd9691bf159f4d34e5d
```

We tested training on macOS CPU and Linux with CUDA 12.6 PyTorch wheels. We tested the full video application on Linux with an NVIDIA GPU.
 

## LSTM training

We have trained our own LSTM model from data set given under https://github.com/stuarteiffert/RNN-for-Human-Activity-Recognition-using-2D-Pose-Input.

Since we are using Detectron2 for pose estimation, we have retrofitted the dataset to map to Detectron2 output format for training our LSTM model. (Original dataset is created using [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) library which output 18 keypoints (or more) per human from the input image while Detectron2 produces only 17 keypoints).

Model classifies the action into 6 categories
- JUMPING
- JUMPING_JACKS
- BOXING
- WAVING_2HANDS
- WAVING_1HAND
- CLAPPING_HANDS

Download and extract the [pose dataset](https://drive.usercontent.google.com/download?id=1IuZlyNjg6DMQE3iaO1Px6h1yLKgatynt&export=download). Each example has 32 frames. After dropping the neck point and reordering the joints, each frame contains 17 pairs of coordinates. To check the setup with one epoch, run the following command.

```sh
python -m src.train -d ./RNN-HAR-2D-Pose-database --epochs 1
```

Omit `--epochs 1` for the full 400-epoch schedule with early stopping. The best validation checkpoint is written under `lightning_logs/version_*/checkpoints`.

We have trained our LSTM model and have saved the best model at *models/saved_model.ckpt*, same is used in the application for inferencing when you run the application. 

<table><tr><td>
Validation Loss <br/>
<img src="images/val_loss.png" alt="validation loss" width="300"/>
</td>
<td>
Validation Accuracy <br/>
<img src="images/val_acc.png" alt="validation accuracy" width="300"/>
</td></tr></table>

## Running the application

From this folder, run `python app.py` and open [the local application](http://127.0.0.1:5000/). The first run downloads the Detectron2 keypoint model. The app selects a CUDA device when available. CPU inference is slower. In Colab, use the embedded application in the notebook.

You will see two options to do action classification
1. You can upload your own input video and click on 'Submit' botton to see the action classification results. If you are uploading your own video, make sure that video has a single person in it and is performing one of 6 the actions mentioned above. Also make sure that to upload a small video snippet, otherwise it might be very slow to process.
2. You can use the sample video you see on the page and click on 'Submit' button to see the results. Thanks to my son, who was kind enough to perform few actions and allowing me to record him :).

When you click on 'Submit', you will see a progress bar showing the progress and once done, you can download the output from the 'Download Result File' link. If you have submitted using the sample video given on the page, you can see that our model was able to classify the actions decently well. Actions infered from the video are shown on the out put video.

## Jupyter notebooks

We have provided jupytyer notebooks to run the application 
1. To run the application (for example in google colab),  use *human_action_classification.ipynb*
2. To train the LSTM model, use *lstm_train.ipynb* (You don't need this unless you want to retrain the model with your own data set or experiment with it.)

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
