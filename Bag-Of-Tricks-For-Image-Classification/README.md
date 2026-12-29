
## Bag of Tricks for Image Classification with Convolutional Neural Networks

**This repository contains code for [Bag of Tricks for Image Classification with Convolutional Neural Networks](https://learnopencv.com/bag-of-tricks-for-image-classification/) blogpost**.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/szhe8r7eecr4xsp/AAANsa-FIaRNXIip3X_IA71Za?dl=1)

The pipeline is based on [pytorch-lightning framework](https://github.com/PyTorchLightning/pytorch-lightning).

### Installation

From this project folder, create a Python 3.12 environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For NVIDIA GPUs, select a compatible [PyTorch wheel](https://pytorch.org/get-started/locally/) for torch 2.13.0 and torchvision 0.28.0 before installing the requirements. We tested the CPU path on macOS and the CUDA 12.6 wheels on Linux.

### Dataset

Download [Food-101](https://www.kaggle.com/dansbecker/food-101/) and unpack it. Point `--data-root` at the directory containing `images` and `meta`. The split script reads `meta/train.txt` and `meta/test.txt` and copies the 21 selected classes into `train` and `test`.

```sh
python split_food-101.py --data-root ./data
```

### Training

```sh
python main.py --gpus 0 --max_epochs 40 --data-root ./data
```

Use `--gpus 1 --amp_level O1` for one NVIDIA GPU with native mixed precision. Lightning 2 also accepts `--accelerator gpu --devices 1 --precision 16-mixed` through this script. The legacy `O0` setting uses full precision. The other legacy AMP levels select native mixed precision.

You can combine any of the following options.

- `--use-smoothing` applies label smoothing.
- `--use-mixup` mixes images and their labels.
- `--use-cosine-scheduler` switches from a multistep learning rate schedule to cosine annealing.
- `--use-knowledge-distillation` adds a frozen ResNet-50 teacher. Download [the teacher checkpoint](https://www.dropbox.com/s/za5eeyhhy6pmpd2/bag_of_tricks_resnet50_teacher.ckpt?dl=1) into the working directory as `teacher.ckpt`. Its SHA-256 digest is `7bcaada9ed48a787425d071a004f47556f12e88ba01d1f9d087b142f2cae30a6`.

Run `python main.py --help` for all options. Lightning records the best validation accuracy in `avg_val_acc`, then tests the corresponding checkpoint. The accuracy metric accumulates class counts over the full epoch.

### Testing

Pass the saved checkpoint path from the training run. Include `--use-knowledge-distillation` if the model was trained with a teacher.

```sh
python main.py --gpus 0 --data-root ./data -e --checkpoint path/to/model.ckpt
```

### Colab Notebook

You can also train a colab-based version of this model:

[Open in Colab](https://colab.research.google.com/github/spmallick/learnopencv/blob/master/Bag-Of-Tricks-For-Image-Classification/bag-of-tricks-colab.ipynb)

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
