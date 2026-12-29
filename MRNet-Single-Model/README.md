# Stanford MRNet Challenge: Classifying Knee MRIs

**This repository contains code for [Stanford MRNet Challenge: Classifying Knee MRIs](https://www.learnopencv.com/stanford-mrnet-challenge-classifying-knee-mris/) blogpost**.

<div align="center">
<img src="https://learnopencv.com/wp-content/uploads/2022/08/MRNet-1.png" width ="1000">

For details about the dataset and the competition, refer to https://stanfordmlgroup.github.io/competitions/mrnet/

</div>

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/0jy7h1b4yj1elgn/AAAnStaGub3S4vJF9Blm8mtta?dl=1)

# Installation and Getting Started

1. Open the `MRNet-Single-Model` directory in a LearnOpenCV checkout.

2. Create and activate a Python 3.12 environment.

```shell
python3.12 -m venv .venv
source .venv/bin/activate
```

3. Install the dependencies. The first run downloads the original ImageNet
   weights for AlexNet through torchvision. For GPU training, install the
   matching [PyTorch and torchvision builds](https://pytorch.org/get-started/previous-versions/)
   for your CUDA installation before installing the requirements.

```shell
python -m pip install -r requirements.txt
```

   Run the dataset checks with `python -m unittest discover -s tests -v`. These checks
   use generated arrays and need no MRI data or model downloads.

4. Download the dataset (~5.7 GB), and put `train` and `valid` folders along with all the `.csv` files inside `images` folder at the root of this project.
```Shell
  images/
      train/
          axial/
          sagittal/
          coronal/
      valid/
          axial/
          sagittal/
          coronal/
      train-abnormal.csv
      train-acl.csv
      train-meniscus.csv
      valid-abnormal.csv
      valid-acl.csv
      valid-meniscus.csv
```      

5. The trainer creates the task directory under `weights/` when checkpoint
   saving is enabled.

6. Choose the task and training settings in `config.py`. The data loader uses
   one study per batch. It applies the same random rotation, translation and
   horizontal flip to all slices in a plane. Validation uses the center crop
   and normalization alone. Increase `num_workers` from zero to enable
   parallel data loading.

7. Now finally run the training using `python train.py`. All the logs for tensorboard will be stored in the `runs` directory at the root of the project.

*  **Tensorboard** Use tensorboard to view the evaluation results. Run the following command. 

```Shell
$ tensorboard --logdir runs/
```

or if you are using a remote connection

```Shell
$ tensorboard --logdir runs/ --host= <host_ip_id>
```

# Understanding the Dataset

<div align="center">

<img src="content/mri_scan.png" width ="650" height="600"/>

</div>
  
The dataset contains MRIs of different people. Each MRI consists of multiple images.
Each MRI has data in 3 perpendicular planes. And each plane as variable number of slices.

Each slice is an `256x256` image

For example:

For `MRI 1` we will have 3 planes:

Plane 1- with 35 slices

Plane 2- with 34 slices

Place 3 with 35 slices

Each MRI has to be classisifed against 3 diseases.

Major challenge with while selecting the model structure was the inconsistency in the data. Although the image size remains constant , the number of slices per plane are variable within a single MRI and varies across all MRIs.

So we are proposing a model for each plane. For each model the `batch size` will be variable and equal to `number of slices in the plane of the MRI`. So training each model, we will get features for each plane.

We also plan to have 3 separate models for each disease. 

# Model Specifications

<div align="center">

<img src="content/model.png" width ="700" height="490"/>

</div>

We will be using Alexnet pretrained as a feature extractor. When we would have trained the 3 models on the 3 planes, we will use its feature extractor layer as an input to a `global` model for the final classification.

# Contributors
<p > 
  -- Neelabh Madan   
 <a href = https://github.com/neelabh17 target='blank'> <img src=https://github.com/edent/SuperTinyIcons/blob/master/images/svg/github.svg height='30' weight='30'/></a>
<br>

-- Jatin Prakash <a href = https://github.com/bicycleman15 target='blank'> <img src=https://github.com/edent/SuperTinyIcons/blob/master/images/svg/github.svg height='30' weight='30'/></a>

***
This contains the code for **Stanford MRNet Challenge**. For more information - visit [**Stanford MRNet Challenge**.](https://www.learnopencv.com/stanford-mrnet-challenge/)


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
