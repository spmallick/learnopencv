# Integrating ADAS with Keypoint Feature Pyramid Network for 3D LiDAR Object Detection

This repository contains the training scripts for Keypoint Feature Pyramid Network, specifically for 3D LiDAR Object Detection. In this case, the KITTI 360 Vision dataset has been used to train the detection model.   

It is part of the LearnOpenCV blog post - [Integrating ADAS with Keypoint Feature Pyramid Network for 3D LiDAR Object Detection](https://learnopencv.com/3d-lidar-object-detection/).

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://www.dropbox.com/scl/fi/3n1s68jtfkjmw2f5e5ctv/3D-LiDAR-Object-Detection.zip?rlkey=d8q6xvlxis4oxso4qki87omvc&dl=1)

![](readme_images/3D-LiDAR-Object-Detection.gif)

### Environment Setup

We tested Python 3.12 with PyTorch 2.13.0, torchvision 0.28.0 and TensorBoard 2.20.0 on Linux. For a GPU, choose [PyTorch wheels](https://pytorch.org/get-started/locally/) that match your driver before installing the requirements. Run these commands from the project folder.

```shell script
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
cd sfa
```

### Dataset Visualization
The following examples start in the `sfa` directory. Dataset visualization and training need the separate KITTI object detection data. To view the point clouds and 3D boxes, run this command.

```shell script
cd data_process
python kitti_dataset.py
cd ..
```

### Inference
The test script and both demos use the bundled `../checkpoints/fpn_resnet_18/Model_fpn_resnet_18_epoch_300.pth` checkpoint by default. The test script needs the KITTI testing images, calibration files and point clouds. Use `--no_cuda` for CPU inference. To save the displayed frames, add `--save_test_output` and set `--output_format` to `image` or `video`.

```shell script
python test.py --gpu_idx 0 --peak_thresh 0.2
```

### Video Demonstration
Similarly, inference can be run on a video stream: 

```shell script
python demo_2_sides.py --gpu_idx 0 --peak_thresh 0.2
```
### Training Pipeline

##### Single Machine w/ Single GPU

```shell script
python train.py --gpu_idx 0
```

##### Single Machine w/ Multiple GPUs

```shell script
python train.py --multiprocessing-distributed --world-size 1 --rank 0 --batch_size 64 --num_workers 8
```

### Evaluation Metrics - TensorBoard
To track the training progress, go to `logs/` folder and run: 

```shell script
cd logs/<saved_fn>/tensorboard/
tensorboard --logdir=./
```

Then, just go to [http://localhost:6006/](http://localhost:6006/)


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
