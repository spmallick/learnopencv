# CVPR 2024: An Overview and Key Papers

This repository contains the Notebook file and Python scripts to run the Inference.   

It is part of the LearnOpenCV blog post - [CVPR 2024: An Overview and Key Papers](https://learnopencv.com/cvpr2024/)

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://www.dropbox.com/scl/fo/dbdxwmcwm1cydouhd4w03/AMZut8qKzVWHq9j7lDfids8?rlkey=l40ucj9tjwktp325gh4hr9d0v&st=1asp4zrp&dl=1)

![](readme_images/feature.gif)

### Code and Requirements

Run the ``.ipynb`` files in your python environment.

Install the ``requirements.txt`` file if you want to run any of the research paper ``.py`` code.

### ZeroNVS single-image example

The ZeroNVS example uses its own environment. Start in this `CVPR-2024` folder on Linux x86-64 with Git, [uv](https://docs.astral.sh/uv/), Python 3.12, a C++20 compiler, the CUDA toolkit (`nvcc` on PATH) and an NVIDIA GPU. The tested machine used Ubuntu 24.04, GCC 13.3, CUDA toolkit 12.9 and a GeForce GTX 1080 Ti with 11 GB of memory. The PyTorch 2.13.0 and Torchvision 0.28.0 wheels use CUDA 12.6. Use a compatible driver and GPU.

Choose a new working directory outside this repository. Leave room for the original checkpoint (about 15 GB), a second copy of the model tensors (about 8 GB), the environment, native builds, model caches and outputs. The first run can take several minutes to build CUDA extensions and download additional weights.

```bash
workspace="$HOME/zeronvs-env"
export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS=3
bash setup_zeronvs.sh "$workspace"
```

The setup script installs `requirements-zeronvs.txt`, checks out the [ZeroNVS implementation](https://github.com/kylesargent/ZeroNVS/tree/5bfa13550594d20b17f4cd2ed434eebc144edea2) and builds its CUDA dependencies. It checks the source hashes before adapting the tiny-cuda-nn version parser and a C++20 name conflict in a local copy of nerfacc. If you need to select a GPU architecture explicitly, set it **before** running setup and keep it set for training. On the GTX 1080 Ti we used `export TCNN_CUDA_ARCHITECTURES=61 TORCH_CUDA_ARCH_LIST=6.1`.

Download the original [ZeroNVS checkpoint](https://drive.google.com/file/d/17WEMfs2HABJcdf4JmuIM3ti0uz37lSZg/view) once and prepare a weights-only copy. The converter checks the SHA-256 digest before loading, uses restricted deserialization, then reloads and compares every saved tensor. It refuses to overwrite an existing output.

```bash
"$workspace/.venv/bin/gdown" 17WEMfs2HABJcdf4JmuIM3ti0uz37lSZg -O "$workspace/zeronvs.ckpt"
"$workspace/.venv/bin/python" prepare_zeronvs_checkpoint.py \
    "$workspace/zeronvs.ckpt" "$workspace/ZeroNVS/zeronvs-weights.ckpt"
```

For a quick check, train six steps at two resolutions and render two validation views and four test views.

```bash
bash run_zeronvs.sh "$workspace" \
    'data.resolution_milestones=[3]' 'data.random_camera.resolution_milestones=[3]' \
    data.random_camera.n_val_views=2 data.random_camera.n_test_views=4 \
    trainer.max_steps=6 trainer.val_check_interval=6 checkpoint.save_last=false seed=42
```

For the 4,000-step run, use the following command. Both runs use the upstream motorcycle image. The launcher keeps the two training resolutions and reduces the random camera batch and samples per ray to fit the tested GPU. This affects memory use, training time and image quality.

```bash
bash run_zeronvs.sh "$workspace" seed=42
```

Each run creates a directory under `$workspace/ZeroNVS/outputs/zero123/`. Look in its `save/` folder for the validation and test MP4 files. The full run also writes training checkpoints in `ckpts/`. The six-step check tests the installation and rendering pipeline. Use the longer run to assess the reconstruction.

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
