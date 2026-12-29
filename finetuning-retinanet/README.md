# FineTuning RetinaNet for Wildlife Animal Detection – PyTorch Tutorial

Train a RetinaNet detector, run image and video inference, or export a trained checkpoint to ONNX.

It is part of the LearnOpenCV blog post - [FineTuning RetinaNet for Wildlife Animal Detection – PyTorch Tutorial](https://learnopencv.com/finetuning-retinanet/).

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://www.dropbox.com/scl/fo/314by5p64ovi5yeoc0os1/AHGaxwfKak6fAOLcUz4kw7M?rlkey=fi7r0da4v38c5h7rmzcftzshl&st=q5tmlu2o&dl=1)

![](readme_images/feature.gif)

### Set up the environment

Run the commands from `finetuning-retinanet/` in an isolated Python 3.12 environment. Install FFmpeg for video conversion in the Gradio interface. The Python requirements use PyTorch 2.13.0, Torchvision 0.28.0 and Gradio 6.34.0. For GPU use, install the matching PyTorch and Torchvision wheels for your CUDA setup before installing the remaining packages.

```bash
python -m pip install -r requirements.txt
```

### Train a model

Place images in `data/train/images` and `data/valid/images`. Each matching file in the corresponding `labels` folder has one row per object, with a zero-based foreground class ID followed by normalized `xmin ymin xmax ymax` coordinates. Make sure each split contains at least one full batch. Set the batch size and epochs in `config.py`. Training downloads the COCO initialization weights on the first run.

```bash
python train.py
```

The latest training state goes to `outputs/last_model.pth`. Validation writes `outputs/best_model.pth` when mAP exceeds the previous best, starting at zero. Use a fresh output directory for a new experiment so a previous checkpoint cannot be mistaken for a new one. The previews use Matplotlib because the installed OpenCV package is headless. Set `VISUALIZE_TRANSFORMED_IMAGES = False` in `config.py` to skip them.

### Run inference

The original [wildlife checkpoint](https://huggingface.co/spaces/ankanpy/WildLife-Animal-Detection-using-RetinaNet/blob/b959f6ef6913b76a5839bb08d3b5959a77eacb68/outputs/best_model_79.pth) is separate from this repository. Inference first looks for `outputs/best_model_79.pth` and then for `outputs/best_model.pth` from training. Use trusted checkpoints only. The SHA-256 of the original checkpoint tested here is `82a9d5634acb4adeecdf8417cae2d26c6389ca7279472bc65fbc907a28300047`.

For Gradio, run `python app.py`. For video inference, put a clip such as `example.mp4` in a `videos` directory. The PyTorch command processes a directory and the ONNX command processes one file.

```bash
python inf_video.py --input videos --imgsz 640 --threshold 0.25
python export.py
python onnx-inf.py --video_path videos/example.mp4 --score_threshold 0.25
```

The export uses the TorchScript exporter at opset 18 with a fixed 640 × 640 input. The ONNX example runs on CPU and writes `outputs/output_onnx_video.mp4`. The PyTorch script writes under `inference_outputs/videos/`.

[![Hugging Face Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/ankanpy/WildLife-Animal-Detection-using-RetinaNet)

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
