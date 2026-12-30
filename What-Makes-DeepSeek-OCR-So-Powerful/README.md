# What Makes DeepSeek OCR So Powerful?

This repository contains notebooks for running inference on images using DeepSeek-OCR. Find detailed explanation in the blog post [What Makes DeepSeek OCR So Powerful?](https://learnopencv.com/what-makes-deepseek-ocr-so-powerful/).


<img src="https://learnopencv.com/wp-content/uploads/2025/11/DeepSeek-OCR-Paper-Explained.jpg" alt="DeepSeek OCR Explained" width="1000">

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/scl/fo/a3qb7ue9calbv5ast0m53/AHQzBU1asmeyCgUD9I-BEUA?rlkey=48or23ma4oz4a6k3jw50ushlp&st=44cpp2zo&dl=1)

### Running the two Transformers notebooks

Use a new Python 3.12 environment with an NVIDIA GPU and a compatible driver. From this folder, install the CUDA 12.6 wheels first. These commands use [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.13.0 torchvision==0.28.0
uv pip install -r requirements-transformers.txt
uv pip check
jupyter lab
```

On Windows, activate the environment in PowerShell with `.\.venv\Scripts\Activate.ps1` instead of the `source` command. Open either `Deepseek-OCR-transformer.ipynb` or `Deepseek-OCR-Q4-transformer.ipynb`. Shut down the first kernel before switching models to free GPU memory. Keep the vLLM example in a separate environment.

The notebooks download the [original model](https://huggingface.co/deepseek-ai/DeepSeek-OCR/tree/9f30c71f441d010e5429c532364a86705536c53a) or a [4-bit conversion](https://huggingface.co/Jalea96/DeepSeek-OCR-bnb-4bit-NF4/tree/67154c793a4f82f7e68df248df2d180c84e945e3). Both use standard attention unless a compatible FlashAttention 2 installation passes a CUDA check. A wheel built for another PyTorch release can fail to load. The standard path works without the extension.

Set each `image_file` to a trusted local image. The example paths point to `../../tasks/github-readme.png`, `ocr.png`, `table.png` and `multi-page-pdf.png` in the same external folder. Supply those files or edit the paths. Choose a separate `output_path` for each result you want to keep. The model saves Markdown and an annotated image, and repeated runs can overwrite them. Recorded notebook outputs are from the original examples.

Keep [deepseek_ocr_compat.py](deepseek_ocr_compat.py) beside the notebooks and start Jupyter from this folder. The original snapshots target an older Transformers API. The helper verifies the SHA-256 hashes of all five Python files for the selected revision, then adapts a temporary copy for Transformers 5.27.1. It uses the current attention and generation APIs, reads coordinates as literal data and loads the original safetensors weights. It leaves the installed packages and the downloaded model files unchanged. Restart the kernel after installing the requirements.

**Run only in an isolated environment with trusted documents.** Both snapshots still execute Python from the pinned revision. Keep credentials and sensitive data out of the environment. If the source check fails, verify the revision and download a fresh copy before running the model.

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
