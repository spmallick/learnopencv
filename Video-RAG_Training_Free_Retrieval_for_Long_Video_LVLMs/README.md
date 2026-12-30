# Video-RAG: Training-Free Retrieval for Long-Video LVLMs

For the integration described in the article, use `builder.py` with LLaVA-NeXT and `vidrag_pipeline.py` with Video-RAG. These two files depend on the upstream source trees and model weights. Update `video_path` in the pipeline before running it.

The local `requirements.txt` lists the helper dependencies for Python 3.12 on Linux, including PyTorch 2.13.0, Torchvision 0.28.0 and EVA-Decord 0.6.1. Use a fresh environment. Both Decord packages install the same `decord` module, so installing them together can overwrite files. Install FFmpeg with both `ffmpeg` and `ffprobe` on your PATH. The audio helpers use them to prepare mono 16 kHz chunks. For offline CUDA inference with Transformers 5.27.1, set `USE_HUB_KERNELS=0` before starting Python to avoid fetching optional kernels.

Keep the upstream training environment separate. LLaVA-NeXT's training extras pin an older PyTorch and Transformers stack. The local requirements cover the helpers and do not install the entire upstream inference pipeline.

It is part of the LearnOpenCV blog post - [Video-RAG: Training-Free Retrieval for Long-Video LVLMs](https://learnopencv.com/video-rag-for-long-videos/).

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://www.dropbox.com/scl/fo/2z2v2nycfgcfz4hapfw13/AHg5awm-k3--SG-ywXm4Ung?rlkey=w1ozffqor79sotbpjllfw9y89&st=51jxcqtb&dl=1)

![](https://learnopencv.com/wp-content/uploads/2025/08/Video-RAG-Training-Free-Retrieval-for-Long-Video-LVLMs.gif)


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
