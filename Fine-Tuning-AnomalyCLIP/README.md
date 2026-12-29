# Fine-Tuning AnomalyCLIP: Class-Agnostic Zero-Shot Anomaly Detection

These scripts extend [AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP/tree/3911738c0867544f545a076ad78f3f11d9ecbfdf). To use the tested setup, copy this folder's Python files into that checkout, keeping its `AnomalyCLIP_lib`, `dataset.py`, `utils.py`, `prompt_ensemble.py`, `loss.py` and `visualization.py`. Use this folder's `requirements.txt` in a clean Python 3.12 environment with a matching PyTorch and Torchvision installation. The CPU and CUDA checks used PyTorch 2.13.0 and Torchvision 0.28.0.

That upstream revision still uses `from pkg_resources import packaging`. Replace that line with `import packaging.version` in its `prompt_ensemble.py` and `AnomalyCLIP_lib/model_load.py` to use current packaging tools. The scripts look for the official `ViT-L-14-336px.pt` in `~/.cache/clip`. Set `CLIP_CACHE` to use a different directory.

Run the Python scripts from the assembled checkout. Set `TRAIN_DIR` and `EVAL_DIR` to the absolute paths of **separate** datasets. Each needs a `meta.json` with entries under `test.thyroid`, the default key read by the upstream loader even when called by `train.py`. Keep the evaluation examples out of the training folder.

```shell
python train.py --train_data_path "$TRAIN_DIR" --save_path ./checkpoint --features_list 24 --batch_size 2 --epoch 1 --save_freq 1
python test.py --data_path "$EVAL_DIR" --checkpoint_path ./checkpoint/epoch_1.pth --save_path ./results --features_list 24
```

The shell scripts and `tn3k.py` contain example paths that need to be changed for your machine.


It is part of the LearnOpenCV blog post - [Fine-Tuning AnomalyCLIP: Class-Agnostic Zero-Shot Anomaly Detection](https://learnopencv.com/fine-tuning-anomalyclip-medical-anomaly-clip/).

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://www.dropbox.com/scl/fo/8p0sdwxxpku7tbluk3wa2/AG82xiZvlMBxpZctQsDmmMo?rlkey=q7372jwbedz6cgnaa19an1uyb&st=hziyri9o&dl=1)

![](https://learnopencv.com/wp-content/uploads/2025/07/Fine-Tuning-AnomalyCLIP-Class-Agnostic-Zero-Shot-Anomaly-Detection-1.jpg)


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
