## Run the Python examples

From this Python folder, install the dependencies in a fresh environment.
The image and video examples were checked with Python 3.12. Use a single
OpenCV wheel so the WeChat detector from the contrib modules is available.

```shell
python -m pip install -r requirements.txt
python wechatQRcodeReader.py sample-qrcode.jpg
python QRCode-comparision.py qRcode-sample.mp4
```

Omit the image argument to use the bundled photo. Omit the video argument
to use a webcam. Press `q` to stop the comparison.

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
