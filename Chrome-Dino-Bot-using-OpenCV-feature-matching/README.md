# T-Rex Game Bot using Feature Matching in OpenCV

**This repository contains code for [How to build Chrome Dino game bot using OpenCV Feature Matching](https://learnopencv.com/how-to-build-chrome-dino-game-bot-using-opencv-feature-matching/) blogpost**.

A bot to automate Chrome Dino game using Feature Matching, AutoPyGUI and MSS.

### Install required packages

Use Python 3.12 with Tkinter and a graphical desktop. Install the Tk bindings for your Python interpreter if `python -m tkinter` is unavailable. The packages below provide screen capture, computer vision and keyboard control.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="download" width="200">](https://www.dropbox.com/sh/yjrnt9vhifvku8a/AABJaZvimTLz6PbaGCAbCGEVa?dl=1)

```
pip install -r requirements.txt
```
### Execution Guideline
 - Position chrome window to the right half of the screen.
 - Open terminal/powershell on the left half as shown below.
 - Navigate to the working directory and run the script.

<p align="center">
<img src="./Demo/tRexDemo.gif" alt="T-Rex Bot Demo")
</p>

The obstacle detection area should look something like the image shown below. If not,
play with the box height percentage and check if display auto scaling is ON. Further
instruction has been provided within the code.

<br>

<p align="center">
<img src="./Demo/Desired-Detection_area.jpg" alt="Detection_area")
</p>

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
