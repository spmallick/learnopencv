# Image Captioning using ResNet and LSTM

This repository contains the Notebook file to Train the Model and Python script to run the Inference.   

It is part of the LearnOpenCV blog post - [Image Captioning using ResNet and LSTM](https://learnopencv.com/image-captioning/)

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://www.dropbox.com/scl/fo/ygk328pan60jurakyfkqz/AGucvKfGpBMLwp9lfTf03nI?rlkey=n42yvjz9tzoxcpc653xmq41a5&st=dbbki54w&dl=1)

![](readme_images/feature.gif)

### Train the model and run inference

Use a fresh Python 3.12 environment. From this folder, run the following command.

```bash
python -m pip install -r requirements.txt
```

Open `train.ipynb` in Jupyter with that environment as its kernel. Put the Flickr8k images in `flickr8k/Images/` and the captions in `flickr8k/captions.txt`, a CSV with the header `image,caption`. The first training run downloads the pretrained ResNet-50 weights. Run the cells in order to create `vocab.pkl`, `best_checkpoint.pth` and `final_model.pth`. To resume training, keep the same dataset and vocabulary, set `RESUME = True` and rerun the notebook.

For inference, keep `vocab.pkl` and `final_model.pth` from the same run next to `app.py`. Only load files you created or trust. A pickle file can execute code.

```bash
python app.py
```

Open the local Gradio URL and upload an image. Use `python app.py --share` only if you want a public link.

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
