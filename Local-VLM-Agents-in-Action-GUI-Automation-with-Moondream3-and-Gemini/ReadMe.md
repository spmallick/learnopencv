# Local VLM Agents in Action: GUI Automation with Moondream3 and Gemini

![VLM based Open Agents](https://learnopencv.com/wp-content/uploads/2025/09/Local-VLM-Agents-in-Action.jpg)

This repository contains the code for the blog post [Local VLM Agents in Action: GUI Automation with Moondream3 and Gemini](https://learnopencv.com/build-vlm-agents). This is a part of the LearnOpenCV blog.

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://www.dropbox.com/scl/fo/xayhorx096myzj8k18kwf/AIW17UgJ0Z7fnGKGc0aLTRA?rlkey=cs0pqpy2ctacca6jl9kyip0xd&st=377mx3ha&dl=1)

### Set up the examples

Use a new Python 3.12 environment with [uv](https://docs.astral.sh/uv/), an NVIDIA GPU and a driver compatible with the CUDA 12.6 wheels. Both examples load the full model on a single GPU in bfloat16. The weights alone take about 17.3 GiB, with additional memory needed for the image and attention caches. Allow more for larger screenshots.

Run these commands from this folder. On Windows, use `.\.venv\Scripts\Activate.ps1` in PowerShell in place of the `source` command. Set `$env:USE_HUB_KERNELS = "0"` in PowerShell in place of `export`.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.13.0 torchvision==0.28.0
uv pip install -r requirements.txt
uv pip check
export USE_HUB_KERNELS=0
```

Both examples execute Python model code from a [pinned Moondream revision](https://huggingface.co/moondream/moondream3-preview/tree/5112966d1a723413b1c9a1e8bea272b72e647b35) and load safetensors weights. The first run downloads the model and its tokenizer. Review the model code before running it.

### Try local inference

Run `jupyter lab` and open `Moondream3-Preview-Model-fp16.ipynb`. The example paths refer to `bird.jpg`, `apples.png`, `cable-trip.jpg`, `ocr.png` and `table.png` in an external `../../tasks/` directory. Provide your own images there or update the paths. The notebook runs without a Gemini key. Its saved outputs show the original examples.

### Desktop agent

Run `python openAgent.py --help` to see the arguments from an interactive desktop. The application paths in the example assume Windows.

**Use a disposable desktop without private data or signed-in accounts.** Supplying `--task` starts the agent. It can execute the plan immediately, including clicks, keystrokes and application launches. The agent uses the Gemini API for planning and can send screenshots to Google for text extraction. It also writes `screen.png` locally. API calls can incur charges. Google [redirects the `gemini-2.5-flash` model ID](https://ai.google.dev/gemini-api/docs/deprecations) to its replacement. Check current routing and pricing before use.

For a live run, set `GEMINI_API_KEY` in the process environment and use `python openAgent.py --task "YOUR TASK"`. Keep the key out of the source code and notebook. Move the pointer to a screen corner to trigger PyAutoGUI's fail-safe on its next check.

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
