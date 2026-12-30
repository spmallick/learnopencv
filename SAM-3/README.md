# [SAM-3: What’s New, How It Works, and Why It Matters](https://learnopencv.com/sam-3-whats-new/)

**Updated December 30, 2026.** Includes native SAM 3.1 stateful video tracking
and a separate Meta Model API notebook. The hosted example decodes segmentation
masks without installing PyTorch or downloading the checkpoint.

[<img src="./featured_image_SAM_3.jpg" alt="SAM 3 Promptable Concept Segmentation" width="100%">](https://learnopencv.com/sam-3-whats-new/)

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://github.com/spmallick/learnopencv/releases/download/sam-3-1-api-notebooks-2026.09.20/SAM-3.zip)

The download above is the September snapshot. For the updated CUDA setup and
audio handling, use the [current project folder](https://github.com/spmallick/learnopencv/tree/master/SAM-3)
in this repository. The archive predates `prepare_sam3.py`.

## What This Example Does

The script opens one SAM 3.1 inference session, supplies one text noun phrase,
and propagates the resulting object identities through the complete video.
OpenCV then renders a stable color and object ID for every returned mask. This
separation is important: SAM 3.1 performs the temporal tracking; OpenCV handles
video decoding and visualization.

A text prompt is one concept phrase, such as `person wearing a red shirt`.
In Meta’s native predictor and Meta Model API, commas do not turn one string
into a documented multi-label request. Run a
separate session when you need an independently defined concept.

## Native Tracking Requirements

The native example was tested on Linux x86-64 with the following setup.

- Python 3.12, PyTorch 2.13.0 and torchvision 0.28.0
- An NVIDIA GPU and a driver compatible with the CUDA 12.6 PyTorch wheels
- Access to the gated [facebook/sam3.1 checkpoint](https://huggingface.co/facebook/sam3.1)
- The pinned [Meta SAM 3 source](https://github.com/facebookresearch/sam3/tree/660a5e9e1b8b4c02c0ad97229b88a09a6e4ff5b7)
- FFmpeg and FFprobe to preserve source audio

By default the decoder can use PyTorch's math implementation of attention
when Flash Attention is unavailable. This fallback can use substantially more
GPU memory. Even a short clip can exceed 11 GB. Use a GPU with enough memory
for your video. The separate `--fa3` option needs compatible hardware and
the optional FlashAttention 3 kernels.

The pinned Meta revision also has a documented multiplex-session argument
mismatch ([Meta issue #544](https://github.com/facebookresearch/sam3/issues/544)).
The companion detects that exact signature mismatch and filters only the
unsupported `offload_state_to_cpu` keyword during session creation. The guard
becomes a no-op when Meta's multiplex model accepts that argument upstream.

## Project Layout

```text
SAM-3/
├── .gitignore
├── README.md
├── featured_image_SAM_3.jpg
├── prepare_sam3.py
├── requirements.txt
├── requirements-api.txt
├── sam3_meta_api.ipynb
├── meta_sam31_video_api.py
├── sam3_inference.ipynb
├── sam3_video_tracking.py
└── tests/
    ├── test_meta_sam31_video_api.py
    └── test_sam3_video_tracking.py
```

## Native Installation

Start at the root of your LearnOpenCV checkout. The remaining commands use
`SAM-3` as the working directory. Use a fresh environment and a fresh clone
under the ignored `vendor/` directory.

```bash
cd SAM-3
python3.12 -m venv .venv-sam31
source .venv-sam31/bin/activate
python -m pip install --upgrade pip==26.3.1

git init -q vendor/sam3
git -C vendor/sam3 fetch --depth 1 https://github.com/facebookresearch/sam3.git 660a5e9e1b8b4c02c0ad97229b88a09a6e4ff5b7
git -C vendor/sam3 checkout --detach FETCH_HEAD
python prepare_sam3.py

python -m pip install torch==2.13.0 torchvision==0.28.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e "./vendor/sam3[notebooks]" -r requirements.txt setuptools==84.2.1
python -m pip check
```

Choose the [PyTorch wheel](https://pytorch.org/get-started/previous-versions/#v2130)
that supports your GPU and driver. If you need CUDA 13.0, change `cu126`
to `cu130` in the PyTorch installation command. Both builds passed the installation
checks and native unit tests. Checkpoint inference used the CUDA 12.6 wheels.

Read the [SAM license](https://github.com/facebookresearch/sam3/blob/660a5e9e1b8b4c02c0ad97229b88a09a6e4ff5b7/LICENSE)
before using the model. `prepare_sam3.py` verifies the revision and file
digests before updating three files in the local clone. It selects EVA-Decord
0.6.1 for the `decord` import, reads the bundled vocabulary with
`importlib.resources` and enables the attention fallback. Rerunning the script
leaves a prepared checkout unchanged. If verification fails, preserve any
local edits and repeat the setup with a clean checkout.

## Run Stateful SAM 3.1 Tracking

For automatic downloads, obtain model access and run `hf auth login` before
the first run. Replace `input.mp4` with your own video.

```bash
python sam3_video_tracking.py \
  --video input.mp4 \
  --output output-sam31.mp4 \
  --prompt "person"
```

You can also point the script to a local checkpoint.

```bash
python sam3_video_tracking.py \
  --video input.mp4 \
  --output output-sam31.mp4 \
  --prompt "person" \
  --checkpoint /path/to/sam3.1_multiplex.pt
```

By default, the renderer copies the source video's audio into the finished
file. Install FFmpeg for this step, or pass `--no-audio` when a silent output is
intentional.

The default Object Multiplex bucket contains 16 objects. Increase the overall
capacity while retaining 16-object buckets when a scene contains more tracked
instances:

```bash
python sam3_video_tracking.py \
  --video crowded-scene.mp4 \
  --output crowded-scene-sam31.mp4 \
  --prompt "person" \
  --max-objects 128 \
  --multiplex-count 16 \
  --compile
```

Compilation adds startup cost, so measure after warm-up and report the GPU,
object count, video resolution, and software versions with any speed result.

## Notebooks

- `sam3_inference.ipynb` teaches the native stateful flow in small steps and
  imports `sam3_video_tracking.py`. Use the pinned CUDA installation above.
- `sam3_meta_api.ipynb` uses Meta Model API and needs no local GPU or checkpoint.
  It uses notebook-native `await`, keeps credentials out of saved cells, and
  decodes masks with their source frame indices and object IDs.

Start JupyterLab in the current `SAM-3` folder using the environment for the
chosen notebook. The native installation above includes JupyterLab. For the
hosted notebook, set up the API environment below first.

```bash
python -m jupyter lab
```

## Hosted Meta Model API

The hosted script supports Python 3.10 or newer. JupyterLab 4.7 requires
Python 3.11 or newer. The commands below use Python 3.12 in a separate
environment for the hosted notebook and script.
Open a new terminal in the current `SAM-3` folder.

```bash
python3.12 -m venv .venv-api
source .venv-api/bin/activate
python -m pip install --upgrade pip==26.3.1
python -m pip install -r requirements-api.txt
# For the hosted notebook
python -m pip install "jupyterlab>=4.7.0,<5"
```

Create a Meta Model API key and configure `MODEL_API_KEY` privately in your
execution environment, or use the notebook's hidden credential prompt. Provide
an authorized public MP4 or MOV URL. Account access and billing are required;
Hugging Face checkpoint approval is a separate route.

```bash
python meta_sam31_video_api.py https://your-host/clip.mp4 --prompt person \
  --output-dir api-output
```

The helper requests `sam-3.1`, saves decoded mask crops as 8-bit grayscale PNGs with PyPNG, and writes
a JSON manifest to `api-output`. The latest revision is retained for each frame and object. Frame indices and
object IDs can be sparse; mask dimensions describe the crop rather than the full video
frame. The returned box locates that crop in the source image.

Meta's documented hosted limits are 15,000 input frames and 16 tracked objects
per frame, with one concept phrase per request. The native checkpoint's
16-object bucket width is different: native inference can use multiple buckets.
The hosted notebook is an integration example, not a measured comparison with
the native implementation. See the [segmentation guide](https://dev.meta.ai/docs/sam/segmenting)
and [pricing](https://dev.meta.ai/docs/pricing-rate-limits) before making requests.

## Validation

Run the deterministic OpenCV and predictor-contract tests without downloading
a checkpoint:

```bash
python -m unittest discover -s tests -p "test_sam3_video_tracking.py" -v
python -m py_compile sam3_video_tracking.py
```

These tests create small temporary videos, exercise the real renderer with a
fake predictor, verify session lifecycle requests, preserve a synthetic audio
stream when FFmpeg is available, keep the full video when audio ends early,
cover the pinned upstream session regression, and decode the result. They do
not measure SAM checkpoint accuracy or GPU performance; those require a
compatible CUDA system and the gated model.

The hosted client has separate offline tests using mocked HTTP responses and a
published parser fixture. With `requirements-api.txt` installed, run:

```bash
python -m unittest discover -s tests -p "test_meta_sam31_video_api.py" -v
```

We also checked the official SAM 3.1 checkpoint on short clips with the
prompts `cat` and `person`. The comparison used the same math attention
fallback on both PyTorch versions. We reduced the grounding batch size to
one for the frame comparisons and used CUDA managed memory for the longer
tests on an 11 GB card. These were test settings. The companion keeps
Meta’s default batch size. The hosted API was tested offline. These
checks cover compatibility and output handling. They do not measure
accuracy or throughput.

## Important Limitations

- Stateful tracking mitigates drift and identity loss; it does not guarantee
  perfect recovery after occlusion or in crowded, visually similar scenes.
- The presence score and confidence threshold reduce false positives but still
  require validation on the deployment domain.
- One text string represents one phrase. Use separate sessions for unrelated
  concepts rather than a comma-separated pseudo-list.
- SAM 3.1's accuracy changes are benchmark-dependent. Its main release benefit
  is substantially better multi-object inference efficiency through Object
  Multiplex, not a universal accuracy increase.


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
