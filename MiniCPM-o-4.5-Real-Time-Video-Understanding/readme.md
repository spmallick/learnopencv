# MiniCPM-o 4.5: Full-Duplex Real-Time Video Understanding

![MiniCPM-o 4.5: A 9B model that can see, hear, and speak at the same time](minicpm-o-4.5-banner-padded.png)

**This repository contains the notebook accompanying the LearnOpenCV blog post _MiniCPM-o 4.5: A 9B Model That Can See, Hear, and Speak at the Same Time_.**

MiniCPM-o 4.5 is a 9B omni-modal model capable of processing video and audio streams while generating speech in real time. This repository contains the notebook and supporting code used to evaluate its full-duplex streaming capabilities across a variety of real-world scenarios.

Rather than benchmarking the model, these experiments illustrate how it behaves under different prompting strategies and streaming inputs, complementing the discussion presented in the accompanying LearnOpenCV article.

---

# Experiments

The notebook includes the following streaming experiments:

### 1. Live Sports Commentary

The model continuously watches a football penalty clip and generates real-time commentary, speaking only when notable events occur.

### 2. Behavioral Narration

The model observes a retail surveillance video and describes the ongoing actions. The experiment evaluates whether prolonged behavioural patterns can be identified from visual observations alone.

### 3. Cooking Narration

The model follows a cooking video using both the visual stream and the accompanying narration, generating synchronized spoken descriptions of the preparation process.

### 4. Real-Time Question Answering

Pre-recorded questions are injected into the audio stream at specific timestamps. The model detects these questions during streaming and answers them using the visual and audio context available up to that point.

### 5. Voice Cloning

The model performs zero-shot voice cloning by conditioning speech generation on different reference voice clips.

---

# Streaming Pipeline

Across all experiments, the notebook follows the same streaming pipeline.

| Step | Function | Description |
|------|----------|-------------|
| 1 | `strip_video_audio` | Creates a silent copy of the source video that will later be combined with the model's generated speech. |
| 2 | `get_video_frame_audio_segments` | Splits the source video into one-second video frames and audio segments. |
| 3 | `build_audio_chunks_qa` | (Q&A only) Injects pre-recorded question audio into the streaming audio at specified timestamps. |
| 4 | `run_mode` | Streams video and audio chunks through MiniCPM-o 4.5 using its full-duplex interface. |
| 5 | `generate_duplex_video` | Combines the generated speech with the silent video to produce the final output. |
| 6 | `overlay_user_questions` | (Optional) Overlays injected question text onto the output video for visualization. |

The original video audio is used only as input to the model. The final rendered video contains only the model's generated speech, making it easier to evaluate the model's responses independently of the original narration.

---

# Model

| Component | Model |
|-----------|-------|
| Full-Duplex Vision, Audio and Speech | [`openbmb/MiniCPM-o-4_5`](https://huggingface.co/openbmb/MiniCPM-o-4_5) |

The notebook loads the model entirely from a local Hugging Face snapshot using offline mode.

---

# Repository Contents

```text
minicpm_o_full_duplex_video_qa.ipynb     # Main notebook containing all experiments
requirements.txt                         # Python dependencies
```

---

# Expected Assets

The `assets/` directory includes the sample media. The notebook defaults to `vid.mp4`, which has no audio track. It supplies silence for each second before adding the questions at seconds 5 and 16. For clips with audio, it keeps the original sound outside the injected questions.

```text
assets/
├── football.mp4          # Sports commentary video
├── theft.mp4             # Retail 
├── cook.mp4           # Cooking video
├── vid.mp4               # Voice cloning video
├── audio1.wav            # Voice cloning reference 1
├── audio2.wav            # Voice cloning reference 2
├── q1.m4a                # Question 1
└── q2.m4a                # Question 2
```

The two example cells write `audio1.mp4` and `output_cooking_qa.mp4` in the notebook directory.

---

# Requirements

- NVIDIA GPU with CUDA support 
- Python 3.12
- FFmpeg with both `ffmpeg` and `ffprobe` on PATH
- Conda (or virtual environment)
- Jupyter Notebook / JupyterLab

The experiments presented in the accompanying article were run in **bfloat16** on GPU.

---

# System Specs

The experiments in this repository were run on the following machine:

| Component | Spec |
|-----------|------|
| GPU | NVIDIA GeForce RTX 5090 (32 GB VRAM) |
| GPU Driver | 595.71.05 |
| CPU Cores | 24 |
| RAM | 125 GB |
| OS | Ubuntu 24.04.4 LTS |
| Kernel | 7.0.0-28-generic |
| Python | 3.10 (conda environment) |

---

# Setup

## 1. Create the environment

From the notebook directory, use a fresh Python 3.12 environment with FFmpeg and its shared libraries. The [original model instructions](https://huggingface.co/openbmb/MiniCPM-o-4_5/tree/fb09628e98b1f55d8d5b863e0eccfcdd11bff499) use an older PyTorch stack. This example runs the model on CUDA and decodes audio on the CPU. TorchAudio uses TorchCodec to read audio. Install both CPU wheels after the GPU build of PyTorch.

The commands below select CUDA 13.0 for a recent GPU with a compatible driver. Choose a [PyTorch 2.13.0 wheel](https://pytorch.org/get-started/previous-versions/#v2130) for your hardware. For the Linux GTX 1080 Ti compatibility checks we used `cu126` instead of `cu130`. Use a GPU with enough memory for the full model. The original article used 32 GB.

```bash
conda create -n minicpmo -c conda-forge python=3.12 pip ffmpeg ipykernel -y
conda activate minicpmo
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install torchaudio==2.11.1+cpu torchcodec==1.0.0+cpu --index-url https://download.pytorch.org/whl/cpu
python install_minicpmo.py
python -m pip check
python -m ipykernel install --user --name minicpmo --display-name "minicpmo"
```

The installer downloads the [minicpmo-utils 1.0.6 source distribution](https://pypi.org/project/minicpmo-utils/1.0.6/), verifies its SHA-256 digest and builds a local version in a temporary directory. The original speech decoder matches the 4.5 model assets. The helper's original dependency pins require Pillow 10.4.0 and librosa 0.9.0. The local build uses Pillow 13.0.0, librosa 0.11.0 with the original resampling algorithm, and EVA-Decord for the `decord` API. It uses FFmpeg for the audio fallback so it can run without MoviePy. The script installs the helper and `requirements.txt` together.

The notebook uses FFmpeg for all four sample clips. Keep `use_ffmpeg=True` for `theft.mp4`. That file uses AV1, which the Decord reader on the test machine could not decode.

Keep the environment isolated and use only trusted media and model files. Some dependencies still have security advisories, including Transformers 4.51.0 and Pillow 13.0.0.

## 2. Run the notebook

Start JupyterLab from this directory and select the `minicpmo` kernel.

```bash
jupyter lab minicpm_o_full_duplex_video_qa.ipynb
```

Review the model code before loading it. The download cell fetches the pinned snapshot, and the loading cell executes code from that snapshot with `trust_remote_code=True`. The first download needs network access. Inference uses the local copy.

---

# References

- [MiniCPM-o 4.5 Technical Report](https://arxiv.org/abs/2604.27393)
- [MiniCPM-o 4.5 Hugging Face](https://huggingface.co/openbmb/MiniCPM-o-4_5)
- [MiniCPM-o GitHub](https://github.com/OpenBMB/MiniCPM-o)
- [OpenCV](https://opencv.org/)

---

# AI Courses by OpenCV

Want to become an expert in AI?

Explore **AI Courses by OpenCV**:

https://opencv.org/courses/
