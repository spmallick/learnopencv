# [Ultralytics VLM vs YOLOE: Zero-Shot Detection Tested on Indian Roads](https://learnopencv.com/ultralytics-vlm-vs-yoloe-indian-roads/)

[<img src="https://learnopencv.com/wp-content/uploads/2026/12/vlm-yoloe-featured-vlm-vs-yoloe-f52790a6e546.png" alt="Ultralytics VLM versus YOLOE editorial illustration; not a model prediction." width="800">](https://learnopencv.com/ultralytics-vlm-vs-yoloe-indian-roads/)

[<img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200">](https://github.com/spmallick/learnopencv/releases/download/vlm-yoloe-indian-roads-2026.12.06/Ultralytics-VLM-vs-YOLOE-Indian-Roads.zip)

Authors: **Minakshi Das** and **Dr. Satya Mallick**.

This notebook accompanies the [LearnOpenCV comparison article](https://learnopencv.com/ultralytics-vlm-vs-yoloe-indian-roads/). It is a maintained copy of the [public Colab notebook shared by LearnOpenCV](https://colab.research.google.com/drive/1oUqn107LGfU2NIpRvbC66xCmaL12ZOa2?usp=sharing), following the original experiment supplied and reviewed by Minakshi Das.

The original flow is retained: three scene folders, the same class descriptions, two frames per video, shared 1,280-pixel JPEG preparation, hosted VLM1 2B and 4B, local YOLOE-26l, three-model grids, tables and a results ZIP. The original public notebook has no saved outputs or study images. This package does not redistribute the original study's 29 licensed Envato inputs, source video, annotation grids or recorded results. Runs on your files produce new results.

The [earlier LearnOpenCV video](https://www.youtube.com/watch?v=4tUoJJ7JEok) describes one traffic frame as 21 detected riders. Its saved VLM1 4B output contains **21 predicted rider boxes**; Minakshi's manual review classified **13 as rider regions, six as pedestrians and two as unclear**. The article uses that distinction. Prediction totals are not accuracy scores, and the separate three-image examples below are not part of the original study.

The Download Code button uses the existing verified standalone snapshot at commit `e0f82f00a77d844df5e3189fc8c28eb34a97a4d0`, with SHA-256 `4ae5497e6109a16e5df9f1b4283ce6d8ed4e066c58da88b531fe16fc47fb2c37`. The ZIP preserves the earlier setup. Use the current [notebook](ultralytics_vlm_vs_yoloe.ipynb) and [requirements](requirements.txt) in this repository for the updated installation. The supplied examples are unchanged. No original Envato media is included in that download.

## Install and open

Use **Python 3.11 or newer** in a fresh environment. Pillow 13 requires Python 3.11 and fixes a [critical issue in older image decoders](https://github.com/advisories/GHSA-5x8w-8jj5-q52h). The Python 3.10 compatibility path still uses Pillow 12.3 and filelock 4.1, which have known vulnerabilities. Use trusted inputs only. Pillow 13.0.0 also has an [open ImageMath advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).

Install Git before running the setup. The notebook uses IPython for display and installs the [Ultralytics CLIP tokenizer](https://github.com/ultralytics/CLIP/tree/f9e0179f6b99fc3e7fa4914e008b5ddb62c8c5f9) at a fixed revision for YOLOE. A GPU Colab runtime is recommended for the full comparison. You can also run YOLOE locally on CPU. VLM runs through Ultralytics Platform, so a local GPU is not used for its API inference.

```shell
python -m pip install -r requirements.txt
```

Open `ultralytics_vlm_vs_yoloe.ipynb` in Colab or Jupyter and run the cells in order. In local Jupyter, use this project folder as the notebook's working directory so the bundled sample can be found. The notebook can also fetch the exact credited sample from its pinned public source.

The requirements pin Ultralytics 8.4.228, the version used for this maintained companion's validation. The original cleared notebook did not record the video run's package version. YOLOE weights and its text encoder download from the official Ultralytics assets repository on first use; they are not distributed in this package.

Use your own Ultralytics Platform key. The notebook reads `ULTRALYTICS_API_KEY` from the environment or asks with a hidden `getpass` prompt. Never save a key in a notebook cell, output, commit, screenshot or shared command history. Check current Platform pricing, account access and prediction limits before running a batch.

## Quick test

Run the install, settings, key and Quick test cells. This sends one VLM1 4B request on the supplied Christmas-display photograph with the classes `snowman`, `Santa Claus`, and `reindeer`. The photograph is by Satya Mallick and is included with its credit. It is a separate smoke-test input, not an Indian-street/PPE study image. The prepared JPEG and exact successful response are retained in a new temporary folder.

## Full comparison on your files

Create the following structure and compress it as `scenes.zip`:

```text
scenes.zip
├── ppe/
│   └── your-photo-or-video
├── road/
│   └── your-photo-or-video
└── desi/
    └── your-photo-or-video
```

Upload the ZIP through Colab's Files panel and wait for completion. Alternatively set `SCENES_ZIP` in the settings cell to an explicit local path, or set `USE_DRIVE=True` to mount Google Drive. Use roughly 400 MB or less and prefer 720p/1080p videos. Each run gets a new working directory, so it does not erase the previous run.

The class descriptions match the original notebook:

| Scene | Ordered classes |
| --- | --- |
| `ppe` | `hard hat`, `high-vis vest`, `person without a hard hat` |
| `road` | `motorcycle rider`, `helmet`, `rider without a helmet` |
| `desi` | `auto-rickshaw`, `cow`, `street food cart` |

Two frames are selected per video, at 30% and 70% of its reported frame count. Photographs and extracted frames are reduced proportionally when needed to a maximum side of 1,280 pixels and encoded as JPEG at quality 92. The same prepared file is sent to both VLM sizes and passed to local YOLOE. Its SHA-256 is checked before each prediction and before export. This common source does not guarantee identical internal preprocessing: YOLOE's network input is explicitly `imgsz=640`, while hosted VLM preprocessing is controlled by the service.

YOLOE uses `yoloe-26l-seg.pt` with confidence 0.25. A load failure does not silently substitute the smaller 26s checkpoint. The chosen checkpoint hash, device, GPU name where applicable, confidence, image size and library versions are recorded. One warm-up per scene and class setup are excluded from each local timed prediction. CUDA synchronization and GPU metadata use the active predictor’s device. The outer model wrapper can remain on the CPU while prediction runs on CUDA.

The classes are supplied to the VLM API as repeated multipart fields. This follows the documented interface without relying on serialized-list handling. The current API also accepts other documented list representations; the original notebook's blanket warning against JSON-list fields has been corrected.

## Three supplied qualitative examples

[examples/qualitative](examples/qualitative/README.md) contains one newly licensed photograph per scene group in a single `scenes.zip`: Himeji construction workers in Japan, Jaipur motorcycle traffic, and an Aronda rickshaw/cattle scene at night. They are new qualitative inputs, not the original 29 video-study images. The matching `results.zip` contains nine successful prediction records and 32 returned boxes from an actual Colab T4 run, with exact prepared JPEGs, raw responses, grids, tables, provenance and complete per-file credits. These are qualitative examples without reviewed ground truth or an accuracy claim. Upload `scenes.zip` through the existing notebook workflow to make a new run. Preserve the [complete credits](examples/qualitative/IMAGE_CREDITS.md), including CC BY-SA 4.0 on the Jaipur and Aronda adapted figures.

## Read the outputs

The output ZIP contains `out/` and the exact shared JPEGs in `prep/`:

- `grid_<scene>_<index>.jpg`: one prepared image with each model's returned boxes.
- `results.csv`: per-image status, returned counts, client time and separate VLM server inference time.
- `statuses.csv`: successful, failed and unrun image counts.
- `summary.csv`: timing and returned-box aggregates from successful predictions only.
- `raw_*.json`: successful VLM response bytes or clearly identified serialized YOLOE predictions.
- `error_*.txt`: redacted HTTP error responses when applicable.
- `run-manifest.json`: source/upload/raw hashes, exact class lists, preprocessing, model settings and environment.

A successful empty list is zero detections. HTTP, parsing and local-model errors remain errors; their counts and times are blank. Account/access/rate-limit failures stop later API calls without relabeling unrun cases as zero. Requests are not retried automatically.

VLM `time_s` includes the complete API round trip and network travel. YOLOE `time_s` measures local `predict` wall time, with warm-up excluded. VLM server-reported inference is a separate field. These measurements use different hardware and include different stages; they are not an equal-hardware speed benchmark. Returned counts alone are not accuracy, precision or recall. Review every box and retain the creators' credits before publishing your results.

## Validation

```shell
python -m unittest discover -s tests -v
```

Eleven offline tests exercise the actual notebook code: original defaults and syntax, exact historical HTTP-fixture identities, repeated class fields, raw-response preservation, key redaction/no retry, valid/invalid/empty boxes, ZIP path and symlink protection, shared JPEG preparation/source immutability, changed-byte rejection, error/unrun distinction, grids, tables and ZIP export. A mock-runtime regression executes the actual YOLOE cell with a CPU outer model and CUDA predictor to check GPU metadata and both synchronization calls.

The HTTP fixtures are saved VLM responses from a separate December 2, 2026 Christmas test on Satya Mallick's photo. They test request/response handling and are explicitly not fresh API calls or the 29-image study. A separate local CPU smoke test exercised the maintained YOLOE cell using the bundled photo, the explicit 26l checkpoint and current recorded settings. Its results and timing are not a Colab T4 run or a repeat of the video study. Full live API execution requires your own key.

A separate three-image run of this maintained notebook completed on Colab’s Tesla T4 (`cuda:0`) with Python 3.13.16, Ultralytics 8.4.228, PyTorch 2.14.1+cu130 and OpenCV 4.14.0. All nine model/image records succeeded. The saved evidence and runtime/source identities are in [examples/qualitative/results.zip](examples/qualitative/results.zip). The downloaded executed notebook’s first 23 source cells matched this public notebook; its private diagnostic cell is not redistributed. After correcting the active-device lookup, only YOLOE was rerun with CUDA synchronization. All 32 returned boxes matched the first run, while the six original hosted VLM responses were retained byte-for-byte without repeat API calls. This validates execution and saved provenance on the three new inputs; it does not reproduce the original 29-image study or establish a general accuracy/speed ranking.

The original notebook is preserved unchanged in the local editorial archive. [Source provenance](sources/original-notebook-provenance.json) records its canonical link, timestamps and SHA-256. The refactor preserves its 23-cell structure and corrects extraction, error handling, settings and timing/provenance reporting. API access and hosted implementations can change; retain your raw records with any findings.

## Files and credits

```text
Ultralytics-VLM-vs-YOLOE-Indian-Roads/
├── .gitignore
├── README.md
├── IMAGE_CREDITS.md
├── requirements.txt
├── prompts.json
├── ultralytics_vlm_vs_yoloe.ipynb
├── examples/
│   └── qualitative/
│       ├── README.md
│       ├── IMAGE_CREDITS.md
│       ├── source-ledger.json
│       ├── scenes.zip
│       └── results.zip
├── sample/
│   └── christmas-display.png
├── sources/
│   └── original-notebook-provenance.json
└── tests/
    ├── test_notebook.py
    └── fixtures/
        ├── input.upload.jpg
        ├── provenance.json
        ├── vlm-2b.response.json
        └── vlm-4b.response.json
```

The sample and HTTP-fixture image retain their complete credit in [IMAGE_CREDITS.md](IMAGE_CREDITS.md). Uploading your own images does not transfer their rights to this project. Keep each source, creator, applicable license or supplied permission, and modification statement with figures derived from your inputs.

References: [Ultralytics annotation API](https://docs.ultralytics.com/platform/api/#run-an-annotation-model), [VLM1 annotation workflow](https://docs.ultralytics.com/platform/data/annotation/#ultralytics-vlm1), and [YOLOE documentation](https://docs.ultralytics.com/models/yoloe/).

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
