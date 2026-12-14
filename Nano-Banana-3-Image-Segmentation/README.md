# [Image Segmentation with Nano Banana 3](https://learnopencv.com/nano-banana-3-image-segmentation/)

[![Nano Banana 3 bicycle silhouette for the image segmentation tutorial](assets/featured.jpg)](https://learnopencv.com/nano-banana-3-image-segmentation/)

Cover based on a [photograph by Robert Bye](https://unsplash.com/photos/gray-fixie-bike-leaning-on-black-wall-tG36rvCeqng), [Unsplash License](https://unsplash.com/license). LearnOpenCV cropped and recolored the thresholded bicycle cutout and added the title. See [image credits](CREDITS.md) for the input and output licences.

<a href="https://github.com/spmallick/learnopencv/releases/download/nano-banana-3-segmentation-2026.12.14/Nano-Banana-3-Image-Segmentation.zip">
  <img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200" />
</a>

Download the [standalone project ZIP](https://github.com/spmallick/learnopencv/releases/download/nano-banana-3-segmentation-2026.12.14/Nano-Banana-3-Image-Segmentation.zip) and its [SHA-256 checksum](https://github.com/spmallick/learnopencv/releases/download/nano-banana-3-segmentation-2026.12.14/Nano-Banana-3-Image-Segmentation.zip.sha256). After extracting the ZIP, open a terminal in the Nano-Banana-3-Image-Segmentation folder.

Start with **segmentation.ipynb** and keep the whole extracted directory together. Run All verifies the saved files, measures the masks, writes annotation candidates and recreates twelve figures plus the cover. The default path makes no Gemini requests and requires no credentials. You do not need a GPU.

## Run locally

Use a fresh Python 3.12 environment to avoid mixing OpenCV wheels. From the extracted folder on macOS or Linux, run this once.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab segmentation.ipynb
```

On Windows, create the environment with `py -3.12 -m venv .venv` and use `.venv\Scripts\python.exe` for the two Python module commands above. The reference machine used Python 3.12.3 on macOS arm64, OpenCV 5.0.0, NumPy 2.3.5 and pycocotools 2.0.11. The requirements pin the numerical packages. Notebook output folders start with `results-` and are deliberately unique.

For Google Colab (optional, not tested on a hosted runtime), upload segmentation.ipynb and have the original code ZIP handy. The first cell asks for the ZIP if the modules are missing. Use the code ZIP with the single Nano-Banana-3-Image-Segmentation folder. Colab uses its own numerical libraries. Use the pinned local environment if a codec or version changes a pixel-level result. Colab was not part of the local verification.

## Command line

These commands use the bundled maps. Each output path should be unused.

```bash
python study.py --out study-results
python annotate.py referring --out bag-results
python annotate.py bicycle --threshold 64 --out alpha64
python annotate.py hair --threshold 128 --out portrait
python -m unittest discover -s tests -v
```

The study writes measurements.json, people-road-ids.png, people-road.json and figures/. The combined people and road map is an illustrative partial panoptic map. Zero means void, one means road and higher IDs indicate candidate people. The test suite uses no network.

Each task subdirectory contains the source image, ids.png, overlay.png, review.png and report.json. Decode ids.png unchanged as a single-channel 8-bit map. Its small integer values look almost black in a viewer. The RGB palette is recorded in report.json. A binary task also has a 0/255 mask.png. For RGB outputs the white review pixels are over 60 Euclidean RGB units from the nearest palette color. For alpha and grayscale outputs they have values 33 through 222. This heuristic cannot detect a confident wrong selection.

Object tasks also write coco-rle.json, including boxes in absolute [x, y, width, height] units. The script only writes coco-polygons.json and a YOLO segmentation text file if every target has a single nondegenerate contour without holes. Read polygon_audit before using either approximation. YOLO uses zero-based classes and normalized x,y coordinates. The OpenCV reconstruction check uses rounded coordinates. Other readers can differ. Class and instance IDs are local to each task. These are review candidates, not an assembled multi-image training split. Check particularly for stray pixels, very large boxes, reused colors and fragments before training.

## What happens to wisps of hair?

Section 7 of the notebook compares a thresholded portrait with the original alpha matte. For the hair command above, open portrait/hair/soft.png and portrait/hair/hard.png. Both use the same generated foreground colors on the same navy background. Only the opacity changes. Try a threshold of 64 or 192 and choose a fresh output directory. Both alpha tasks also save alpha.png, the original 8-bit opacity channel at the model’s resolution. The thresholded mask.png and ids.png are aligned to the input photograph.

The saved portrait comes from the team’s earlier Nano Banana 3 experiment. The source was resized to 866 × 1,024 and the returned cutout is 920 × 1,088. The detail in Figure 7b covers columns 0–299 and rows 585–784 of that cutout. Its coordinates apply to the saved file. Inspect any new result before choosing a crop. To request a fresh transparent cutout, set live_tasks to ["hair"] in section 12. That sends one paid request.

## Does a disconnected object keep its ID?

In the notebook, run the section on log ends and tree trunks. Four recorded API calls cover two photographs, each with and without opaque bands. The original inputs have no test marks. probes.json stores the [x, y] coordinates chosen before inference. The first ten objects per scene each have two patches. The logs scene also has 40 other objects with one patch each. The indices in shared_with are one-based object numbers, local to a scene.

Read measurements.json under wood. A 5 × 5 majority gives each patch an ID. A nonzero match earns same. A match in two different 8-connected components earns separate. A separated match with no ID collision at other sampled objects earns isolated. The score never removes the band from the prediction. The band interior excludes two boundary rows on either side. This is a point test, so unmarked objects, mask boundaries and the total object count remain unverified.

The four task names are logs, logs_split, forest and forest_split. Set live_tasks to ["logs", "logs_split"] in the optional notebook cell to submit just the woodpile pair. To repeat the tree test, use ["forest", "forest_split"]. Run All leaves the list empty by default. New generations can change the masks and ID assignments. Never compare the numerical ID between separate calls.

## Repeat a generation

The app and API are separate routes. See prompts.json for the exact strings, class order, input names and settings used for decoding. The bracketed TASK text is ordinary prompt text. The saved examples comprise 15 Gemini Images JPEG outputs, each started with the corresponding input in its own conversation, plus the team's earlier transparent bicycle and portrait PNGs, four API maps of the woodpile and forest, and the extra bag comparison. The app displayed Nano Banana 3. Retrying a prompt can change the map. The bicycle and hair prompts request a transparent cutout. The archived runs used the API’s default thinking setting. The optional client explicitly requests high thinking.

**App.** Open Gemini Images, upload the input, paste the prompt and download the full-size output. Run `python annotate.py referring --raw /path/to/download.jpg --out fresh-bag` for a new referring mask. The last notebook cell offers the same option.

**API.** Use an active paid Gemini project. Supply GEMINI_API_KEY through your environment or use the notebook's hidden prompt. The first command is a dry run. The second submits one image and prompt to Google and may incur charges. The third decodes that new PNG.

```bash
python generate.py referring
python generate.py referring --send --out live
python annotate.py referring --raw live/referring.png --out live-results
```

The optional client requests 1K PNG and high thinking through Gemini Interactions. It will not overwrite an existing response. We tested the optional notebook cell with one paid request for the bag. The returned 1,248 × 832 PNG and the request settings are in api-example/. Run All compares this saved result with the app mask offline. You can also decode it with `python annotate.py referring --raw api-example/referring.png --out saved-api`. A successful call writes a PNG and a JSON record without credentials. The app does not expose all the same settings. Do not expect byte-identical predictions.

For a different image, use an upright three-channel RGB PNG or JPEG with orientation applied to its pixels. Use the same `--input` on both commands and supply the paired `--raw` when annotating. Adapt the prompts and label definitions in a separate working copy. Keep the unmodified reference directory for verified replay. The hash check protects that edition. All paths in the code are relative to the modules except paths explicitly passed by you.

## Files and sources

- segmentation.ipynb walks through the study, including a threshold exercise and an optional live call.
- matting.py blends the returned color channels and measures the selected hair crop.
- masks.py decodes RGB, grayscale and alpha. annotate.py exports and tests label representations.
- controls.py defines both geometric examples. study.py measures them and figures.py lays out the panels.
- generate.py implements the optional REST call. prompts.json contains all task definitions.
- pairs.py and probes.json reproduce the occlusion inputs and check the paired points.
- inputs/ holds nine images. raw/ holds 21 study responses and the four new API records. api-example/ holds the separate bag PNG and JSON record from the API. checksums.json verifies those files and the prompt definitions.
- tests/ holds the offline regression suite. CREDITS.md and provenance.json document attribution and modifications. Keep both with redistributed assets.
- assets/featured.jpg is the article thumbnail.

## Project layout

```text
Nano-Banana-3-Image-Segmentation/
├── api-example/
│   ├── referring.json
│   └── referring.png
├── assets/
│   └── featured.jpg
├── inputs/
│   ├── bicycle.png
│   ├── counters.png
│   ├── forest.png
│   ├── forest_split.png
│   ├── hair.png
│   ├── jaipur.jpg
│   ├── logs.png
│   ├── logs_split.png
│   └── ring.png
├── raw/
│   ├── absent.jpg
│   ├── amodal.jpg
│   ├── bicycle.png
│   ├── binary.jpg
│   ├── binary2.jpg
│   ├── binary3.jpg
│   ├── dense.jpg
│   ├── forest.json
│   ├── forest.png
│   ├── forest_split.json
│   ├── forest_split.png
│   ├── guided.jpg
│   ├── hair.png
│   ├── instances.jpg
│   ├── logs.json
│   ├── logs.png
│   ├── logs_split.json
│   ├── logs_split.png
│   ├── parts.jpg
│   ├── reasoning.jpg
│   ├── referring.jpg
│   ├── semantic.jpg
│   ├── semantic2.jpg
│   ├── semantic3.jpg
│   └── visible.jpg
├── tests/
│   └── test_segmentation.py
├── CREDITS.md
├── README.md
├── annotate.py
├── checksums.json
├── controls.py
├── figures.py
├── generate.py
├── masks.py
├── matting.py
├── pairs.py
├── probes.json
├── prompts.json
├── provenance.json
├── requirements.txt
├── segmentation.ipynb
└── study.py
```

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
