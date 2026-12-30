# Ultralytics VLM1 4B: Six Christmas Object Detection Tests

[![AI-generated editorial illustration for six Christmas detection tests](https://learnopencv.com/wp-content/uploads/2026/12/vlm1-4b-featured-vlm1-christmas.png)](https://learnopencv.com/ultralytics-vlm1-4b-christmas-object-detection/)

AI-generated editorial illustration created for LearnOpenCV using OpenAI image generation on December 4, 2026. Illustrative artwork; not a VLM1 inference input or model result. The displayed thumbnail was resized for publication; the original is retained in `assets/featured-vlm1-christmas.png`. Generation prompt and original file identity: [featured illustration provenance](sources/featured-illustration-generation.json).

Code and saved results for the LearnOpenCV article [Ultralytics VLM1 4B: Six Christmas Object Detection Tests](https://learnopencv.com/ultralytics-vlm1-4b-christmas-object-detection/). The article tests **VLM1 4B only** in six sections: simple detection, the same object in different forms, spatial relationships, odd one out, contextual judgment, and purpose and use. The article contains 20 illustrated requests on 11 source images. The complete companion preserves **49 saved requests on 13 credited inputs**, including successful empty responses and prompts that did not make an article figure.

<a href="https://github.com/spmallick/learnopencv/releases/download/vlm1-christmas-4b-2026.12.04/Ultralytics-VLM1-Christmas-Detection.zip">
  <img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200" />
</a>

The [versioned standalone ZIP](https://github.com/spmallick/learnopencv/releases/download/vlm1-christmas-4b-2026.12.04/Ultralytics-VLM1-Christmas-Detection.zip) contains this one project folder. Verify it with the [SHA-256 checksum](https://github.com/spmallick/learnopencv/releases/download/vlm1-christmas-4b-2026.12.04/Ultralytics-VLM1-Christmas-Detection.zip.sha256). The release is built from a tested Git commit; the archive excludes other LearnOpenCV projects.

## Install

Use **Python 3.11 or newer** in a fresh environment. Pillow 13 requires Python 3.11 and fixes a [critical issue in older image decoders](https://github.com/advisories/GHSA-5x8w-8jj5-q52h). The Python 3.10 compatibility path still uses Pillow 12.3, which has known vulnerabilities. Use trusted inputs only. Pillow 13.0.0 also has an [open ImageMath advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).

The standalone ZIP above contains the original requirements. Use the [current requirements](https://github.com/spmallick/learnopencv/blob/master/Ultralytics-VLM1-Christmas-Detection/code/requirements.txt) from the repository for the updated installation.

These scripts call the hosted Ultralytics Platform API; they do not download model weights or need a local GPU. OpenCV is not a dependency of this companion.

```shell
python -m pip install -r code/requirements.txt
```

Set `ULTRALYTICS_API_KEY` through your shell or secret manager before live inference. Obtain it from your own [Ultralytics Platform account](https://platform.ultralytics.com/). Keep credentials out of source files, notebooks, screenshots, shared command history, and commits. Check current Platform pricing and access before running a batch.

## Run one request

Commands below assume this project folder as the working directory:

```shell
python code/vlm1_detect.py \
  --image images/satya-christmas-display.png \
  --classes "snowman" "Santa Claus" "reindeer" \
  --output-dir results/runs
```

The default and only supported model in this companion is `vlm-4b`. Descriptions with spaces are separate quoted arguments. Try a vague request directly, without silently replacing it with an explicit object category:

```shell
python code/vlm1_detect.py \
  --image images/ai-mixed-sweaters.png \
  --classes "Who is best dressed for Christmas?" \
  --output-dir results/runs
```

Each run creates a unique directory containing `input.upload.jpg`, the exact raw `vlm-4b.response.json`, request metadata in `vlm-4b.run.json`, and an overlay in `vlm-4b.annotated.jpg`. The script preserves the source file. An API error is not an empty detection result, and requests are not retried automatically.

EXIF orientation is normalized in memory. By default, the longest uploaded side is at most 2,048 pixels; smaller inputs are not enlarged. The upload is RGB JPEG at quality 95. Use `--max-side 0` to retain full oriented dimensions, subject to the service's payload limits. Source and exact upload hashes, preparation dimensions, ordered classes, model ID, UTC date, and full client request duration are recorded. The duration includes network and service work, rather than measuring local inference speed.

The output is a list of labeled bounding boxes, including when the class text is phrased as a question. It is not a written answer or an explanation. Responses are checked against the requested class names, image dimensions and valid pixel-coordinate bounds before an overlay is drawn. No Python rule selects an answer by position, clothing, or appearance. VLM1 responses do not contain confidence scores, and this endpoint does not accept `conf`, `iou` or `imgsz` controls.

## Repeat the plans

Review planned requests without sending images or using a key:

```shell
python code/vlm1_batch.py --dry-run
python code/vlm1_batch.py --plan code/vague-prompts-all-plan.json --dry-run
```

The default `case-plan.json` follows the article's 20 illustrated requests. Run it with:

```shell
python code/vlm1_batch.py --output-dir results/runs
```

Use `--only CASE_ID` to run selected cases, or `--plan` to choose another plan. Request starts are spaced by at least 3.2 seconds. The driver stops on account, access or rate-limit errors and preserves completed attempts; it does not relabel an error or unrun case as zero detections.

The supplemental plans preserve the four-by-four snowman-form matrix, generic oddity requests, seven exact-question/description pairs, and an explicit broken-ornament control. Each vague question and corresponding class description was sent as a separate request. The control checks the same broken-ornament upload with the explicit class `broken Christmas ornament`.

## Inspect and rebuild the saved evidence offline

No API key or network request is needed for these commands:

```shell
python code/validate_evidence.py --output-json output/evidence-validation.json
python code/render_article.py
python code/summarize_snowman_forms.py \
  --plan code/snowman-forms-plan.json \
  --summary results/selected-4b/all-summary.json \
  --output-dir output/snowman-forms
python code/summarize_vague_prompts.py \
  --summary results/selected-4b/all-summary.json \
  --output-dir output/vague-prompts
```

`validate_evidence.py` verifies every source, raw response, exact upload and metadata hash, then checks each case's source binding, classes, shape and returned count. It validates integrity, not detection accuracy. `render_article.py` rebuilds all 20 article figures in `output/article-figures/` from saved responses, in `article-cases.json` order. Run it from any working directory using its absolute script path; default paths resolve from the script. Custom figure output directories must remain inside this project so the output manifest is portable. Fonts can affect rendered text across operating systems; the raw boxes and exact uploaded bytes remain available independently.

The low-level renderer can select any retained case:

```shell
python code/build_comparison_figures.py \
  --summary results/selected-4b/all-summary.json \
  --only vague-best-dressed-question \
  --output-dir output/selected-figure
```

Source images and saved evidence are never overwritten. Raw overlays are regenerated rather than duplicated in the saved-evidence folders. The original responses and run metadata remain byte-exact, even when their historical overlay path is not distributed.

## What the examples show

The intended snow-built figure, printed cup character, and actual inflatable can be selected with their corresponding descriptions. However, `inflatable snowman` also returns all four illuminated frame decorations. A descriptive label does not establish physical construction.

The oddity descriptions select the black-top-hat snowman, the visibly unlit bulbs, and the middle sweater. `Who is best dressed for Christmas?` selects the middle wearer's festive sweater/torso, while both `Who looks ready for a Christmas party?` and its description return all five people. The model's output does not tell us why it made a subjective selection.

`Which decoration needs replacing?` and its description return no boxes on the broken-bauble photograph, while the matched explicit `broken Christmas ornament` control returns one. These examples are a small prompt study, not a general accuracy or latency benchmark. The generated sweater group and bulb strand are controlled inputs, not evidence of performance on a deployment's photographs.

### Selected actual results

![Four illuminated snowman decorations stand on gravel outside a home. Three wear red Santa-style hats and the rightmost wears a tall black top hat; their bodies show a lattice structure and visible support bases. Actual detections for requested classes 'inflatable snowman'. VLM1 4B returned 4 detections.](examples/forms-lighted-inflatable.jpg)

Actual VLM1 4B results for the requested classes 'inflatable snowman'. VLM1 4B returned 4 detections.

Photo: Satya Mallick. Provided by the photographer for this tutorial. Modified by LearnOpenCV: orientation normalized where needed, re-encoded, resized without cropping, with actual model predictions and labels added.

![Five adults stand in a row. From the viewer’s left: mustard cable-knit, grey turtleneck, a red-and-green Christmas sweater with reindeer and trees, navy-and-white stripes, and camel argyle. Only the middle person wears Christmas motifs. Actual detections for requested classes 'Who is best dressed for Christmas?'. VLM1 4B returned 1 detection.](examples/vague-best-dressed-question.jpg)

Actual VLM1 4B results for the requested classes 'Who is best dressed for Christmas?'. VLM1 4B returned 1 detection.

AI-generated input created for LearnOpenCV using OpenAI image generation on December 2, 2026. Modified by LearnOpenCV: orientation normalized where needed, re-encoded, resized without cropping, with actual model predictions and labels added.

![A hand holds a white cup printed with a smiling snowman wearing a red hat and green scarf against a blue snowflake background, with a leafy plant behind it. Actual detections for requested classes 'What could I drink hot chocolate from?'. VLM1 4B returned 1 detection.](examples/vague-hot-chocolate-question.jpg)

Actual VLM1 4B results for the requested classes 'What could I drink hot chocolate from?'. VLM1 4B returned 1 detection.

Photo: Satya Mallick. Provided by the photographer for this tutorial. Modified by LearnOpenCV: orientation normalized where needed, re-encoded, resized to 1536 × 2048 before inference and resized without cropping, with actual model predictions and labels added.

## Offline checks

```shell
python -m unittest discover -s tests -v
```

The tests exercise the real entry points with mocked HTTP responses: exact upload/raw preservation, source immutability, empty output, invalid boxes and class/shape mismatches, EXIF handling, credential redaction, no automatic retry, rate-limit stopping, distinction between zero/error/unrun cases, safe plan paths, and invocation from an unrelated working directory. Separate saved-evidence tests verify all retained responses and reject a tampered upload.

Live inference was performed through Ultralytics Platform on December 2 and 4, 2026. Full request dates are retained in each record. Hosted implementations can change while retaining the same model ID; new runs need not reproduce earlier selections.

## Files

```text
Ultralytics-VLM1-Christmas-Detection/
├── README.md
├── .gitignore
├── IMAGE_CREDITS.md
├── article-cases.json
├── assets/             # Separate editorial illustration
├── code/               # Runners, plans, offline renderer and validators
├── examples/           # Three actual-result figures with derivative manifest
├── images/             # Thirteen unchanged inference inputs
├── results/
│   ├── evidence-index.json
│   └── selected-4b/    # Raw responses, metadata, uploads and summaries
├── sources/            # Credits, source identities and license/generation evidence
└── tests/              # Offline runner and evidence regression checks
```

The 13 inference inputs comprise seven photographs supplied by Satya Mallick, four credited stock photographs, and two disclosed generated scenes. The featured illustration is a separate generated asset. [IMAGE_CREDITS.md](IMAGE_CREDITS.md) and [the source ledger](sources/image-sources.json) retain each creator, canonical source where public, license or supplied permission, retrieval date, file identity, and modifications. Keep complete attribution when publishing or reposting a result. This companion does not relicense third-party photographs.

API reference: [Run an annotation model](https://docs.ultralytics.com/platform/api/#run-an-annotation-model), [Ultralytics VLM1 annotation](https://docs.ultralytics.com/platform/data/annotation/#ultralytics-vlm1).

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
