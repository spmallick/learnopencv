# [Nano Banana 3 for Automatic Annotation](https://learnopencv.com/nano-banana-3-automatic-annotation/)

[![Nano Banana 3 for Automatic Annotation with 36 individually colored counters](assets/featured.jpg)](https://learnopencv.com/nano-banana-3-automatic-annotation/)

LearnOpenCV drew the board of counters, overlaid the decoded Nano Banana 3 labels and added the title. See the [image credits and licences](CREDITS.md).

<a href="https://github.com/spmallick/learnopencv/releases/download/nano-banana-3-annotation-2026.12.23/Nano-Banana-3-Mask-Review.zip">
  <img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200" />
</a>

Download the [standalone project ZIP](https://github.com/spmallick/learnopencv/releases/download/nano-banana-3-annotation-2026.12.23/Nano-Banana-3-Mask-Review.zip) and its [SHA-256 checksum](https://github.com/spmallick/learnopencv/releases/download/nano-banana-3-annotation-2026.12.23/Nano-Banana-3-Mask-Review.zip.sha256).

Open **review_masks.ipynb** after extracting this entire folder. The notebook takes six source images and seven saved responses from [Part 1](https://learnopencv.com/nano-banana-3-image-segmentation/) through mask decoding, COCO export, visual review and optional corrections. It also includes a separate, opt-in path for your own photographs.

## Reproduce the article

Use Python 3.12. On macOS or Linux, open a terminal in the parent of the extracted folder.

```bash
cd Nano-Banana-3-Mask-Review
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

On Windows, the corresponding setup in PowerShell is as follows.

```powershell
Set-Location Nano-Banana-3-Mask-Review
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

Choose the Python kernel from that environment and **Run All**. Use **Restart Kernel and Run All** for a fresh run. The default workflow runs on a CPU after installation, without a Gemini key or internet connection. The optional live section stays off even if a key is present.

The reference run used Python 3.12.3 on macOS arm64, OpenCV 5.0.0, NumPy 2.3.5 and pycocotools 2.0.11. A NumPy deprecation warning can occur during COCO decoding. All mask checks compare exact pixels. Figures may render differently on other platforms. Keep the source files together and give the notebook write access to the extracted folder.

## What to expect

| Source | Category | Number of proposals |
| --- | --- | ---: |
| Jaipur | Person and bag | 13 + 1 |
| Bicycle | Bicycle | 1 |
| Portrait | Person | 1 |
| Woodpile | Log end | 59 |
| Counter board | Counter | 36 |
| Occluded ring | Ring | 1 |

You should see 112 candidate masks in six categories. The passenger’s bag overlaps three person masks by a total of 316 pixels. On the synthetic board, 26 of 36 boxes exceed twice the correct area before cleanup and zero do after keeping each largest connected region. On ten deliberately obstructed logs, keeping only that region never retains both marked points. These measurements apply to the supplied responses and decoder settings.

Each run creates a fresh `results-*` folder.

| Path inside the results folder | Contents |
| --- | --- |
| `candidates/images/` and `candidates/instances.json` | Six source images and 112 unreviewed COCO proposals. Resolve each file_name relative to the directory containing the JSON. |
| `candidates/jobs.csv` and `candidates/review.csv` | Job counts and per-instance review information, including local IDs, components, overlaps, areas and boxes. A job can produce no candidates. |
| `batch-review.html` | Standalone image and proposal reviewer. Open in a desktop browser. |
| `controls/images/` and `controls/instances.json` | Two synthetic images and 37 exact masks from the drawing instructions. IDs are retained from the batch and need not start at 1. |
| `control-errors.csv` | Per-object extra pixels, missing pixels and boxes compared with synthetic geometry. |
| `figures/` | Eight article figures and the cover, recreated from the inputs. |
| `review.html` and `measurements.json` | Optional woodpile exercise with two marked points per target and four selection methods. |
| `review-*/partial/` | Only after batch import. Source images and COCO annotations for accepted masks. |
| `review-*/partial_review/` | Only after a separate woodpile import. Selected logs and partial-instances.json use log numbers local to the exercise. |

The default run never approves a photograph. The two controls are for testing a data loader. Check for missing instances, label consistency, class coverage and permissions before training or distributing your own dataset. A partial image can lead a trainer to treat an unmarked object as background.

## Try the reviewers

1. Open **batch-review.html** from the results folder in a browser. Download the generated HTML first if your notebook server shows its source. Choose a photo and proposal, toggle **Mask**, zoom, edit with **Add** and **Erase**, or undo the latest stroke on the current selection. The box and area follow the mask. The overlap count describes the original proposal. A stroke clears approval.
2. Choose **Accept**, **Reject**, **Flag** or leave the mask pending. Save decisions before refreshing or closing the tab. The page does not reload previous sessions. The downloaded JSON holds decisions, notes, pixel toggles and a fingerprint for the Python importer.
3. Put **batch-decisions.json** next to the notebook. Set `review_file = "batch-decisions.json"` in section 7 and rerun that cell. The importer keeps accepted masks only. It checks for invalid edits and overlaps between accepted masks under the visible-pixel policy. Resolve conflicts in the still-open browser before saving again. Keep your decisions file. If no instances are accepted no partial file is written.
4. Use **review.html** separately to compare log 4 and log 5. Only the two-point selection with your edits can be accepted here. Export **decisions.json** and set `decision_file = "decisions.json"` in section 9. These decisions apply only to the marked woodpile.

The two reviewers edit existing objects. Draw missing instances in your annotation tool before calling an image complete. The COCO files store compressed RLE masks, one per instance, plus boxes in [x, y, width, height] pixels. Check your training loader’s RLE support. Keep credits and licences attached to exports.

## Use your own images

Section 8 accepts a small folder of upright RGB JPEG or PNG images. Update the names, labeling instructions and source credits. The dry run covers every image-category combination and shows which requests are cached. An all-black response produces no proposals for that job. Inspect omissions manually. A response without a usable palette or with a large aspect-ratio change stops decoding for inspection.

**Optional paid calls.** Set GEMINI_API_KEY in the environment before launching Jupyter. Keep the key out of notebook cells and outputs. Review the files, embedded metadata, prompts, current access and pricing before sending images to Google. Set an explicit request count and change `send_to_google` only for the custom run. The count limits requests, not charges. The helper uses the Gemini Interactions client settings saved with Part 1. New generations can differ from the saved app and API responses. The custom path uses one flat instance map per image and category, while the supplied batch demonstrates three output formats.

The helper refuses to send if the missing requests exceed the limit. It saves each completed PNG with request metadata, reuses matching records on a rerun and refuses stale or incomplete pairs. Choose a fresh cache when changing inputs or prompts. The cache is local and can contain sensitive information. A failed request can still incur charges.

For already saved predictions, copy the structure of batch.json into your own manifest and call `annotate(your_plan, root=your_folder)`, `export(your_batch, your_output_folder)` and `write_browser(your_batch, your_output_folder)`. The schema uses unique task names, one job per image-category pair, distinct image filenames and positive image and category IDs. Use `object` for one white-on-black target, `alpha` for a single transparent cutout or `instances` for a map of individual colors. Keep the supplied checksummed files unchanged. These examples store each mask in memory and suit small batches.

## Code and tests

- `batch.json` lists images, global categories, credits, prompts, response paths and decoding settings. `data/` and `raw/` contain source files, saved responses, points and available API records.
- `batch.py` and `palette.py` implement decoding, review metrics, COCO export and verification. `masks.py` includes the split-object work and mask encoding. `controls.py` contains the original drawing equations.
- `figures.py` renders the illustrations. `inspect_batch.py`, `reviewer.py` and the two template files implement browser review and import. `live.py` and `generate.py` contain the opt-in client.
- `checksums.json`, `CREDITS.md` and `provenance.json` cover file integrity, licences and source history.

Run `python -m unittest discover -s tests -v` from this directory. The 15 offline tests include a mocked HTTP client. No test submits images. The original model files remain unchanged.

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
