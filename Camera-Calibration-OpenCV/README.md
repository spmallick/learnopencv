# [How One Photo Doubled Our OpenCV Camera Calibration Error](https://learnopencv.com/camera-calibration-reprojection-error/)

Minakshi Das and Satya Mallick, LearnOpenCV • [Watch the video](https://www.youtube.com/watch?v=6xWM1ZvbR-4)

We found a complete checkerboard in 40 of the 46 photos. One of them accounted for 75.28% of the squared reprojection error. The original JPEGs contain a useful clue. This example shows how we found it and how two lens models performed on 154 more views.

[![A ceiling light curves in the GoPro photo and appears straight in the corrected view.](https://learnopencv.com/wp-content/uploads/2026/12/camera-calibration-reprojection-error-gopro-camera-calibration-opencv.jpg)](https://learnopencv.com/camera-calibration-reprojection-error/)

Photo by Yuqi Han, Qi Cai and Yuanxin Wu, [Zenodo](https://doi.org/10.5281/zenodo.16728769), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Minakshi Das and LearnOpenCV cropped and paired the original and corrected views, adding labels and guides.

<a href="https://github.com/spmallick/learnopencv/releases/download/camera-calibration-reprojection-error-2026.12.30/Camera-Calibration-OpenCV.zip">
  <img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download code and 46 calibration photos" width="200" />
</a>

[Download the code, notebook and 46 full-resolution photos](https://github.com/spmallick/learnopencv/releases/download/camera-calibration-reprojection-error-2026.12.30/Camera-Calibration-OpenCV.zip) (about 307 MB) · [SHA-256 checksum](https://github.com/spmallick/learnopencv/releases/download/camera-calibration-reprojection-error-2026.12.30/Camera-Calibration-OpenCV.zip.sha256)

## Run the example

Use Python 3.11 or newer in a fresh virtual environment. We tested the package on macOS with Python 3.14.3, OpenCV 5.0.0 (wheel 5.0.0.93), NumPy 2.6.0 and Matplotlib 3.11.2. Unzip the download above and run these commands in the directory containing the extracted project folder.

```sh
cd Camera-Calibration-OpenCV
python -m pip install -r requirements.txt
python run.py
```

If you cloned the repository or downloaded GitHub’s automatic source archive, run `python fetch_photos.py` inside `Camera-Calibration-OpenCV` before `python run.py`. This downloads the release and checks each photo against the manifest. If you already have the ZIP, you can use `python fetch_photos.py --archive /path/to/Camera-Calibration-OpenCV.zip`. The linked standalone ZIP already has all 46 photos.

After installation, the standalone example works offline on a CPU. It verifies each of the 46 files, finds the corners and fits the camera. It then checks the models against measured corners from 154 additional photos. For a faster second run, `python run.py --cached` uses saved detections for both groups and still fits all three models from scratch.

To choose a different output folder, run `python run.py --output-dir my-results`. Each run replaces its own output files there.

To work through the example interactively, install JupyterLab in the same environment with `python -m pip install jupyterlab`, then start `python -m jupyterlab camera_calibration_opencv.ipynb` here. Choose the kernel for this environment. Run the cells in order. The last section has a helper for trying your own board and photos.

## What to check

The fixed camera looks at a movable target with 27 × 20 inner corners. We use one board square as the unit of length. All errors below are in full-resolution pixels at 5184 × 3888. Small numerical differences across systems are normal.

| Fit | Views | Fit RMS | Median RMS on 154 other views | Pooled RMS on those views |
|---|---:|---:|---:|---:|
| Standard, all complete boards | 40 | 2.843 | 1.318 | 4.318 |
| Standard, matching setting | 39 | 1.392 | 1.227 | 4.504 |
| Rational, matching setting | 39 | 0.305 | 0.297 | 0.325 |

The 46 calibration photos are listed in `data/image_list.txt`. Detection missed photos 6, 51, 61, 111, 136 and 146. Image 1 had the largest per-view RMS in the original fit, about 15.6 pixels. It alone reported `20MP_L` in the Wide folder. The other 216 reported `20MP_W`. For comparison, we recorded settings from 13 files in the two Linear folders in `reference/linear-settings.csv`. You can also check the original files with ExifTool using `exiftool -FileName -GoPro:PhotoResolution data/GoPro/*.JPG`.

For each of the 171 other photos we ran the same detector. It found 154 complete boards. We fixed each camera model, estimated a new pose on 270 alternating intersections and scored the other 270. The rational model improved on the 39-view standard fit on all 154 scored photos. A few large misses affect the pooled standard score. These observations come from one setup and do not measure physical distance accuracy.

The folder `output` contains

- `summary.json` with model scores and library versions
- `calibration_errors.csv` and `test_results.csv` with a row for each complete board
- `camera.npz` with the two 39-view calibrations, stored as `K`, `dist`, `K_rational`, `dist_rational` and `size` (width, height)
- `undistorted.jpg`, photo 144 corrected using the 39-view standard fit and alpha set to zero
- `held-out-errors.png`, a paired log-scale plot
- `corner-coverage.png`, a plot of the 39 calibration views with the most distant test board corners overlaid
- `coverage.csv`, the same test scores with each board’s farthest detected radius from (2592, 1944)
- `CREDITS.md` with the photo licence and processing details

Run `python -m unittest -v test_calibration` to check the example. `calibration.py` implements detection, fitting and evaluation. `run.py` writes the results and `plot_errors.py` draws the paired chart. In `coverage_plot.py` we look at the four photos that reached beyond the farthest calibration corner. They accounted for 92.09% of the 39-view standard model’s squared error on the 154 test photos. This is an observation we made after scoring. All views remain in the comparison. `reference/per_photo_error.csv` gives the rounded values from the original demonstration.

## Optional run on all 217 source photos

To repeat detection on the 171 additional images too, retrieve `dataset_v1.zip` from [the original dataset](https://doi.org/10.5281/zenodo.16728769). This archive is large. You only need the 217 untouched JPEGs in the fixed-camera Wide directory. Point the following command at your extracted directory. Keep the quotes around the path.

```sh
python run.py --source-dir "/path/to/dataset/fixed_camera_multi_pattern_poses/Gopro wide" --output-dir full-run
```

This checks every original JPEG against the SHA-256 digests in `data/manifest.csv` and recomputes the detections. The manifest records the split, the GoPro setting and which boards were found. The compact `data/detected_corners.npz` stores the original measured corner positions for the 40 fit views and 154 test views. Every run estimates the camera parameters from the points.

## Files in the standalone download

```text
Camera-Calibration-OpenCV/
├── .gitignore
├── CREDITS.md
├── README.md
├── calibration.py
├── camera_calibration_opencv.ipynb
├── coverage_plot.py
├── data/
│   ├── GoPro/                 (46 original JPEGs named in image_list.txt)
│   ├── detected_corners.npz
│   ├── image_list.txt
│   └── manifest.csv
├── fetch_photos.py
├── plot_errors.py
├── reference/
│   ├── linear-settings.csv
│   └── per_photo_error.csv
├── requirements.txt
├── run.py
└── test_calibration.py
```

## Photo and data credits

Yuqi Han, Qi Cai and Yuanxin Wu, [Camera Calibration Dataset with Two Scenarios, v1](https://doi.org/10.5281/zenodo.16728769), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 46 examples in `data/GoPro` are unchanged originals. LearnOpenCV measured and plotted points, added overlays and resampled the corrected example. See [CREDITS.md](CREDITS.md) for details.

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
