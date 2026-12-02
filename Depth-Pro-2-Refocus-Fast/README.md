# [Click to Refocus Images with Depth Pro 2 and OpenCV](https://learnopencv.com/depth-pro-2-refocus/)

[![Clicking the football and players changes the selected focus plane](https://learnopencv.com/wp-content/uploads/2026/12/depth-pro-2-football-refocus-7-1p5-dithered.gif)](https://learnopencv.com/depth-pro-2-refocus/)

<a href="https://github.com/spmallick/learnopencv/releases/download/depth-pro-2-refocus-2026.12.01/Depth-Pro-2-Refocus-Fast.zip">
  <img src="https://learnopencv.com/wp-content/uploads/2022/07/download-button-e1657285155454.png" alt="Download Code" width="200" />
</a>

The [immutable standalone release](https://github.com/spmallick/learnopencv/releases/tag/depth-pro-2-refocus-2026.12.01)
contains 46 files in one `Depth-Pro-2-Refocus-Fast/` folder, from commit
[`06af0008dcb7259be8b3b756a0d44964d25b89be`](https://github.com/spmallick/learnopencv/commit/06af0008dcb7259be8b3b756a0d44964d25b89be).
The [SHA-256 checksum file](https://github.com/spmallick/learnopencv/releases/download/depth-pro-2-refocus-2026.12.01/Depth-Pro-2-Refocus-Fast.zip.sha256)
verifies the ZIP:
`dbe4a3645da670f2f5be10c6fb4cb52a3e6a4e25a5f5e41b51a1065c6659d1c0`.

Click a subject to select its depth, then adjust the blur strength and focus
width. This companion includes Python and C++ desktop apps and a buildless
[JavaScript browser demo](web/README.md). Each uses the continuous Gaussian
renderer described in the [article](https://learnopencv.com/depth-pro-2-refocus/).
There is one rendering mode.

The desktop apps estimate depth once per photograph with **Depth Pro 2 Large
FP32 at 960 × 640**, using OpenCV 5's native DNN CPU engine. Clicking reuses that
depth map. The renderer refines depth boundaries using image colors, mixes color
in linear light, and composites near surfaces over far surfaces with an estimated
background behind foreground edges. Gaussian samples approximate continuously
varying blur; they do not divide depth into hard bands.

This simulates defocus around detail already in a photograph. It cannot restore
existing optical blur or recover the true background hidden behind an object.
Hair, transparency, reflections, and overlapping objects can still produce halos.
The fixed focal reference makes depth a relative rendering field, not calibrated
camera-to-subject distances. The AI-generated examples are illustrations, not
depth-accuracy evaluation data.

## Python setup and use

Use Python **3.10 or newer** and OpenCV **5.x**. OpenCV 4's DNN engine is not
supported. The tested Python versions of OpenCV are **5.0.0 and 5.1.0**.
After extracting the standalone package, enter its one top-level folder. All
commands below assume this folder as the working directory:

```bash
cd Depth-Pro-2-Refocus-Fast
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-setup.txt
python setup_model.py
python python/app.py
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.
The runtime dependencies are OpenCV and NumPy in `requirements.txt`. The separate
`requirements-setup.txt` includes those dependencies and pins **ONNX 1.20.1** for
reproducible graph preparation. Pillow, PyTorch, and ONNX Runtime are not required.

Setup is contained in this folder; no sibling project is needed. It downloads
the immutable community FP32 Large export, checks its SHA-256, and prepares a
static 960 × 640 graph for the tested OpenCV importer. Preparation changes GELU
grouping, tensor-sequence operations, and shape bookkeeping while retaining the
learned FP32 weights. The expected prepared graph SHA-256 is
`8a3adef7b12102b26adb1abc438af09d1a5b462060c64a052dbd3ae0a9062389`.

Source and prepared models stay in `~/.cache/opencv-depth-refocus/models/`.
Set `DEPTH_REFOCUS_CACHE` before setup to choose another cache root. Setup writes
an ignored `models/model.yml` manifest containing the prepared graph's absolute
path and input dimensions. Both apps use it. Run setup again if you move the
model cache. To reuse the exact prepared graph without downloading, use:

```bash
python setup_model.py --prepared-model /absolute/path/prepared-large-960x640.onnx
```

No weights are distributed with the package. The download is approximately
1.3 GB, and preparation also needs space for the prepared graph and temporary
files. Review the model's separate research-use restrictions in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before using the weights.

```bash
python python/app.py --focus 370 305
python python/app.py --focus 1025 425 --no-display --validate --output-dir outputs/python-face
python python/app.py --input /absolute/path/another-photo.jpg
```

Bundled inputs and the default manifest resolve from the script location, so
launching `python/app.py` by absolute path also works from another directory.
`--model` accepts the setup manifest or a prepared ONNX graph. A direct ONNX path
uses 960 × 640. The unprepared community export is unsuitable for the tested
OpenCV importer.

## C++ setup and use

Use CMake **3.16 or newer**, a **C++17** compiler, and a native OpenCV **5.x**
installation with `core`, `imgproc`, `imgcodecs`, `highgui`, and `dnn`. Native
OpenCV **5.1.0** is tested. A Python wheel does not provide the C++ headers or
CMake package. Complete the shared model setup above, then point `OpenCV_DIR`
at your native installation's CMake package:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR=/path/to/opencv5/lib/cmake/opencv5
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/depth_refocus_fast --focus 370 305
./build/depth_refocus_fast --focus 1025 425 --no-display --validate --output-dir outputs/cpp-face
```

The C++ app reads the same manifest and photo and uses the same renderer. Its
default source paths are embedded when building; `--input` and `--model` accept
explicit paths. Rebuild after moving the source folder, or supply those paths.
The C++ runtime never starts Python.

On Mac, the build also compiles a small Objective-C++ helper and links Cocoa
and UniformTypeIdentifiers. The helper completes AppKit startup before the
HighGUI event loop and supplies the native file chooser. HighGUI handles Cocoa
events without calling the normal application run loop.

## Controls and outputs

The desktop apps and browser presets start at blur strength **7** and focus
width **0.015**, a **1.5% half-width** in normalized inverse depth. Reset restores
these values and center focus. Strength in a desktop GUI is measured in preview
pixels; headless strength is measured in original-image pixels. Preview sizes
can differ between desktop and browser, so equal numbers need not produce an
identical full-resolution blur.

| Control | Action |
| --- | --- |
| Click the photograph | Select focus from the clicked depth |
| Blur slider | Change defocus strength |
| Focus width slider | Change the sharp depth interval |
| L or Open Image | Choose another photo in the Mac C++ app |
| O | Toggle the original photograph |
| D | Toggle the depth visualization |
| R | Reset focus and blur controls |
| S | Save at the original resolution |
| Q or Escape | Close the desktop application |

The Mac C++ app reads a new photo, predicts its depth, and prepares rendering
data before replacing the current photo. Canceling or a failed load keeps the
current photo. A successful replacement gets center focus and keeps the blur
sliders; any startup `--depth` override is discarded. Python and other C++
platforms choose the startup photo with `--input`.

Both command-line apps accept `--input`, `--model`, `--focus X Y`, `--strength`,
`--focus-width`, `--no-display`, `--output-dir`, and `--validate`. Focus coordinates
are pixels in the original photo. For example:

```bash
python python/app.py --focus 370 305 --strength 7 --focus-width 0.015 --no-display --validate --output-dir outputs/python-lipstick
./build/depth_refocus_fast --focus 1025 425 --strength 7 --focus-width 0.015 --no-display --validate --output-dir outputs/cpp-face
```

The desktop preview fits inside 960 × 620 without enlarging a small source.
Saving uses the original image and scales blur strength by the inverse preview
scale; it excludes the cursor and controls. For the bundled 1536 × 1024 photo,
the preview is 930 × 620. A GUI strength of 7 becomes about **11.561290 source
pixels**. Use that value headlessly to approximate the default GUI blur.
Source and preview retain the same focus and normalization bounds, but their
fixed-size edge neighborhoods can produce small differences.

Headless runs and GUI Save write exactly `refocused.png`, `depth.png`,
`depth.yml`, and `report.json`. Saving again replaces these files in the chosen
output directory. The report records the selected point, focus value, settings,
DNN forward time, and render time. Missing images and invalid controls fail with
an error. `--validate` checks output format and exact zero-blur identity.

For renderer comparisons, `--depth /path/depth.yml` bypasses inference. The
OpenCV FileStorage file must contain a positive-distance or positive-infinity
`depth` matrix matching the input image. Normal use predicts depth through
OpenCV DNN.

## Browser demo

The browser version refocuses a photograph and precomputed depth locally with
WebGL 2. It includes football, lipstick, and child/lollipop examples, image/depth
uploads, focus controls, original/depth views, and PNG saving. A Web Worker
prepares boundaries once. Visitors download no neural model or OpenCV.js.

Serve the included web folder without JavaScript dependencies:

```bash
python -m http.server 8766 --bind 127.0.0.1 --directory web
```

Open `http://127.0.0.1:8766/`. The browser needs WebGL 2 and
`EXT_color_buffer_float`. Opening `index.html` as a local file does not work.
See [web/README.md](web/README.md) for embedding, uploads, packed 16-bit depth,
the renderer API, and the browser's different nearest-seed background estimate.

## Tests and validation

With the environment active and C++ built, run:

```bash
python -m unittest discover -s python/tests -v
ctest --test-dir build --output-on-failure
python tests/compare_languages.py --cpp "$PWD/build/depth_refocus_fast" --output-dir outputs/parity
```

The Python suite includes tiny real ONNX graphs for GELU regrouping, sequence
lowering, and static-shape preparation, plus download checksum/cache tests and
a check that a failed manifest write preserves the previous working manifest.
Renderer tests cover focused detail, foreground coverage, continuous blur,
constant colors, invalid controls, and exact zero-blur identity. The CLI test
runs from an unrelated directory and checks all four exports and their settings.
The C++ regression covers the corresponding renderer behavior.

The cross-language test runs native DNN inference once in each real application
from an unrelated directory. It then uses identical exported depth for lipstick,
face, and background renders, compares dimensions and focused interiors, checks
that changing focus changes the result, and verifies exact zero-blur identity,
missing-input errors, and paths containing spaces, quotes, and Unicode. Its
explicit rendering strength is 28 pixels for continuity with the earlier
regression; application defaults are 7 and 0.015.

The optional `tests/compare_previous.py` development check needs a separate copy
of the earlier companion supplied with `--original-project`; it is not required
for this standalone package or its acceptance tests.

For browser tests, install `playwright` in a development environment, install
Google Chrome, and keep the local server above running in another terminal:

```bash
node web/tests/geometry.mjs
python web/tests/browser_smoke.py
python web/tests/export_assets.py
python web/tests/compare_renderer.py
```

These commands use only bundled assets. The exporter builds references under
ignored `outputs/qa/` without changing the preset bytes. The browser tests use a
fresh sandboxed installed Chrome session. See the web README for checks and
optional export of new presets from your own source files.

The recorded validation platform is an Apple M5 Pro Mac with 48 GiB of memory,
macOS 26.6.2, Python 3.14.3, CMake 3.29.3, and Apple Clang 21.0.0. The original
native build used official OpenCV tag `5.1.0`, commit
`e4f78fbcf1a773fbed69e14500e8b734963eb585`, CPU MLAS and Cocoa HighGUI, with
ONNX Runtime disabled. Exact release-validation results are recorded alongside
this package's release notes.

| Runtime | Validation |
| --- | --- |
| Python / OpenCV 5.0.0 | 21 tests; real native DNN; lipstick, face, background exports |
| Python / OpenCV 5.1.0 | 21 tests; real native DNN; lipstick, face, background exports |
| C++ / OpenCV 5.1.0 | Fresh Release build with strict warnings; 1 CTest; real native DNN; the same exports |
| Node 24.22.3 | Geometry and worker regressions; 1,471 exact distance-transform pixel checks |
| Chrome 158.0.8127.89 | UI smoke checks and all 7 WebGL/Python focus comparisons |

The current checks reproduced identical Python/C++ OpenCV 5.1 depth maps and a
maximum relative depth difference of `2.2881e-5` for Python 5.0 versus C++ 5.1.
All three native focus renders agreed within one intensity level per channel
when given identical depth. All seven WebGL focus renders also agreed with
Python within one intensity level when given identical prepared geometry.
The standalone model setup regenerated the exact prepared checksum above from
the pinned original export. A copy containing only the 46 package files passed
setup with an existing prepared graph and all 21 Python tests from an unrelated
directory, without the earlier companion beside it.

Earlier native GUI checks covered clicking lipstick/face, Original/Depth,
Reset, full-resolution saves, Quit, and window cleanup in Python and C++.
Mac C++ checks also covered picker cancellation, portrait loading with a fresh
prediction, unreadable-file recovery, toolbar visibility on narrow portraits,
and selecting a PNG in the actual native picker after the AppKit startup fix.
These GUI checks are separate from the automated headless tests above.

For the bundled 1536 × 1024 image, the earlier OpenCV 5.1 Python/C++ run produced
identical raw depth maps. With identical input depth, three renders differed by
at most one intensity level per channel. Python 5.0 versus C++ 5.1 depth had a
maximum relative difference of `2.29e-5`. Selected subject interiors and zero-blur
outputs preserved the source exactly. This checks implementation agreement,
not depth accuracy against ground truth.

That run used strength **28 source pixels** and focus width **0.025**. It took
3.27 s / 3.33 s for Python / C++ DNN forward passes and 0.80 s / 0.39 s for
full-resolution lipstick rendering. Forward time excludes model import and
preprocessing; rendering time excludes saving and display. These are single-run
observations on one photograph, not speed guarantees or a general language
benchmark.

## Files

```text
Depth-Pro-2-Refocus-Fast/
├── .gitignore
├── CMakeLists.txt
├── README.md
├── THIRD_PARTY_NOTICES.md
├── assets/
│   ├── lipstick.png
│   └── lipstick.prompt.txt
├── cpp/
│   ├── dialog.hpp
│   ├── dialog.mm
│   ├── main.cpp
│   ├── refocus.cpp
│   ├── refocus.hpp
│   └── test.cpp
├── model_setup/
│   ├── __init__.py
│   ├── download.py
│   └── prepare_model.py
├── python/
│   ├── app.py
│   ├── refocus.py
│   └── tests/
│       ├── test_app.py
│       ├── test_model_download.py
│       ├── test_model_prepare.py
│       └── test_refocus.py
├── requirements.txt
├── requirements-setup.txt
├── setup_model.py
├── tests/
│   ├── compare_languages.py
│   └── compare_previous.py
└── web/
    ├── README.md
    ├── index.html
    ├── style.css
    ├── app.js
    ├── embed.js
    ├── refocus.js
    ├── geometry.js
    ├── worker.js
    ├── assets/
    │   ├── scenes.json
    │   ├── credits.json
    │   ├── football.jpg
    │   ├── football-depth.png
    │   ├── lipstick.jpg
    │   ├── lipstick-depth.png
    │   ├── lollipop.jpg
    │   └── lollipop-depth.png
    └── tests/
        ├── browser_smoke.py
        ├── compare_renderer.py
        ├── export_assets.py
        └── geometry.mjs
```

`.venv/`, `models/`, `build*/`, `outputs/`, and Python bytecode are generated and
ignored. No weights, caches, saved outputs, or build products belong in the ZIP.
Model terms and asset provenance are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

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
