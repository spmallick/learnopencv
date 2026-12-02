# Third-party notices

The application uses OpenCV and NumPy under their respective licenses. No model
weights are bundled. The one-time ONNX graph preparation uses ONNX 1.20.1.
The minimal pinned Large downloader and graph preparation code are included in
`model_setup/`; they were extracted from the earlier companion. Neither setup
nor either application needs that separate project.

The default model is the community FP32 ONNX export of **Depth Pro 2 Large**,
`Petrouil/DepthPro2-L-ONNX`, revision
`70d3a3b9ca5c2821176cfed585451776455dfb68`. Its upstream Apple model terms apply
independently of this demo's code. The export identifies the Apple ML Research
Model License; review its research-use restrictions before other uses. Running
this demo does not grant additional model rights.

Source: https://huggingface.co/Petrouil/DepthPro2-L-ONNX/tree/70d3a3b9ca5c2821176cfed585451776455dfb68

Apple model terms: https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL

Preparation retains the learned FP32 weights and changes importer-facing graph
operations for OpenCV DNN. The prepared 960x640 graph SHA-256 is
`8a3adef7b12102b26adb1abc438af09d1a5b462060c64a052dbd3ae0a9062389`.

`assets/lipstick.png` is an AI-generated demo photo, copied from the original
companion's `influencer-red-lipstick.png`. Its generation prompt is retained in
`assets/lipstick.prompt.txt`. It is an illustration, not model evaluation evidence.

The browser presets in `web/assets/` contain resized, JPEG-encoded versions of
the lipstick photograph, an AI-generated American football scene, and the
child-with-lollipop photograph from the original companion. The people
are fictional. `web/assets/credits.json` records source and exported-file hashes.
Their paired PNGs contain precomputed depth data; no model weights or inference
runtime are distributed with the browser demo. The examples illustrate the
refocusing effect and are not depth-estimation ground truth.
