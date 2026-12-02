# Browser refocusing demo

This buildless JavaScript demo takes a photograph and its depth map and lets a
visitor click to change focus. It does not run Depth Pro 2 in the browser. The
bundled maps were estimated offline with the native OpenCV DNN application.

## Run locally

From this `web` folder, serve the files over HTTP:

```sh
python -m http.server 8766 --bind 127.0.0.1
```

Open `http://127.0.0.1:8766/`. ES modules and the worker need HTTP or HTTPS; opening
`index.html` directly as a file will not work. No npm install or build is needed.
The browser needs WebGL 2 and `EXT_color_buffer_float`. The page reports a clear
error when that graphics capability is unavailable.

Click the photograph or a named subject. Blur strength controls the maximum
Gaussian standard deviation in viewer pixels. Focus range controls the half
width of the sharp interval in normalized inverse depth. Original and Depth
show the source photo and the unrefined map. Save image exports the current
refocused result without the focus marker. Arrow keys move the focus marker
when the refocused canvas has keyboard focus.

The three examples are football with three depth planes, lipstick and face,
and a child holding a lollipop. Each starts with blur strength **7** and focus
range **1.5%** (a normalized inverse-depth half-width of **0.015**).

The upload panel accepts a photo and an ordinary grayscale depth map with the
same aspect ratio. White means near by default; the checkbox reverses that
convention. Uploads are processed locally. The demo resizes them to fit within
960 × 640 pixels. Color heatmaps are rejected. An 8-bit grayscale image gives
256 depth levels; use the module API for higher precision.

## Embed in a blog

The hosted demo is public. Paste this directly into a WordPress **Custom HTML**
block near the top of the article; readers do not need to sign in:

```html
<div data-opencv-depth-refocus data-src="https://opencv-depth-refocus-demo.spmallick.chatgpt.site/"></div>
<script defer src="https://opencv-depth-refocus-demo.spmallick.chatgpt.site/embed.js"></script>
```

This public URL was tested in a cross-origin iframe with a fresh browser session.
To host the files with the blog instead, use the following self-hosted setup.

Copy `index.html`, `app.js`, `refocus.js`, `geometry.js`, `worker.js`, `embed.js`,
`style.css`, and the complete `assets/` directory to `/demos/depth-refocus/` on
the blog's own host. Serve the scripts with a JavaScript MIME type and keep all
relative paths intact. `tests/` and this README are not needed at runtime.

For that self-hosted copy, use:

```html
<div data-opencv-depth-refocus data-src="/demos/depth-refocus/"></div>
<script defer src="/demos/depth-refocus/embed.js"></script>
```

The loader mounts an eager iframe with `?embed=1`. That compact view hides the
standalone heading, upload panel, and footer, while retaining all three scenes,
focus presets, sliders, view controls, and Save. Its outer page is transparent.
Scene buttons wrap on narrow screens. A `ResizeObserver` posts content-height
changes, so the iframe grows and shrinks with the article column without a
fixed-height scrollbar. There is no viewport-based minimum height.

The loader starts at 1100 pixels, accepts heights from 100 to 4000 pixels, and
checks both the sending window and the iframe URL's exact origin before resizing.
Only the message `{type: 'opencv-depth-refocus:resize', height}` is sent; photos
and depth arrays stay inside the demo. A link below the iframe opens the full
standalone page if the host blocks embedding. Repeating the loader is safe, and
multiple marked divs produce independent widgets. For dynamically inserted blocks,
call `window.OpenCVDepthRefocusEmbed.mount()` after insertion.

Keep the bundled depth PNGs intact: they retain the full **16-bit** packed maps.
The compact embed uses the same renderer and maps as the standalone page, rather
than a lower-precision preview. Do not replace them with 8-bit screenshots.

If WordPress removes script elements for your account, enqueue `embed.js` through
the site's normal script settings and leave the div in the Custom HTML block.
The renderer can also be embedded directly with the module API below. It has no
OpenCV.js, model-weight, API-key, analytics, or third-party script dependency.

## Renderer API

```js
import { prepareGeometry } from './geometry.js';
import { RefocusRenderer } from './refocus.js';

// rgba: encoded sRGB RGBA bytes, width × height × 4.
// depth: Float32Array, width × height, normalized inverse depth in [0, 1].
// 1 is nearest and 0 is farthest. These are not distances in meters.
const photo = prepareGeometry({ width, height, rgba, depth });
const renderer = new RefocusRenderer(canvas);
renderer.setPhoto(photo);
const focus = renderer.sampleFocus(x, y); // Integer image coordinates.
renderer.render({ focus, strength: 7, focusWidth: 0.015 });
const result = renderer.readPixels(); // Top-origin ImageData, suitable for export.
// renderer.dispose(); // Release GPU resources when removing the viewer.
```

For an interactive page, prepare geometry in a Web Worker as `app.js` does.
Send `{id, type: 'prepare', width, height, rgba, depth}` to `worker.js`, transferring
the byte and float buffers. It returns `{id, type: 'prepared', width, height,
rgba, depth, geometry, background, backgroundDepth}`. All depth fields are
source-sized Float32 arrays. `background` is linear-light RGBA Float32 data.
Preparation is cached for subsequent clicks.

For positive distance maps, normalize inverse distance before passing it in:
`q = (1/z - 1/zFar) / (1/zNear - 1/zFar)`, clipped to `[0,1]`. Positive infinity
maps to the far end. A constant map can use all zeros. Use one fixed near/far
range for the entire photo, including when resizing or generating presets.

## Rendering and limits

The port follows the native fast renderer. It refines abrupt depth boundaries
with a color-weighted median, estimates colors hidden behind foreground edges,
and blurs premultiplied color and coverage in linear light. Each source pixel's
blur radius varies with its distance from the selected focus interval. Twenty
Gaussian basis radii approximate that continuous variation; they are not hard
depth bands. Near coverage is composited over the sharp and far layers.

The worker uses exact Euclidean nearest-seed distances. Native OpenCV uses a
5 × 5 chamfer approximation, so their completed backgrounds can differ near
ambiguous edges. Gaussian source scattering otherwise follows the same math.
Large blur radii downsample only the blurred fields, preserving the focused
source. This is an approximation to defocus, with estimated hidden color and
two near/far roles; it is not a physical lens or a full scene reconstruction.
It cannot recover detail already blurred in the original photograph.

`assets/scenes.json` describes the presets. Their depth PNGs pack a 16-bit
normalized inverse depth into `R = high byte`, `G = low byte`, `B = 0`.
Decode with `(R * 256 + G) / 65535`. They are data images, not grayscale uploads
or color visualizations. `assets/credits.json` records provenance. All three sample
photographs are AI generated. No model weights are included; see the parent
project's third-party notices for the model used to estimate the maps.

`tests/export_assets.py` builds Python reference renders from the bundled JPEGs
and packed depth maps without changing their bytes. It needs no external source
photos, cached model predictions, or model weights. Generated QA references stay
under the ignored parent `outputs/qa/` directory. To export new presets from your
own photos and native depth YAML files, pass a `--config` JSON array; see the
script's help for its fields.

## Validation

From the parent project folder, with the local web server still running:

```sh
node web/tests/geometry.mjs
python web/tests/browser_smoke.py
```

The UI test requires the Python `playwright` package and an installed Google
Chrome. It launches a fresh sandboxed Chrome session and checks focus presets,
pointer coordinates, view switching, exact zero-blur preservation, saving,
uploads, invalid-map recovery, and a 390-pixel-wide layout. It does not use a
personal browser profile. Screenshots and reports go to `outputs/qa/web-browser/`.

Build the independent Python fixtures from the included presets and compare the
GPU renderer:

```sh
python web/tests/export_assets.py
python web/tests/compare_renderer.py
```

The numerical comparison supplies identical prepared fields to isolate the
renderer from the documented nearest-seed difference in geometry preparation.
With identical prepared geometry, the tested GPU focus states agreed with Python
within one intensity level per channel. End-to-end results can differ at edges
because the worker uses a different nearest-seed transform. Chrome 158 on the
Apple M5 Pro rendered 960 × 640 images in
roughly 20–40 ms in the measured runs, after about one second of preparation.
These are local observations, not a speed guarantee for other devices.
