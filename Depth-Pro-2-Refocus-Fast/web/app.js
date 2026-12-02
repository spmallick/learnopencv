import { RefocusRenderer } from './refocus.js';

// Embedded articles own their heading and surrounding explanation. Report only
// content height, not viewport height, so a resized iframe can shrink as well.
if (new URLSearchParams(location.search).get('embed') === '1') {
  document.documentElement.classList.add('embed-mode');
  document.body.classList.add('embed-mode');
  let lastHeight = 0, resizeFrame = 0;
  let parentOrigin = '*';
  try {
    const origin = document.referrer && new URL(document.referrer).origin;
    if (origin && origin !== 'null') parentOrigin = origin;
  } catch { /* Height is public layout data. */ }
  const reportHeight = () => {
    cancelAnimationFrame(resizeFrame);
    resizeFrame = requestAnimationFrame(() => {
      const height = Math.ceil(document.querySelector('main').getBoundingClientRect().bottom + scrollY) + 2;
      if (height === lastHeight) return;
      lastHeight = height;
      parent.postMessage({ type: 'opencv-depth-refocus:resize', height }, parentOrigin);
    });
  };
  new ResizeObserver(reportHeight).observe(document.body);
  window.addEventListener('resize', reportHeight);
  reportHeight();
}

const $ = (selector) => document.querySelector(selector);
const canvas = $('#result');
const source = $('#source');
const stage = $('#stage');
const status = $('#status');
const marker = $('#marker');
const loading = $('#loading');
const strength = $('#strength');
const focusWidth = $('#focus-width');
const download = $('#download');
let renderer;
let currentScene;
let committedPhoto;
let ready = false;
let view = 'refocused';
let focus = 0.5;
let point = { x: 0.5, y: 0.5 };
let loadId = 0;
let renderFrame = 0;
let sourceUrl;
let renderCount = 0;
let workerError;
const pending = new Map();
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });

// The geometry cache is prepared once in a worker. Moving buffers avoids copying
// large image arrays between the worker and the UI thread.
worker.addEventListener('message', ({ data }) => {
  const job = pending.get(data.id);
  if (!job) return;
  pending.delete(data.id);
  if (data.type === 'error') job.reject(new Error(data.message));
  else job.resolve(data);
});
worker.addEventListener('error', (event) => {
  workerError = new Error(event.message || 'Could not prepare the depth map.');
  for (const job of pending.values()) job.reject(workerError);
  pending.clear();
});

function prepare(photo, id) {
  if (workerError) return Promise.reject(workerError);
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ ...photo, id, type: 'prepare' }, [photo.rgba.buffer, photo.depth.buffer]);
  });
}

function busy(message) {
  loading.hidden = false;
  $('#loading-text').textContent = message;
  stage.setAttribute('aria-busy', 'true');
  status.classList.remove('error');
  status.textContent = message;
}

function idle() {
  loading.hidden = true;
  stage.setAttribute('aria-busy', 'false');
}

function fail(error) {
  idle();
  status.classList.add('error');
  status.textContent = error.message || String(error);
  console.error(error);
}

function recoverLoad(error) {
  // A rejected candidate should leave the previously loaded photo usable.
  if (committedPhoto) {
    try {
      stage.style.aspectRatio = `${committedPhoto.width}/${committedPhoto.height}`;
      source.src = sourceUrl;
      source.alt = currentScene.alt || currentScene.title;
      depthPreview(committedPhoto.depth, committedPhoto.width, committedPhoto.height);
      ready = true;
      setView(view);
      updateMarker();
      renderer.render({ focus, strength: Number(strength.value), focusWidth: Number(focusWidth.value) / 100 });
      download.disabled = false;
      if (window.refocusDemo) window.refocusDemo.ready = true;
      document.querySelectorAll('[data-scene]').forEach((button) => {
        button.setAttribute('aria-pressed', String(button.dataset.scene === currentScene.id));
      });
    } catch { ready = false; download.disabled = true; }
  }
  fail(error);
}

async function fetchBlob(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url} (HTTP ${response.status}).`);
  return response.blob();
}

async function pixels(blob, size) {
  const bitmap = await createImageBitmap(blob);
  const width = size?.width ?? bitmap.width;
  const height = size?.height ?? bitmap.height;
  const temporary = document.createElement('canvas');
  temporary.width = width;
  temporary.height = height;
  const context = temporary.getContext('2d', { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0, width, height);
  const result = context.getImageData(0, 0, width, height);
  bitmap.close();
  return result;
}

function depthPreview(depth, width, height) {
  const preview = $('#depth-view');
  preview.width = width;
  preview.height = height;
  const context = preview.getContext('2d');
  const image = context.createImageData(width, height);
  for (let i = 0; i < depth.length; ++i) {
    const gray = Math.round(depth[i] * 255);
    image.data[4 * i] = image.data[4 * i + 1] = image.data[4 * i + 2] = gray;
    image.data[4 * i + 3] = 255;
  }
  context.putImageData(image, 0, 0);
}

function setView(next) {
  view = next;
  source.hidden = next !== 'original';
  canvas.hidden = next !== 'refocused';
  $('#depth-view').hidden = next !== 'depth';
  marker.hidden = !ready || next === 'original';
  document.querySelectorAll('[data-view]').forEach((button) => {
    button.setAttribute('aria-pressed', String(button.dataset.view === next));
  });
}

function updateMarker() {
  marker.style.left = `${point.x * 100}%`;
  marker.style.top = `${point.y * 100}%`;
}

function updateControls() {
  $('#strength-value').textContent = strength.value;
  $('#width-value').textContent = `${Number(focusWidth.value).toFixed(1)}%`;
}

// Coalesce slider events into one render per browser frame. The source always
// remains at the viewer resolution; sharp details are never globally blurred.
function scheduleRender() {
  if (!ready) return;
  download.disabled = true;
  cancelAnimationFrame(renderFrame);
  renderFrame = requestAnimationFrame(() => {
    if (!ready) return;
    try {
      const start = performance.now();
      renderer.render({ focus, strength: Number(strength.value), focusWidth: Number(focusWidth.value) / 100 });
      const elapsed = performance.now() - start;
      renderCount += 1;
      $('#timing').textContent = elapsed < 1000 ? `${Math.round(elapsed)} ms` : `${(elapsed / 1000).toFixed(2)} s`;
      status.classList.remove('error');
      status.textContent = 'Click another subject to move the focus.';
      download.disabled = false;
      idle();
      // A small, read-only snapshot makes integration and browser QA observable.
      window.refocusDemo = { ready, scene: currentScene.id, width: canvas.width, height: canvas.height,
        focus, point: { ...point }, strength: Number(strength.value), focusWidth: Number(focusWidth.value) / 100,
        renderCount, elapsedMs: elapsed, view };
    } catch (error) { fail(error); }
  });
}

function choosePoint(x, y, label) {
  if (!ready) return;
  point = { x: Math.max(0, Math.min(1, x)), y: Math.max(0, Math.min(1, y)) };
  focus = renderer.sampleFocus(Math.min(canvas.width - 1, Math.floor(point.x * canvas.width)),
    Math.min(canvas.height - 1, Math.floor(point.y * canvas.height)));
  updateMarker();
  $('#focus-points').querySelectorAll('button').forEach((button) => {
    button.setAttribute('aria-pressed', String(button.textContent === label));
  });
  if (view === 'original') setView('refocused');
  scheduleRender();
}

function focusButtons(points) {
  $('#focus-points').replaceChildren();
  points.forEach((item) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = item.label;
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => choosePoint(item.x, item.y, item.label));
    $('#focus-points').append(button);
  });
}

async function loadPhoto(photo, scene, photoBlob, id) {
  if (id !== loadId) return;
  const candidateUrl = URL.createObjectURL(photoBlob);
  let committed = false;
  try {
    stage.style.aspectRatio = `${photo.width}/${photo.height}`;
    source.src = candidateUrl;
    source.alt = scene.alt || scene.title;
    source.hidden = false;
    canvas.hidden = true;
    $('#depth-view').hidden = true;
    depthPreview(photo.depth, photo.width, photo.height);
    busy('Preparing depth boundaries…');
    const prepared = await prepare(photo, id);
    if (id !== loadId) return;
    renderer.setPhoto(prepared);
    if (sourceUrl) URL.revokeObjectURL(sourceUrl);
    sourceUrl = candidateUrl;
    currentScene = scene;
    committedPhoto = { width: photo.width, height: photo.height, depth: prepared.depth };
    committed = true;
    ready = true;
    strength.value = '7';
    focusWidth.value = '1.5';
    updateControls();
    focusButtons(scene.focusPoints || []);
    $('#credit').textContent = scene.credit || 'Your photo and depth map · Refocusing runs on your device.';
    setView('refocused');
    const first = scene.focusPoints?.[0] || { x: 0.5, y: 0.5 };
    choosePoint(first.x, first.y, first.label);
  } finally {
    if (!committed) URL.revokeObjectURL(candidateUrl);
  }
}

async function loadScene(scene) {
  const id = ++loadId;
  ready = false;
  cancelAnimationFrame(renderFrame);
  if (window.refocusDemo) window.refocusDemo.ready = false;
  download.disabled = true;
  marker.hidden = true;
  busy('Loading photograph and depth map…');
  document.querySelectorAll('[data-scene]').forEach((button) => {
    button.setAttribute('aria-pressed', String(button.dataset.scene === scene.id));
  });
  try {
    const [photoBlob, depthBlob] = await Promise.all([fetchBlob(new URL(scene.image, new URL('./assets/', import.meta.url))),
      fetchBlob(new URL(scene.depth, new URL('./assets/', import.meta.url)))]);
    const [image, packed] = await Promise.all([pixels(photoBlob), pixels(depthBlob)]);
    if (image.width !== packed.width || image.height !== packed.height) throw new Error('The photo and depth map dimensions must match.');
    const depth = new Float32Array(image.width * image.height);
    for (let i = 0; i < depth.length; ++i) depth[i] = (packed.data[4 * i] * 256 + packed.data[4 * i + 1]) / 65535;
    await loadPhoto({ width: image.width, height: image.height, rgba: image.data, depth }, scene, photoBlob, id);
  } catch (error) { if (id === loadId) recoverLoad(error); }
}

stage.addEventListener('click', (event) => {
  if (!ready) return;
  const box = stage.getBoundingClientRect();
  choosePoint((event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
});
canvas.addEventListener('keydown', (event) => {
  const directions = { ArrowLeft: [-0.015, 0], ArrowRight: [0.015, 0], ArrowUp: [0, -0.015], ArrowDown: [0, 0.015] };
  if (!directions[event.key]) return;
  event.preventDefault();
  const [dx, dy] = directions[event.key];
  choosePoint(point.x + dx, point.y + dy);
});
document.querySelectorAll('[data-view]').forEach((button) => button.addEventListener('click', () => {
  if (ready) { setView(button.dataset.view); if (window.refocusDemo) window.refocusDemo.view = view; }
}));
[strength, focusWidth].forEach((input) => input.addEventListener('input', () => {
  updateControls();
  setView('refocused');
  scheduleRender();
}));

download.addEventListener('click', async () => {
  if (!ready) return;
  try {
    const filename = `${currentScene.id}-refocused.png`;
    // Read the current WebGL framebuffer into a 2D canvas so saving works even
    // when the browser has already presented the drawing buffer to the screen.
    const image = renderer.readPixels();
    const output = document.createElement('canvas');
    output.width = image.width;
    output.height = image.height;
    output.getContext('2d').putImageData(image, 0, 0);
    const blob = await new Promise((resolve) => output.toBlob(resolve, 'image/png'));
    if (!blob) throw new Error('The browser could not save the image.');
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    status.textContent = 'Saved the refocused image.';
  } catch (error) { fail(error); }
});

$('#upload-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const photoBlob = $('#photo-file').files[0];
  const depthBlob = $('#depth-file').files[0];
  if (!photoBlob || !depthBlob) return;
  const id = ++loadId;
  ready = false;
  cancelAnimationFrame(renderFrame);
  if (window.refocusDemo) window.refocusDemo.ready = false;
  download.disabled = true;
  marker.hidden = true;
  busy('Reading your image pair…');
  try {
    const [photoOriginal, depthOriginal] = await Promise.all([createImageBitmap(photoBlob), createImageBitmap(depthBlob)]);
    const aspectError = Math.abs((photoOriginal.width / photoOriginal.height) / (depthOriginal.width / depthOriginal.height) - 1);
    const scale = Math.min(1, 960 / photoOriginal.width, 640 / photoOriginal.height);
    const size = { width: Math.max(1, Math.round(photoOriginal.width * scale)), height: Math.max(1, Math.round(photoOriginal.height * scale)) };
    photoOriginal.close();
    depthOriginal.close();
    if (aspectError > 0.005) throw new Error('The photo and depth map need the same aspect ratio.');
    const [image, map] = await Promise.all([pixels(photoBlob, size), pixels(depthBlob, size)]);
    let colorful = 0;
    const depth = new Float32Array(size.width * size.height);
    const invert = $('#invert-depth').checked;
    for (let i = 0; i < depth.length; ++i) {
      const r = map.data[4 * i], g = map.data[4 * i + 1], b = map.data[4 * i + 2];
      if (Math.max(r, g, b) - Math.min(r, g, b) > 6) ++colorful;
      const q = (r + g + b) / (3 * 255);
      depth[i] = invert ? 1 - q : q;
    }
    if (colorful > depth.length * 0.01) throw new Error('Use a grayscale depth map, rather than a colorful depth visualization.');
    document.querySelectorAll('[data-scene]').forEach((button) => button.setAttribute('aria-pressed', 'false'));
    await loadPhoto({ ...size, rgba: image.data, depth }, { id: 'my-photo', title: 'Your photograph', focusPoints: [] }, photoBlob, id);
  } catch (error) { if (id === loadId) recoverLoad(error); }
});

canvas.addEventListener('webglcontextlost', (event) => {
  event.preventDefault();
  ready = false;
  download.disabled = true;
  fail(new Error('The graphics context was lost. Reload this page to continue.'));
});

try {
  renderer = new RefocusRenderer(canvas);
  const response = await fetch(new URL('./assets/scenes.json', import.meta.url));
  if (!response.ok) throw new Error('Could not load the sample photographs.');
  const manifest = await response.json();
  const scenes = Array.isArray(manifest) ? manifest : manifest.scenes;
  if (!scenes?.length) throw new Error('No sample photographs are available.');
  scenes.forEach((scene) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = scene.title;
    button.dataset.scene = scene.id;
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => loadScene(scene));
    $('#scenes').append(button);
  });
  await loadScene(scenes[0]);
} catch (error) {
  fail(new Error(`${error.message} This demo needs a browser with WebGL 2 and floating-point color buffers.`));
}
