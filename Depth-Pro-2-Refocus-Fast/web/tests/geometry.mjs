/** Numerical geometry and actual worker-message regressions; validated on Node24.
 * Private helper access is confined to a test-only data-URL module. Production
 * geometry.js keeps prepareGeometry as its sole public export.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';

const directory = path.dirname(fileURLToPath(import.meta.url));
const project = path.resolve(directory, '../..');
const source = fs.readFileSync(path.join(directory, '../geometry.js'), 'utf8');
const testModule = await import('data:text/javascript;base64,' + Buffer.from(
  source + '\nexport { nearestSeeds, gaussian, extrema5 };').toString('base64'));
const { prepareGeometry, nearestSeeds, gaussian, extrema5 } = testModule;
let checks = 0;

// Compare the linear-time distance transform with exhaustive true Euclidean
// distances, checking both distance and the returned seed, including ties.
for (const [width, height] of [[1, 1], [1, 9], [11, 1], [3, 4], [7, 5], [13, 11]]) {
  for (let trial = 0; trial < 8; ++trial) {
    const mask = Uint8Array.from({ length: width * height }, (_, pixel) =>
      trial === 0 ? 0 : ((pixel * 37 + trial * 13 + width * 3) % 17) < 3 ? 1 : 0);
    const seeds = [];
    mask.forEach((value, pixel) => { if (value) seeds.push(pixel); });
    const result = nearestSeeds(mask, width, height);
    if (!seeds.length) { assert.equal(result, null); continue; }
    for (let pixel = 0; pixel < mask.length; ++pixel) {
      const distance = seed => ((seed % width) - (pixel % width)) ** 2
        + (Math.floor(seed / width) - Math.floor(pixel / width)) ** 2;
      const expected = Math.min(...seeds.map(distance));
      assert.equal(result.squared[pixel], expected);
      assert.ok(mask[result.nearest[pixel]]);
      assert.equal(distance(result.nearest[pixel]), expected);
      ++checks;
    }
    const field = Float32Array.from(mask, (value, index) => value * 0.5 + (index % 7) / 20);
    const { low, high } = extrema5(field, width, height);
    for (let y = 0; y < height; ++y) for (let x = 0; x < width; ++x) {
      const patch = [];
      for (let sy = Math.max(0, y - 2); sy <= Math.min(height - 1, y + 2); ++sy) {
        for (let sx = Math.max(0, x - 2); sx <= Math.min(width - 1, x + 2); ++sx) patch.push(field[sy * width + sx]);
      }
      assert.equal(low[y * width + x], Math.min(...patch));
      assert.equal(high[y * width + x], Math.max(...patch));
    }
  }
}

// No discontinuity means no seeds or hidden background. Skinny images also
// exercise reflected borders without ever indexing outside a one-pixel axis.
for (const [width, height, q] of [[1, 1, 0], [1, 13, 0.4], [13, 1, 1], [7, 5, 0.5]]) {
  const rgba = Uint8ClampedArray.from({ length: width * height * 4 }, (_, i) => i % 4 === 3 ? 255 : 127);
  const depth = new Float32Array(width * height).fill(q);
  const original = rgba.slice(), result = prepareGeometry({ width, height, rgba, depth });
  assert.equal(result.rgba, rgba); assert.equal(result.depth, depth);
  assert.deepEqual(rgba, original);
  assert.deepEqual(result.geometry, depth); assert.deepEqual(result.backgroundDepth, depth);
  for (let pixel = 0; pixel < width * height; ++pixel) assert.equal(result.background[pixel * 4 + 3], 1);
  const softened = gaussian(new Float32Array(width * height).fill(0.375), width, height, 1, 2);
  assert.ok(softened.every(value => Math.abs(value - 0.375) < 1e-7));
}

// At a clean red/blue discontinuity, the focused red object cannot seed the
// blue hidden-background plate. The raw image/depth arrays must stay intact.
{
  const width = 24, height = 17, count = width * height;
  const rgba = new Uint8ClampedArray(count * 4), depth = new Float32Array(count);
  for (let p = 0; p < count; ++p) {
    const near = p % width < width / 2;
    rgba[p * 4 + (near ? 0 : 2)] = 255; rgba[p * 4 + 3] = 255;
    depth[p] = near ? 1 : 0;
  }
  const original = rgba.slice(), result = prepareGeometry({ width, height, rgba, depth });
  assert.deepEqual(result.geometry, depth); assert.deepEqual(result.rgba, original);
  assert.ok(result.backgroundDepth.every(value => value === 0));
  for (let p = 0; p < count; ++p) {
    assert.equal(result.background[p * 4], 0);
    assert.equal(result.background[p * 4 + 1], 0);
    assert.equal(result.background[p * 4 + 2], 1);
    assert.equal(result.background[p * 4 + 3], 1);
  }
}

for (const depth of [new Float32Array([NaN]), new Float32Array([Infinity]),
  new Float32Array([-0.01]), new Float32Array([1.01])]) {
  assert.throws(() => prepareGeometry({ width: 1, height: 1, rgba: new Uint8Array(4), depth }));
}
assert.throws(() => prepareGeometry({ width: 0, height: 1, rgba: new Uint8Array(0), depth: new Float32Array(0) }));
assert.throws(() => prepareGeometry({ width: 1, height: 1, rgba: new Uint8Array(3), depth: new Float32Array(1) }));

// Node supplies only an environment adapter. The production worker.js handles
// every request and performs the real structured-clone buffer transfers.
const workerURL = new URL('../worker.js', import.meta.url).href;
const worker = new Worker(`
  import { parentPort } from 'node:worker_threads';
  globalThis.self = { postMessage: (message, transfers) => parentPort.postMessage(message, transfers) };
  await import(${JSON.stringify(workerURL)});
  parentPort.on('message', data => self.onmessage({ data }));
`, { eval: true, type: 'module' });
function request(message, transfers = []) {
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Worker response timed out')), 10_000);
    worker.once('error', reject);
    worker.once('message', result => { clearTimeout(timeout); resolve(result); });
    worker.postMessage(message, transfers);
  });
}
try {
  const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 0, 255, 255]);
  const depth = new Float32Array([1, 0]);
  const response = request({ id: 17, type: 'prepare', width: 2, height: 1, rgba, depth },
    [rgba.buffer, depth.buffer]);
  assert.equal(rgba.byteLength, 0); assert.equal(depth.byteLength, 0);
  const prepared = await response;
  assert.equal(prepared.id, 17); assert.equal(prepared.type, 'prepared');
  assert.deepEqual([...prepared.rgba], [255, 0, 0, 255, 0, 0, 255, 255]);
  assert.deepEqual([...prepared.depth], [1, 0]);
  for (const key of ['geometry', 'background', 'backgroundDepth']) {
    assert.ok(prepared[key] instanceof Float32Array);
    assert.ok(prepared[key].every(value => Number.isFinite(value) && value >= 0 && value <= 1));
  }
  const invalid = await request({ id: 18, type: 'unknown' });
  assert.equal(invalid.id, 18); assert.equal(invalid.type, 'error');
  assert.match(invalid.message, /Unknown worker request/);
} finally {
  await worker.terminate();
}

const report = {
  passed: true, node: process.version, exact_euclidean_pixel_checks: checks,
  checks: ['EDT vs exhaustive distances and returned seed', '5x5 extrema vs brute force',
    'empty seeds, constant depth and tiny/skinny images', 'clean red/blue background completion',
    'invalid NaN/infinite/out-of-range depth', 'worker buffer transfer and error response'],
};
const output = path.join(project, 'outputs/qa/web-geometry');
fs.mkdirSync(output, { recursive: true });
fs.writeFileSync(path.join(output, 'tests.json'), JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify(report, null, 2));
console.log('VALIDATION PASSED: geometry and worker regressions');
