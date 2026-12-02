import { prepareGeometry } from './geometry.js';

// Transfer the source buffers back with the prepared fields: geometry never
// mutates the raw depth or encoded photo used for clicking and source display.
self.onmessage = ({ data }) => {
  const { id, type } = data;
  try {
    if (type !== 'prepare') throw new Error(`Unknown worker request: ${String(type)}`);
    const rgba = data.rgba instanceof ArrayBuffer ? new Uint8ClampedArray(data.rgba) : data.rgba;
    const depth = data.depth instanceof ArrayBuffer ? new Float32Array(data.depth) : data.depth;
    const prepared = prepareGeometry({ width: data.width, height: data.height, rgba, depth });
    const buffers = [prepared.rgba, prepared.depth, prepared.geometry, prepared.background, prepared.backgroundDepth]
      .map(array => array.buffer);
    self.postMessage({ id, type: 'prepared', ...prepared }, [...new Set(buffers)]);
  } catch (error) {
    self.postMessage({ id, type: 'error', message: error instanceof Error ? error.message : String(error) });
  }
};
