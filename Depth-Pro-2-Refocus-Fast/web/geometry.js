/** Once-per-image geometry and hidden-background preparation.
 *
 * This ports python/refocus.py, using normalized inverse depth q (near=1).
 * The one intentional algorithmic difference is nearest-seed assignment:
 * a separable exact squared-Euclidean transform replaces OpenCV's approximate
 * 5x5 L2 chamfer transform. Both cost O(width*height); equidistant ties and a
 * small number of seed choices can differ. JavaScript computes intermediates
 * in double precision and stores the resulting fields as Float32Arrays.
 */

const LINEAR = Float32Array.from({ length: 256 }, (_, value) => {
  const x = value / 255;
  return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
});
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

function validate({ width, height, rgba, depth }) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1
      || !Number.isSafeInteger(width * height) || width * height > 32_000_000) {
    throw new Error('Image dimensions must be positive integers, at most 32 million pixels.');
  }
  if (!(rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray)
      || rgba.length !== 4 * width * height) {
    throw new Error('rgba must contain width*height*4 encoded RGB/alpha bytes.');
  }
  if (!(depth instanceof Float32Array) || depth.length !== width * height) {
    throw new Error('depth must be a width*height Float32Array of normalized inverse depth.');
  }
  for (const value of depth) {
    if (!Number.isFinite(value) || value < 0 || value > 1) {
      throw new Error('Normalized inverse depth must be finite and between 0 and 1.');
    }
  }
}

// A separable 5x5 min/max gives the same extrema as OpenCV morphology here.
function extrema5(field, width, height) {
  const count = width * height;
  const horizontalLow = new Float32Array(count), horizontalHigh = new Float32Array(count);
  const low = new Float32Array(count), high = new Float32Array(count);
  for (let y = 0; y < height; ++y) {
    for (let x = 0; x < width; ++x) {
      let a = Infinity, b = -Infinity;
      for (let sx = Math.max(0, x - 2); sx <= Math.min(width - 1, x + 2); ++sx) {
        const value = field[y * width + sx];
        a = Math.min(a, value); b = Math.max(b, value);
      }
      horizontalLow[y * width + x] = a; horizontalHigh[y * width + x] = b;
    }
  }
  for (let y = 0; y < height; ++y) {
    for (let x = 0; x < width; ++x) {
      let a = Infinity, b = -Infinity;
      for (let sy = Math.max(0, y - 2); sy <= Math.min(height - 1, y + 2); ++sy) {
        a = Math.min(a, horizontalLow[sy * width + x]);
        b = Math.max(b, horizontalHigh[sy * width + x]);
      }
      low[y * width + x] = a; high[y * width + x] = b;
    }
  }
  return { low, high };
}

function refineEdges(raw, rgba, width, height) {
  const geometry = raw.slice(), { low, high } = extrema5(raw, width, height);
  const values = new Float32Array(49), weights = new Float64Array(49);
  const order = Array.from({ length: 49 }, (_, index) => index);
  const byDepth = (a, b) => values[a] - values[b];
  for (let y = 0; y < height; ++y) {
    for (let x = 0; x < width; ++x) {
      const pixel = y * width + x, center = pixel * 4;
      if (high[pixel] - low[pixel] <= 0.08) continue;
      let index = 0, total = 0;
      for (let dy = -3; dy <= 3; ++dy) {
        const sy = clamp(y + dy, 0, height - 1);
        for (let dx = -3; dx <= 3; ++dx) {
          const neighbor = sy * width + clamp(x + dx, 0, width - 1), offset = neighbor * 4;
          let difference = 0;
          for (let channel = 0; channel < 3; ++channel) {
            const delta = (rgba[offset + channel] - rgba[center + channel]) / 255;
            difference += delta * delta;
          }
          const weight = Math.exp(-difference / (2 * 0.08 ** 2) - (dx * dx + dy * dy) / 8);
          values[index] = raw[neighbor]; weights[index] = weight;
          total += weight; ++index;
        }
      }
      order.sort(byDepth);
      let cumulative = 0;
      for (const sample of order) {
        cumulative += weights[sample];
        if (cumulative >= total * 0.5) { geometry[pixel] = values[sample]; break; }
      }
    }
  }
  return geometry;
}

/** Exact nearest seed, retaining the source pixel index and squared distance.
 * Vertical binary-seed distances are followed by a horizontal lower envelope
 * of parabolas (Felzenszwalb/Huttenlocher). Empty masks return null, never an
 * arbitrary seed. Ties within a column prefer its upper seed; ties between
 * columns prefer the left column.
 */
function nearestSeeds(mask, width, height) {
  const count = width * height;
  const vertical = new Float64Array(count), verticalSeed = new Int32Array(count);
  let any = false;
  for (let x = 0; x < width; ++x) {
    let last = -1;
    for (let y = 0; y < height; ++y) {
      const pixel = y * width + x;
      if (mask[pixel]) { last = y; any = true; }
      vertical[pixel] = last < 0 ? Infinity : (y - last) ** 2;
      verticalSeed[pixel] = last < 0 ? -1 : last * width + x;
    }
    last = -1;
    for (let y = height - 1; y >= 0; --y) {
      const pixel = y * width + x;
      if (mask[pixel]) last = y;
      if (last >= 0 && (last - y) ** 2 < vertical[pixel]) {
        vertical[pixel] = (last - y) ** 2; verticalSeed[pixel] = last * width + x;
      }
    }
  }
  if (!any) return null;
  const nearest = new Int32Array(count), squared = new Float32Array(count);
  const sites = new Int32Array(width), boundaries = new Float64Array(width + 1);
  for (let y = 0; y < height; ++y) {
    const row = y * width;
    let last = -1;
    for (let x = 0; x < width; ++x) {
      if (!Number.isFinite(vertical[row + x])) continue;
      let crossing = -Infinity;
      while (last >= 0) {
        const previous = sites[last];
        crossing = ((vertical[row + x] + x * x) - (vertical[row + previous] + previous * previous))
          / (2 * (x - previous));
        if (crossing > boundaries[last]) break;
        --last;
      }
      ++last; sites[last] = x;
      boundaries[last] = last === 0 ? -Infinity : crossing;
      boundaries[last + 1] = Infinity;
    }
    let active = 0;
    for (let x = 0; x < width; ++x) {
      while (active < last && boundaries[active + 1] < x) ++active;
      const site = sites[active];
      nearest[row + x] = verticalSeed[row + site];
      squared[row + x] = (x - site) ** 2 + vertical[row + site];
    }
  }
  return { nearest, squared };
}

function reflect101(index, length) {
  if (length === 1) return 0;
  const period = 2 * length - 2;
  let reflected = ((index % period) + period) % period;
  if (reflected >= length) reflected = period - reflected;
  return reflected;
}

// Match the float-image GaussianBlur support (approximately four sigmas) and
// reflected default border used during background completion, not rendering.
function gaussian(field, width, height, channels, sigma) {
  const kernelSize = Math.floor(sigma * 8 + 1 + 0.5) | 1, radius = kernelSize >> 1;
  const kernel = new Float64Array(kernelSize);
  let total = 0;
  for (let offset = -radius; offset <= radius; ++offset) {
    const weight = Math.exp(-0.5 * (offset / sigma) ** 2);
    kernel[offset + radius] = weight; total += weight;
  }
  for (let i = 0; i < kernel.length; ++i) kernel[i] /= total;
  const temporary = new Float32Array(field.length), result = new Float32Array(field.length);
  for (let y = 0; y < height; ++y) {
    for (let x = 0; x < width; ++x) {
      const target = (y * width + x) * channels;
      for (let c = 0; c < channels; ++c) {
        let value = 0;
        for (let dx = -radius; dx <= radius; ++dx) {
          value += field[(y * width + reflect101(x + dx, width)) * channels + c] * kernel[dx + radius];
        }
        temporary[target + c] = value;
      }
    }
  }
  for (let y = 0; y < height; ++y) {
    for (let x = 0; x < width; ++x) {
      const target = (y * width + x) * channels;
      for (let c = 0; c < channels; ++c) {
        let value = 0;
        for (let dy = -radius; dy <= radius; ++dy) {
          value += temporary[(reflect101(y + dy, height) * width + x) * channels + c] * kernel[dy + radius];
        }
        result[target + c] = value;
      }
    }
  }
  return result;
}

export function prepareGeometry({ width, height, rgba, depth }) {
  validate({ width, height, rgba, depth });
  const count = width * height, geometry = refineEdges(depth, rgba, width, height);
  const background = new Float32Array(count * 4), backgroundDepth = geometry.slice();
  for (let pixel = 0; pixel < count; ++pixel) {
    for (let c = 0; c < 3; ++c) background[pixel * 4 + c] = LINEAR[rgba[pixel * 4 + c]];
    background[pixel * 4 + 3] = 1;
  }
  const { low, high } = extrema5(geometry, width, height);
  const farMask = new Uint8Array(count), nearMask = new Uint8Array(count);
  for (let pixel = 0; pixel < count; ++pixel) {
    const boundary = high[pixel] - low[pixel] > Math.max(0.04, 0.4 * high[pixel]);
    farMask[pixel] = boundary && geometry[pixel] <= low[pixel] + 0.015 ? 1 : 0;
    nearMask[pixel] = boundary && geometry[pixel] >= high[pixel] - 0.015 ? 1 : 0;
  }
  const far = nearestSeeds(farMask, width, height);
  if (far) {
    const near = nearestSeeds(nearMask, width, height), hidden = new Uint8Array(count);
    // Seeds must retain pre-matting depths, even while individual pixels move.
    const initialGeometry = geometry.slice();
    for (let pixel = 0; pixel < count; ++pixel) {
      const farSeed = far.nearest[pixel], farDepth = initialGeometry[farSeed];
      if (initialGeometry[pixel] > farDepth + 0.015) {
        hidden[pixel] = 1; backgroundDepth[pixel] = farDepth;
        for (let c = 0; c < 3; ++c) background[pixel * 4 + c] = LINEAR[rgba[farSeed * 4 + c]];
      }
      if (!near || far.squared[pixel] > 16 || near.squared[pixel] > 16) continue;
      const nearSeed = near.nearest[pixel], nearDepth = initialGeometry[nearSeed];
      if (nearDepth - farDepth <= 0.08) continue;
      let norm = 0, projection = 0;
      for (let c = 0; c < 3; ++c) {
        const b = LINEAR[rgba[farSeed * 4 + c]], contrast = LINEAR[rgba[nearSeed * 4 + c]] - b;
        norm += contrast * contrast;
        projection += (LINEAR[rgba[pixel * 4 + c]] - b) * contrast;
      }
      const alpha = clamp(projection / Math.max(norm, 1e-8), 0, 1);
      let residual = 0;
      for (let c = 0; c < 3; ++c) {
        const b = LINEAR[rgba[farSeed * 4 + c]], f = LINEAR[rgba[nearSeed * 4 + c]];
        residual += (LINEAR[rgba[pixel * 4 + c]] - (b + alpha * (f - b))) ** 2;
      }
      if (norm > 0.0025 && residual < 0.005 && alpha > 0.02 && alpha < 0.98) {
        geometry[pixel] = nearDepth; backgroundDepth[pixel] = farDepth;
        for (let c = 0; c < 3; ++c) background[pixel * 4 + c] = LINEAR[rgba[farSeed * 4 + c]];
      }
    }
    const sigma = Math.max(1, 0.01 * Math.min(width, height));
    const softened = gaussian(background, width, height, 4, sigma);
    const softenedDepth = gaussian(backgroundDepth, width, height, 1, sigma);
    for (let pixel = 0; pixel < count; ++pixel) {
      if (!hidden[pixel]) continue;
      for (let c = 0; c < 3; ++c) background[pixel * 4 + c] = softened[pixel * 4 + c];
      backgroundDepth[pixel] = softenedDepth[pixel];
    }
  }
  // GPU upload validation requires a closed [0,1] interval despite float noise.
  for (let pixel = 0; pixel < count; ++pixel) {
    for (let c = 0; c < 3; ++c) background[pixel * 4 + c] = clamp(background[pixel * 4 + c], 0, 1);
    background[pixel * 4 + 3] = 1;
    backgroundDepth[pixel] = clamp(backgroundDepth[pixel], 0, 1);
  }
  return { width, height, rgba, depth, geometry, background, backgroundDepth };
}
