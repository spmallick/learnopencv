/* Continuous Gaussian refocusing on WebGL 2. Geometry preparation runs once in
 * the companion worker; this module only uploads that cache and renders clicks.
 * All texture rows use top-origin image coordinates internally. The final pass
 * flips to WebGL's display coordinates, so ImageData and canvas exports agree.
 */

const LEVELS = 20;
const VERTEX = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;
const HEADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
out vec4 outputColor;
vec3 toLinear(vec3 c) {
  return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92,
             lessThanEqual(c, vec3(0.04045)));
}
vec3 toEncoded(vec3 c) {
  c = clamp(c, 0.0, 1.0);
  return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, c * 12.92,
             lessThanEqual(c, vec3(0.0031308)));
}
float blurSigma(float q, float focus, float strength, float width) {
  return strength * max(abs(q - focus) - width, 0.0) / (1.0 - width);
}`;

const SHADERS = {
  linear: `uniform sampler2D uSource;
void main() {
  outputColor = vec4(toLinear(texelFetch(uSource, ivec2(gl_FragCoord.xy), 0).rgb), 1.0);
}`,

  pack: `uniform sampler2D uSource;
uniform sampler2D uGeometry;
uniform float uFocus, uStrength, uWidth;
uniform float uRadii[20];
uniform int uRole, uIndex;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float q = texelFetch(uGeometry, p, 0).r;
  bool selected = uRole == 0 ? q < uFocus - uWidth : q > uFocus + uWidth;
  float sigma = blurSigma(q, uFocus, uStrength, uWidth);
  int lower = 0;
  for (int i = 1; i < 20; ++i) if (sigma >= uRadii[i]) lower = i;
  lower = min(lower, 18);
  float blend = clamp((sigma - uRadii[lower]) /
                      max(uRadii[lower + 1] - uRadii[lower], 1e-7), 0.0, 1.0);
  float weight = (lower == uIndex ? 1.0 - blend : 0.0) +
                 (lower + 1 == uIndex ? blend : 0.0);
  weight *= selected ? 1.0 : 0.0;
  // Premultiplication keeps missing coverage from becoming a dark silhouette.
  outputColor = vec4(texelFetch(uSource, p, 0).rgb * weight, weight);
}`,

  gaussian: `uniform sampler2D uField;
uniform float uWeights[129];
uniform float uSigma, uNormalization;
uniform int uRadius, uAxis;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  ivec2 limit = textureSize(uField, 0) - 1;
  ivec2 direction = uAxis == 0 ? ivec2(1, 0) : ivec2(0, 1);
  vec4 sum = vec4(0.0);
  for (int i = -uRadius; i <= uRadius; ++i) {
    float weight;
    if (uRadius <= 128) weight = uWeights[abs(i)];
    else {
      float offset = float(i);
      weight = exp(-offset * offset / (2.0 * uSigma * uSigma)) * uNormalization;
    }
    sum += texelFetch(uField, clamp(p + i * direction, ivec2(0), limit), 0) * weight;
  }
  outputColor = sum;
}`,

  add: `uniform sampler2D uField, uAccum;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  outputColor = texelFetch(uField, p, 0) + texelFetch(uAccum, p, 0);
}`,

  area: `uniform sampler2D uField;
uniform vec2 uDestinationSize;
void main() {
  vec2 sourceSize = vec2(textureSize(uField, 0));
  vec2 ratio = sourceSize / uDestinationSize;
  vec2 low = floor(gl_FragCoord.xy) * ratio;
  vec2 high = low + ratio;
  ivec2 first = ivec2(floor(low)), last = ivec2(ceil(high));
  vec4 sum = vec4(0.0);
  // Fractional edge weights reproduce area resampling when dimensions are odd.
  for (int y = first.y; y < last.y; ++y) {
    float wy = max(0.0, min(high.y, float(y + 1)) - max(low.y, float(y)));
    for (int x = first.x; x < last.x; ++x) {
      float wx = max(0.0, min(high.x, float(x + 1)) - max(low.x, float(x)));
      sum += texelFetch(uField, ivec2(x, y), 0) * (wx * wy);
    }
  }
  outputColor = sum / (ratio.x * ratio.y);
}`,

  resize: `uniform sampler2D uField;
uniform vec2 uDestinationSize;
void main() {
  ivec2 sourceSize = textureSize(uField, 0);
  vec2 p = gl_FragCoord.xy * vec2(sourceSize) / uDestinationSize - 0.5;
  ivec2 low = ivec2(floor(p)), high = low + 1;
  vec2 blend = fract(p);
  low = clamp(low, ivec2(0), sourceSize - 1);
  high = clamp(high, ivec2(0), sourceSize - 1);
  vec4 top = mix(texelFetch(uField, low, 0), texelFetch(uField, ivec2(high.x, low.y), 0), blend.x);
  vec4 bottom = mix(texelFetch(uField, ivec2(low.x, high.y), 0), texelFetch(uField, high, 0), blend.x);
  // Manual interpolation needs no OES_texture_float_linear extension.
  outputColor = mix(top, bottom, blend.y);
}`,

  base: `uniform sampler2D uSource, uGeometry, uFar, uBackground;
uniform float uFocus, uWidth;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float q = texelFetch(uGeometry, p, 0).r;
  bool far = q < uFocus - uWidth;
  bool near = q > uFocus + uWidth;
  vec4 accumulated = texelFetch(uFar, p, 0);
  vec3 color = accumulated.rgb / max(accumulated.a, 1e-6);
  float alpha = far ? 1.0 : clamp(accumulated.a, 0.0, 1.0);
  vec3 farImage = color * alpha + texelFetch(uBackground, p, 0).rgb * (1.0 - alpha);
  outputColor = vec4(!far && !near ? texelFetch(uSource, p, 0).rgb : farImage, 1.0);
}`,

  present: `uniform sampler2D uBase, uNear, uSource;
uniform int uCopy;
void main() {
  ivec2 size = textureSize(uSource, 0);
  ivec2 p = ivec2(int(gl_FragCoord.x), size.y - 1 - int(gl_FragCoord.y));
  if (uCopy == 1) {
    outputColor = vec4(texelFetch(uSource, p, 0).rgb, 1.0);
    return;
  }
  vec4 accumulated = texelFetch(uNear, p, 0);
  vec3 color = accumulated.rgb / max(accumulated.a, 1e-6);
  float alpha = clamp(accumulated.a, 0.0, 1.0);
  vec3 result = texelFetch(uBase, p, 0).rgb * (1.0 - alpha) + color * alpha;
  outputColor = vec4(toEncoded(result), 1.0);
}`,
};

const INTEGER_UNIFORMS = new Set(["uRole", "uIndex", "uRadius", "uAxis", "uCopy"]);
const f32 = Math.fround;

function finite(value, name, low, high) {
  if (typeof value !== "number" || !Number.isFinite(value) || value < low || value > high)
    throw new Error(`${name} must be a finite number in [${low}, ${high}].`);
}

function range(values, count, name) {
  if (!(values instanceof Float32Array) || values.length !== count)
    throw new Error(`${name} must be a source-sized Float32Array.`);
  let min = 1, max = 0;
  for (const value of values) {
    if (!Number.isFinite(value) || value < 0 || value > 1)
      throw new Error(`${name} must contain normalized inverse depths in [0,1].`);
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  return { min, max };
}

// Exported numerical helpers make the basis/kernel convention inspectable.
export function radiusKnots(maximum) {
  finite(maximum, "maximum blur", 0, 8192);
  const radii = new Float32Array(LEVELS);
  for (let i = 0; i < LEVELS; ++i) {
    if (maximum <= 64) {
      const root = f32(Math.sqrt(maximum) * i / (LEVELS - 1));
      radii[i] = f32(root * root);
    } else if (i > 0) {
      radii[i] = 0.25 * Math.pow(maximum / 0.25, (i - 1) / (LEVELS - 2));
    }
  }
  return radii;
}

function sigmaAt(q, focus, strength, width) {
  return f32(f32(strength * f32(Math.max(f32(Math.abs(f32(q - focus)) - width), 0))) / f32(1 - width));
}

function maximumSigma(bounds, focus, strength, width) {
  return Math.max(sigmaAt(bounds.min, focus, strength, width), sigmaAt(bounds.max, focus, strength, width));
}

export function gaussianKernel(sigma) {
  finite(sigma, "Gaussian sigma", 0, 8192);
  if (sigma <= 0.03) return { radius: 0, weights: new Float32Array([1]) };
  // OpenCV's float-image automatic kernel covers approximately four sigma.
  const radius = Math.floor((Math.round(sigma * 8 + 1) | 1) / 2);
  const weights = new Float32Array(radius + 1);
  let sum = 1;
  const values = [1];
  for (let i = 1; i <= radius; ++i) {
    values[i] = Math.exp(-i * i / (2 * sigma * sigma));
    sum += 2 * values[i];
  }
  for (let i = 0; i <= radius; ++i) weights[i] = values[i] / sum;
  return { radius, weights, normalization: 1 / sum };
}

/**
 * Photo contract: rgba is encoded RGBA8 (ImageData also accepted); depth is raw
 * normalized inverse depth. geometry/backgroundDepth are normalized Float32
 * fields. background is linear-light RGBA Float32, alpha conventionally one.
 * Omitted prepared fields give an unrefined fallback for small synthetic tests.
 */
export class RefocusRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", {
      alpha: false, antialias: false, depth: false, stencil: false,
      premultipliedAlpha: false, preserveDrawingBuffer: true, powerPreference: "high-performance",
    });
    if (!this.gl || !this.gl.getExtension("EXT_color_buffer_float"))
      throw new Error("This demo needs WebGL 2 with floating-point color buffers. Try an up-to-date desktop browser with hardware acceleration enabled.");
    this.programs = {};
    this.resources = [];
    this.small = new Map();
    this.completionPixel = new Uint8Array(4);
    const gl = this.gl;
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.DITHER);  // Preserve exact zero-blur bytes rather than dithering them.
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    for (const [name, fragment] of Object.entries(SHADERS))
      this.programs[name] = this._program(HEADER + fragment);
    this._lost = (event) => {
      event.preventDefault();
      this.lost = true;
      canvas.dispatchEvent(new CustomEvent("refocus-error", { detail: "The browser lost its graphics context. Reload the demo to restore it." }));
    };
    canvas.addEventListener("webglcontextlost", this._lost);
  }

  _program(fragment) {
    const gl = this.gl;
    const compile = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        const message = gl.getShaderInfoLog(shader);
        gl.deleteShader(shader);
        throw new Error(`Refocus shader could not compile: ${message}`);
      }
      return shader;
    };
    const vertex = compile(gl.VERTEX_SHADER, VERTEX);
    const pixel = compile(gl.FRAGMENT_SHADER, fragment);
    const program = gl.createProgram();
    gl.attachShader(program, vertex);
    gl.attachShader(program, pixel);
    gl.linkProgram(program);
    gl.deleteShader(vertex);
    gl.deleteShader(pixel);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS))
      throw new Error(`Refocus shader could not link: ${gl.getProgramInfoLog(program)}`);
    return { program, locations: new Map() };
  }

  _location(program, name) {
    if (!program.locations.has(name))
      program.locations.set(name, this.gl.getUniformLocation(program.program, name));
    return program.locations.get(name);
  }

  _texture(width, height, format, data = null, renderable = false) {
    const gl = this.gl;
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const single = format === gl.R32F;
    const bytes = format === gl.RGBA8;
    gl.texImage2D(gl.TEXTURE_2D, 0, format, width, height, 0,
                  single ? gl.RED : gl.RGBA, bytes ? gl.UNSIGNED_BYTE : gl.FLOAT, data);
    const target = { texture, width, height, framebuffer: null };
    if (renderable) {
      target.framebuffer = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
        throw new Error("The browser could not create a floating-point render target.");
    }
    this.resources.push(target);
    return target;
  }

  _draw(name, target, samplers, uniforms = {}) {
    const gl = this.gl;
    const program = this.programs[name];
    gl.useProgram(program.program);
    gl.bindVertexArray(this.vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.framebuffer : null);
    gl.viewport(0, 0, target ? target.width : this.width, target ? target.height : this.height);
    let unit = 0;
    for (const [key, field] of Object.entries(samplers)) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, field.texture);
      gl.uniform1i(this._location(program, key), unit++);
    }
    for (const [key, value] of Object.entries(uniforms)) {
      const location = this._location(program, key);
      if (typeof value === "number") {
        if (INTEGER_UNIFORMS.has(key)) gl.uniform1i(location, value);
        else gl.uniform1f(location, value);
      } else if (key === "uDestinationSize") gl.uniform2fv(location, value);
      else gl.uniform1fv(location, value);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  _clear(target) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  _finish() {
    const gl = this.gl;
    gl.finish();
    // Chrome may return from finish() before its GPU process completes the work.
    // A one-pixel readback provides a measured completion barrier without copying the whole image.
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, this.completionPixel);
  }

  _releasePhoto() {
    const gl = this.gl;
    for (const resource of this.resources) {
      if (resource.framebuffer) gl.deleteFramebuffer(resource.framebuffer);
      gl.deleteTexture(resource.texture);
    }
    this.resources = [];
    this.small.clear();
    this.depth = null;
  }

  setPhoto({ width, height, rgba, depth, geometry = depth, background, backgroundDepth = geometry }) {
    if (this.lost || this.gl.isContextLost()) throw new Error("The graphics context was lost; reload the demo.");
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1)
      throw new Error("Photo dimensions must be positive integers.");
    const gl = this.gl;
    const maximum = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    if (width > maximum || height > maximum) throw new Error(`This browser supports photos up to ${maximum} pixels on each side.`);
    if (typeof ImageData !== "undefined" && rgba instanceof ImageData) {
      if (rgba.width !== width || rgba.height !== height) throw new Error("ImageData dimensions do not match the photo.");
      rgba = rgba.data;
    }
    const count = width * height;
    if (!(rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray) || rgba.length !== count * 4)
      throw new Error("rgba must contain four encoded bytes per pixel.");
    range(depth, count, "depth");
    const geometryRange = range(geometry, count, "geometry");
    const backgroundRange = range(backgroundDepth, count, "backgroundDepth");
    if (background === undefined) {
      background = new Float32Array(count * 4);
      for (let i = 0; i < background.length; ++i) {
        const value = rgba[i] / 255;
        background[i] = i % 4 === 3 ? 1 : value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
      }
    }
    if (!(background instanceof Float32Array) || background.length !== count * 4)
      throw new Error("background must contain four linear-light floats per pixel.");
    for (const value of background) if (!Number.isFinite(value) || value < 0 || value > 1)
      throw new Error("background colors must be finite linear-light values in [0,1].");
    this._releasePhoto();
    this.width = width;
    this.height = height;
    this.depth = depth;
    this.geometryRange = geometryRange;
    this.backgroundRange = backgroundRange;
    this.canvas.width = width;
    this.canvas.height = height;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    this.source = this._texture(width, height, gl.RGBA8, new Uint8Array(rgba.buffer, rgba.byteOffset, rgba.byteLength));
    this.geometry = this._texture(width, height, gl.R32F, geometry);
    this.background = this._texture(width, height, gl.RGBA32F, background);
    this.linear = this._texture(width, height, gl.RGBA32F, null, true);
    for (const name of ["packed", "horizontal", "vertical", "accumA", "accumB", "base"])
      this[name] = this._texture(width, height, gl.RGBA32F, null, true);
    this._draw("linear", this.linear, { uSource: this.source });
    if (gl.getError() !== gl.NO_ERROR) throw new Error("The browser could not upload this photo to graphics memory.");
    return this;
  }

  _gaussian(field, sigma) {
    if (sigma <= 0.03) return field;
    let scale = 1;
    while (sigma / scale > 32 && Math.floor(Math.min(this.width, this.height) / (scale * 2)) >= 4) scale *= 2;
    const kernel = gaussianKernel(sigma / scale);
    let horizontal = this.horizontal, vertical = this.vertical;
    if (scale > 1) {
      if (!this.small.has(scale)) {
        const width = Math.max(1, Math.floor(this.width / scale));
        const height = Math.max(1, Math.floor(this.height / scale));
        this.small.set(scale, {
          packed: this._texture(width, height, this.gl.RGBA32F, null, true),
          horizontal: this._texture(width, height, this.gl.RGBA32F, null, true),
          vertical: this._texture(width, height, this.gl.RGBA32F, null, true),
        });
      }
      const small = this.small.get(scale);
      this._draw("area", small.packed, { uField: field }, { uDestinationSize: [small.packed.width, small.packed.height] });
      field = small.packed;
      horizontal = small.horizontal;
      vertical = small.vertical;
    }
    const uniforms = {
      uRadius: kernel.radius, uWeights: kernel.weights.subarray(0, 129),
      uSigma: sigma / scale, uNormalization: kernel.normalization,
    };
    this._draw("gaussian", horizontal, { uField: field }, { ...uniforms, uAxis: 0 });
    this._draw("gaussian", vertical, { uField: horizontal }, { ...uniforms, uAxis: 1 });
    if (scale > 1) {
      this._draw("resize", this.vertical, { uField: vertical }, { uDestinationSize: [this.width, this.height] });
      return this.vertical;
    }
    return vertical;
  }

  _scatter(role, controls, radii) {
    let previous = this.accumA, next = this.accumB;
    this._clear(previous);
    const selected = role === 0 ? this.geometryRange.min < controls.focus - controls.focusWidth
                               : this.geometryRange.max > controls.focus + controls.focusWidth;
    if (!selected) return previous;
    for (let index = 0; index < LEVELS; ++index) {
      this._draw("pack", this.packed, { uSource: this.linear, uGeometry: this.geometry }, {
        uFocus: controls.focus, uStrength: controls.strength, uWidth: controls.focusWidth,
        uRadii: radii, uRole: role, uIndex: index,
      });
      const blurred = this._gaussian(this.packed, radii[index]);
      this._draw("add", next, { uField: blurred, uAccum: previous });
      [previous, next] = [next, previous];
    }
    return previous;
  }

  render({ focus, strength = 7, focusWidth = 0.015 }) {
    if (!this.depth) throw new Error("Load a photo before rendering.");
    if (this.lost || this.gl.isContextLost()) throw new Error("The graphics context was lost; reload the demo.");
    finite(focus, "focus", 0, 1);
    finite(strength, "strength", 0, 8192);
    finite(focusWidth, "focus width", 0, 1);
    const controls = { focus: f32(focus), strength: f32(strength), focusWidth: f32(focusWidth) };
    const copy = () => {
      this._draw("present", null, { uSource: this.source }, { uCopy: 1 });
      this._finish();
    };
    if (controls.strength === 0 || controls.focusWidth === 1) { copy(); return; }
    const maximum = maximumSigma(this.geometryRange, controls.focus, controls.strength, controls.focusWidth);
    if (maximum < 0.01) { copy(); return; }
    const radii = radiusKnots(maximum);
    const far = this._scatter(0, controls, radii);
    const backgroundSigma = maximumSigma(this.backgroundRange, controls.focus, controls.strength, controls.focusWidth);
    const background = this._gaussian(this.background, backgroundSigma);
    this._draw("base", this.base, {
      uSource: this.linear, uGeometry: this.geometry, uFar: far, uBackground: background,
    }, { uFocus: controls.focus, uWidth: controls.focusWidth });
    const near = this._scatter(1, controls, radii);
    this._draw("present", null, { uBase: this.base, uNear: near, uSource: this.source }, { uCopy: 0 });
    this._finish();
    return this;
  }

  sampleFocus(x, y) {
    if (!this.depth || !Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < 0 || x >= this.width || y >= this.height)
      throw new Error("Focus coordinates must be integer pixels inside the photo.");
    const center = this.depth[y * this.width + x];
    const values = [];
    for (let sy = Math.max(0, y - 2); sy < Math.min(this.height, y + 3); ++sy) {
      for (let sx = Math.max(0, x - 2); sx < Math.min(this.width, x + 3); ++sx) {
        const value = this.depth[sy * this.width + sx];
        if (Math.abs(value - center) <= 0.01) values.push(value);
      }
    }
    values.sort((a, b) => a - b);
    const middle = Math.floor(values.length / 2);
    return values.length % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
  }

  readPixels() {
    const gl = this.gl;
    const bytes = new Uint8Array(this.width * this.height * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.readPixels(0, 0, this.width, this.height, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
    const output = new Uint8ClampedArray(bytes.length);
    const stride = this.width * 4;
    for (let y = 0; y < this.height; ++y)
      output.set(bytes.subarray((this.height - 1 - y) * stride, (this.height - y) * stride), y * stride);
    return new ImageData(output, this.width, this.height);
  }

  dispose() {
    this._releasePhoto();
    for (const program of Object.values(this.programs)) this.gl.deleteProgram(program.program);
    this.gl.deleteVertexArray(this.vao);
    this.canvas.removeEventListener("webglcontextlost", this._lost);
  }
}
