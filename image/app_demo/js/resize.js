// Bilinear resize exactly like Pillow's Image.resize(..., BILINEAR), which is what torchvision's Resize
// (training) and training/detector.py use, so the browser feeds the models the very same pixels as Python.
// canvas.drawImage resizes with its own filters, which moved detection scores by ~5 points on average.
//
// A port of Pillow's src/libImaging/Resample.c for 8-bit images: a horizontal pass, then a vertical one,
// each with 22-bit fixed-point weights and rounding to 0..255 in between.

const PRECISION_BITS = 22;
const ONE = 2 ** PRECISION_BITS;

// Weights of the triangle (bilinear) filter for every output pixel along one axis
function precomputeCoeffs(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1); // when shrinking, the filter widens: antialiasing
  const support = filterscale;            // the triangle filter has support 1
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kk = new Float64Array(outSize * ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    const ss = 1 / filterscale;
    const xmin = Math.max(Math.trunc(center - support + 0.5), 0);
    const xmax = Math.min(Math.trunc(center + support + 0.5), inSize) - xmin;
    const w = new Float64Array(xmax);
    let ww = 0;
    for (let x = 0; x < xmax; x++) {
      const t = Math.abs((x + xmin - center + 0.5) * ss);
      w[x] = t < 1 ? 1 - t : 0;
      ww += w[x];
    }
    for (let x = 0; x < xmax; x++) {
      const k = ww !== 0 ? w[x] / ww : w[x];
      kk[xx * ksize + x] = Math.trunc(k < 0 ? -0.5 + k * ONE : 0.5 + k * ONE);
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { ksize, bounds, kk };
}

function clip8(v) {
  return Math.min(255, Math.max(0, Math.floor(v / ONE)));
}

// One pass along x (horizontal) or y, on RGBA pixels; alpha is set to 255 like Pillow's RGB
function resamplePass(src, width, height, outSize, horizontal) {
  const { ksize, bounds, kk } = precomputeCoeffs(horizontal ? width : height, outSize);
  const outW = horizontal ? outSize : width;
  const outH = horizontal ? height : outSize;
  const out = new Uint8ClampedArray(outW * outH * 4);
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const i = horizontal ? x : y;
      const min = bounds[i * 2];
      const n = bounds[i * 2 + 1];
      let r = ONE / 2, g = ONE / 2, b = ONE / 2;
      for (let j = 0; j < n; j++) {
        const k = kk[i * ksize + j];
        const s = horizontal ? (y * width + min + j) * 4 : ((min + j) * width + x) * 4;
        r += src[s] * k;
        g += src[s + 1] * k;
        b += src[s + 2] * k;
      }
      const o = (y * outW + x) * 4;
      out[o] = clip8(r);
      out[o + 1] = clip8(g);
      out[o + 2] = clip8(b);
      out[o + 3] = 255;
    }
  }
  return out;
}

// The image's own pixels, read once per image (both models resize from them)
let sourceCache = null; // { src, width, height, data }
function sourcePixels(img) {
  const width = img.naturalWidth;
  const height = img.naturalHeight;
  if (sourceCache?.src !== img.src || sourceCache.width !== width || sourceCache.height !== height) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0); // same size: no filtering
    sourceCache = { src: img.src, width, height, data: ctx.getImageData(0, 0, width, height).data };
  }
  return sourceCache;
}

// Returns an ImageData of the image resized to width x height, pixel for pixel as Pillow would
function resizeLikePillow(img, width, height) {
  const source = sourcePixels(img);
  let data = source.data;
  let w = source.width;
  if (width !== w) {
    data = resamplePass(data, w, source.height, width, true);
    w = width;
  }
  if (height !== source.height) data = resamplePass(data, w, source.height, height, false);
  else if (data === source.data) data = new Uint8ClampedArray(data); // unchanged size: a copy
  return new ImageData(data, width, height);
}
