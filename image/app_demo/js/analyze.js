ort.env.wasm.numThreads = 1;

const sessions = new Map(); // name -> Promise<{ session, config }>

// Load the model and its preprocessing config once, then reuse it
function loadModel(name) {
  if (!sessions.has(name)) {
    const promise = (async () => {
      const response = await fetch(`models/${name}.json`);
      if (!response.ok) throw new Error(`models/${name}.json not found (${response.status})`);
      const config = await response.json();
      const session = await ort.InferenceSession.create(`models/${name}.onnx`, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      return { session, config };
    })();
    promise.catch(() => sessions.delete(name)); // allow a retry after a failure
    sessions.set(name, promise);
  }
  return sessions.get(name);
}

// Same as eval_transform in common.py: Resize((size, size)), ToTensor, Normalize(mean, std).
// The whole image is resized, nothing is cropped; a non-square image gets stretched to a square.
// Needs js/resize.js, which resizes exactly like Pillow does in Python.
function preprocess(img, config) {
  const size = config.img_size;
  const pixels = resizeLikePillow(img, size, size);
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  canvas.getContext("2d").putImageData(pixels, 0, 0);
  const rgba = pixels.data;

  // RGBA interleaved -> RGB planes (NCHW), scaled to [0, 1] and normalized
  const plane = size * size;
  const data = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      data[c * plane + i] = (rgba[i * 4 + c] / 255 - config.mean[c]) / config.std[c];
    }
  }
  // The canvas is exactly what the model sees, kept to draw the patches
  return { tensor: new ort.Tensor("float32", data, [1, 3, size, size]), canvas };
}

// A saliency map as grid*grid values scaled to [0, 1] (row-major, top-left patch first).
// Everything above the 98th percentile counts as 1, so a few extreme patches don't wash out the rest.
function normalizeSaliency(output) {
  const values = Array.from(output.data);
  const sorted = [...values].sort((a, b) => a - b);
  const min = sorted[0];
  const range = sorted[Math.floor(0.98 * (sorted.length - 1))] - min || 1;
  return values.map((v) => Math.min(1, (v - min) / range));
}

// How typical the image is of the training images, from the Gaussian mixture log-likelihood:
// known = at or above the threshold; percentile = share of the real validation images that score lower
function typicalityOf(logLikelihood, { threshold, validation_scores: reference }) {
  const lower = reference.filter((s) => s < logLikelihood).length;
  return { logLikelihood, threshold, known: logLikelihood >= threshold, percentile: lower / reference.length };
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((x) => x / sum);
}

// target: index of the class whose evidence map to compute, -1 = the predicted class.
// Returns {
//   predictions: [{ label, index, prob }] sorted by probability, ms: inference time,
//   modelInput: canvas with the img_size x img_size image the model saw,
//   saliency: { method, grid, values } or null for models exported without it (same for every class),
//   classSaliency: { method, grid, index, values } for the target class, or null for older models,
//   segmentation: { groups, grid, layer, probs: [group][row][col], shares: per group, ... } or null,
//   typicality: { logLikelihood, threshold, known, percentile } or null without a Gaussian mixture
// }
async function classify(img, name, target = -1) {
  const { session, config } = await loadModel(name);
  const { tensor, canvas } = preprocess(img, config);
  const feeds = { [config.input_name]: tensor };
  const classInfo = config.class_saliency;
  if (classInfo) {
    feeds[classInfo.target_name] = new ort.Tensor("int64", BigInt64Array.from([BigInt(target)]), [1]);
  }

  const start = performance.now();
  const outputs = await session.run(feeds);
  const ms = performance.now() - start;

  const probs = softmax(Array.from(outputs[config.output_name].data));
  const predictions = config.classes
    .map((label, index) => ({ label, index, prob: probs[index] }))
    .sort((a, b) => b.prob - a.prob);

  const info = config.saliency;
  const saliency = info && outputs[info.output_name]
    ? {
        method: info.method,
        grid: info.grid,
        values: normalizeSaliency(outputs[info.output_name]),
      }
    : null;

  const classSaliency = classInfo && outputs[classInfo.output_name]
    ? {
        method: classInfo.method,
        grid: classInfo.grid,
        index: target >= 0 ? target : predictions[0].index,
        values: normalizeSaliency(outputs[classInfo.output_name]),
      }
    : null;

  // What each patch shows: probabilities [group][row][col], and the share of the image of each group
  const segInfo = config.segmentation;
  let segmentation = null;
  if (segInfo && outputs[segInfo.output_name]) {
    const probs = outputs[segInfo.output_name].data;
    const n = segInfo.grid * segInfo.grid;
    segmentation = {
      ...segInfo,
      probs,
      shares: segInfo.groups.map((g, i) => probs.subarray(i * n, (i + 1) * n).reduce((a, b) => a + b, 0) / n),
    };
  }

  const mixture = config.gaussian_mixture;
  const typicality = mixture && outputs[mixture.output_name]
    ? typicalityOf(outputs[mixture.output_name].data[0], mixture)
    : null;
  return { predictions, ms, modelInput: canvas, saliency, classSaliency, segmentation, typicality };
}
