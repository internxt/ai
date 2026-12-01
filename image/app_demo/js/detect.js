let detectorPromise = null;

function loadDetector() {
  if (!detectorPromise) {
    detectorPromise = (async () => {
      const response = await fetch("models/yolos_tiny.json");
      if (!response.ok) throw new Error(`models/yolos_tiny.json not found (${response.status})`);
      const config = await response.json();
      const session = await ort.InferenceSession.create("models/yolos_tiny.onnx", {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      return { session, config };
    })();
    detectorPromise.catch(() => { detectorPromise = null; });
  }
  return detectorPromise;
}

function detectorInputSize(width, height, config) {
  const scale = Math.min(config.shortest_edge / Math.min(width, height),
                         config.longest_edge / Math.max(width, height));
  return [Math.round(width * scale), Math.round(height * scale)];
}

async function detectObjects(img) {
  const { session, config } = await loadDetector();
  const width = img.naturalWidth;
  const height = img.naturalHeight;
  const [w, h] = detectorInputSize(width, height, config);

  const rgba = resizeLikePillow(img, w, h).data;
  const plane = w * h;
  const data = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      data[c * plane + i] = (rgba[i * 4 + c] / 255 - config.mean[c]) / config.std[c];
    }
  }

  const start = performance.now();
  const outputs = await session.run({ [config.input_name]: new ort.Tensor("float32", data, [1, 3, h, w]) });
  const ms = performance.now() - start;

  const logits = outputs[config.logits_name];
  const boxes = outputs[config.boxes_name].data;
  const [, queries, n] = logits.dims;
  const objects = [];
  for (let q = 0; q < queries; q++) {
    const row = logits.data.subarray(q * n, (q + 1) * n);
    const max = Math.max(...row);
    let sum = 0;
    let best = 0;
    for (let c = 0; c < n; c++) {
      sum += Math.exp(row[c] - max);
      if (c < n - 1 && row[c] > row[best]) best = c;
    }
    const score = Math.exp(row[best] - max) / sum;
    const label = config.labels[best];
    if (score < config.threshold || label === "N/A") continue;
    const [cx, cy, bw, bh] = boxes.subarray(q * 4, q * 4 + 4);
    objects.push({
      label,
      score,
      box: [(cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height],
    });
  }
  objects.sort((a, b) => b.score - a.score);
  return { objects, ms };
}
