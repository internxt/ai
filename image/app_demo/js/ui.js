const ui = Object.fromEntries([...document.querySelectorAll("[id]")].map((e) => [e.id, e]));

const GAP = 3;
const TARGET = 448;
const ATTENTION = "attention";

let currentUrl = null;
let currentFile = null;
let analysisId = 0;
let detection = null;
let drawnObjects = null;
let explanation = null;
let segmentation = null;
const hover = { patches: null, seg: null };

const percent = (p, digits = 0) => `${(p * 100).toFixed(digits)}%`;
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const textColor = () => getComputedStyle(document.body).color;
const rowCol = (i, grid) => `row ${Math.floor(i / grid) + 1}, col ${(i % grid) + 1}`;
const ofValidation = (p) => `${p >= 1 ? "all" : percent(p)} of the real validation images`;
const formatFactor = (f) => (f >= 1000 ? "×1000+" : `×${f < 10 ? f.toFixed(1) : f.toFixed(0)}`);
const groupVar = (g, groups) => (g === groups.length - 1 ? "--g-other" : `--g${g}`);

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function setStatus(text, error = false) {
  ui.status.textContent = text;
  ui.status.classList.toggle("error", error);
}

function formatBytes(bytes) {
  const units = ["B", "KB", "MB", "GB"];
  let i = 0;
  while (bytes >= 1024 && i < units.length - 1) { bytes /= 1024; i++; }
  return `${bytes.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}

function countLabels(objects) {
  const counts = new Map();
  objects.forEach((o) => counts.set(o.label, (counts.get(o.label) ?? 0) + 1));
  return [...counts].map(([label, n]) => (n > 1 ? `${label} ×${n}` : label)).join(", ");
}

function barItems(items) {
  return items.map(({ label, prob }) => el("li", {},
    el("span", {}, label),
    el("meter", { min: 0, max: 1, value: prob }),
    el("span", { className: "prob" }, percent(prob, 1))));
}

function radioPills(container, name, options, onSelect) {
  container.replaceChildren(...options.map(([value, ...content]) => {
    const input = el("input", { type: "radio", name, value: String(value) });
    input.addEventListener("change", () => onSelect(value));
    return el("label", {}, input, ...content);
  }));
}

function checkPill(container, value) {
  container.querySelector(`input[value="${value}"]`).checked = true;
}

function setupCanvas(canvas, width, height) {
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.maxWidth = `${width}px`;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.imageSmoothingQuality = "high";
  return ctx;
}

function showTip(e, text) {
  ui.tip.textContent = text;
  ui.tip.hidden = false;
  const x = Math.min(e.clientX + 12, window.innerWidth - ui.tip.offsetWidth - 8);
  ui.tip.style.left = `${Math.max(8, x)}px`;
  ui.tip.style.top = `${e.clientY + 16}px`;
}

function resetResult() {
  ui.result.hidden = ui.bayes.hidden = ui.explain.hidden = ui.seg.hidden = ui.tip.hidden = true;
  ui.predictions.replaceChildren();
  ui.mapOptions.replaceChildren();
  explanation = segmentation = null;
  analysisId++;
}

function showTypicality(typicality) {
  ui.typicality.hidden = !typicality;
  if (!typicality) return;
  const { known, percentile } = typicality;
  ui.typicality.classList.toggle("unknown", !known);
  ui.typicality.textContent = known
    ? `✓ Looks like the training images: more typical than ${ofValidation(percentile)}.`
    : `⚠︎ Doesn't look like any of the training images: less typical than ${ofValidation(1 - percentile)}. ` +
      "The head still has to pick one class, so the probabilities below are not reliable.";
}

function showResult({ predictions, ms, typicality }, modelLabel) {
  const unknown = Boolean(typicality && !typicality.known);
  ui.topLabel.textContent = unknown ? `None of the ${predictions.length} classes` : predictions[0].label;
  ui.topLabel.classList.toggle("unknown", unknown);
  ui.result.classList.toggle("unknown", unknown);
  showTypicality(typicality);
  ui.predictions.replaceChildren(...barItems(predictions));
  ui.resultMeta.textContent = `${modelLabel} · ${ms.toFixed(1)} ms` + (typicality
    ? ` · Gaussian mixture log p(x) = ${typicality.logLikelihood.toFixed(1)} (threshold ${typicality.threshold.toFixed(1)})`
    : "");
  ui.result.hidden = false;
}

async function detectionFor(file) {
  if (detection?.file !== file) detection = { file, ...(await detectObjects(ui.preview)) };
  return detection;
}

async function showBayes(output, name) {
  const [net, found] = await Promise.all([loadBayesNet(), detectionFor(currentFile)]);
  const byLabel = new Map(output.predictions.map((p) => [p.label, p.prob]));
  if (net.classes.some((c) => !byLabel.has(c))) throw new Error("the network and the model have different classes");
  const posterior = bayesPosterior(net, {
    vitProbs: net.classes.map((c) => byLabel.get(c)),
    objects: found.objects,
    segmentation: output.segmentation,
    typical: output.typicality ? output.typicality.known : null,
    model: name,
  });
  const top = posterior.ranking[0];
  ui.bayesTop.textContent = top.label;
  ui.bayesTop.classList.toggle("none", top.none);
  ui.bayesList.replaceChildren(...barItems(posterior.ranking));

  const domain = explainDomain(posterior);
  ui.domainLine.hidden = !domain;
  if (domain) {
    ui.domainLine.textContent = `One of the classes at all? ${percent(domain.pKnown, 1)}: the Gaussian ` +
      `mixture finds the image ${domain.typical ? "typical" : "atypical"}, which favors ` +
      (domain.factor > 1 ? `the classes ${formatFactor(domain.factor)}` : `none ${formatFactor(1 / domain.factor)}`) +
      ". The ViT, the objects and the scene only say which class.";
  }
  const [first, second] = posterior.ranking.filter((r) => !r.none);
  ui.whyTitle.textContent = `Which class: why ${first.label} rather than ${second.label}`;
  ui.why.tBodies[0].replaceChildren(...explainClasses(net, posterior, first.label, second.label)
    .map(({ name: evidence, state, factor }) => {
      const favors = Math.abs(Math.log(factor)) < Math.log(1.05) ? "neither"
        : factor > 1 ? `${first.label} ${formatFactor(factor)}` : `${second.label} ${formatFactor(1 / factor)}`;
      return el("tr", {}, ...[evidence, state, favors].map((text) => el("td", {}, text)));
    }));

  drawnObjects = { objects: found.objects, used: new Set(net.nodes.flatMap((n) => n.labels)) };
  drawObjects();
  const list = found.objects.length ? countLabels(found.objects) : "nothing";
  ui.objectsCaption.textContent =
    `Objects found by YOLOS-tiny, a ViT detector trained on COCO (${found.ms.toFixed(0)} ms): ${list}. ` +
    "Blue boxes are evidence for the network, gray ones are not used. COCO has no race cars or monkeys, so " +
    "those come out as trucks, motorcycles, bears or dogs; the network learned that from the training images.";
  ui.objectsCanvas.setAttribute("aria-label", `Detected objects: ${list}.`);
  const scene = net.scene?.[name];
  ui.bayesNote.textContent =
    "How the network decides: whether the image is one of the classes at all comes from the Gaussian " +
    `mixture (prior: ${percent(net.p_none)} of images are none); which class comes from the ViT, ` +
    `${net.nodes.length} object nodes` +
    (scene && output.segmentation ? ` and ${scene.nodes.length} scene nodes (how much of the image is ${scene.groups.join(", ")}, from the segmentation below)` : "") +
    ", with probability tables counted on the training images. The ViT counts with weight " +
    `${net.weights.vit} (its own probabilities are too soft), the objects with ${net.weights.objects}` +
    (scene ? ` and the scene with ${net.weights.scene}` : "") +
    " (the ViT already sees them), all fitted on the validation images.";
  ui.bayes.hidden = false;
}

function drawObjects() {
  if (!drawnObjects) return;
  const { objects, used } = drawnObjects;
  const { naturalWidth: w, naturalHeight: h } = ui.preview;
  const scale = Math.min(TARGET / w, (TARGET * 1.25) / h);
  const cw = Math.round(w * scale);
  const ch = Math.round(h * scale);
  const ctx = setupCanvas(ui.objectsCanvas, cw, ch);
  ctx.drawImage(ui.preview, 0, 0, cw, ch);

  const accent = cssVar("--accent");
  ctx.font = "12px sans-serif";
  ctx.lineWidth = 2;
  for (const o of [...objects].sort((a, b) => used.has(a.label) - used.has(b.label))) {
    const color = used.has(o.label) ? accent : "#808080";
    const [x0, y0, x1, y1] = o.box.map((v) => v * scale);
    ctx.strokeStyle = color;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    const text = `${o.label} ${percent(o.score)}`;
    const tw = ctx.measureText(text).width + 6;
    const tx = Math.max(0, Math.min(x0 - 1, cw - tw));
    const ty = y0 >= 16 ? y0 - 16 : Math.max(0, y0);
    ctx.fillStyle = color;
    ctx.fillRect(tx, ty, tw, 16);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, tx + 3, ty + 12);
  }
}

function showExplanation({ modelInput, saliency, classSaliency, predictions }, name) {
  if (!saliency && !classSaliency) { ui.explain.hidden = true; explanation = null; return; }
  const grid = (classSaliency ?? saliency).grid;
  const cell = Math.floor((TARGET - (grid + 1) * GAP) / grid);
  const maps = new Map();
  if (classSaliency) maps.set(classSaliency.index, classSaliency.values);
  if (saliency) maps.set(ATTENTION, saliency.values);
  explanation = {
    id: analysisId, name, modelInput, grid, cell, total: grid * cell + (grid + 1) * GAP, maps,
    labels: new Map(predictions.map((p) => [p.index, p.label])),
  };

  const size = modelInput.width;
  const px = size / grid;
  const { naturalWidth: w, naturalHeight: h } = ui.preview;
  ui.patchesCaption.textContent =
    `What the model sees: the whole ${w} × ${h} image resized to ${size} × ${size}` +
    `${w === h ? "" : " (stretched to a square)"}, cut into ${grid} × ${grid} = ${grid * grid} patches of ` +
    `${px} × ${px} px. Each patch becomes one token.`;
  ui.patchesCanvas.setAttribute("aria-label", `The analyzed image split into ${grid} × ${grid} patches.`);

  const options = classSaliency ? predictions.map((p) => [p.index, `${p.label} ${percent(p.prob)}`]) : [];
  if (saliency) options.push([ATTENTION, "any class (attention)"]);
  radioPills(ui.mapOptions, "map", options, selectMap);
  ui.mapChoice.hidden = options.length < 2;

  ui.explain.hidden = false;
  showMap(classSaliency ? classSaliency.index : ATTENTION);
}

function showMap(key) {
  const { grid, maps, labels } = explanation;
  const values = maps.get(key);
  const order = values.map((_, i) => i).sort((a, b) => values[b] - values[a]);
  const top = new Set(order.slice(0, Math.max(1, Math.round(grid * grid * 0.1))));
  Object.assign(explanation, { key, values, top });
  checkPill(ui.mapOptions, key);
  hover.patches = null;
  ui.tip.hidden = true;

  const most = order.slice(0, 5).map((i) => rowCol(i, grid)).join("; ");
  if (key === ATTENTION) {
    ui.saliencyCaption.textContent =
      "Where the model looks (attention rollout): how much the [CLS] token, the one that makes the " +
      "prediction, draws from each patch across all layers. It is the same map for every class.";
    ui.saliencyCanvas.setAttribute("aria-label", `Patches the model attends to most: ${most}.`);
  } else {
    const label = labels.get(key);
    ui.saliencyCaption.textContent =
      `Evidence for ${label} (gradient-weighted attention rollout): the same chain of attention through ` +
      `all layers, but each attention weight only counts as far as it raises the probability of ${label} ` +
      `over the other classes. Bright patches push the decision toward ${label}.`;
    ui.saliencyCanvas.setAttribute("aria-label", `Patches with the most evidence for ${label}: ${most}.`);
  }
  drawExplanation();
}

async function selectMap(key) {
  if (explanation.maps.has(key)) { showMap(key); return; }
  const { id, name, labels } = explanation;
  ui.analyze.disabled = ui.model.disabled = ui.mapChoice.disabled = true;
  setStatus(`Finding the evidence for ${labels.get(key)}…`);
  try {
    const { classSaliency } = await classify(ui.preview, name, key);
    if (explanation?.id !== id) return;
    explanation.maps.set(key, classSaliency.values);
    showMap(key);
    setStatus("");
  } catch (err) {
    console.error(err);
    if (explanation?.id !== id) return;
    showMap(explanation.key);
    setStatus(`Could not compute the map: ${err.message}`, true);
  } finally {
    ui.model.disabled = ui.mapChoice.disabled = false;
    if (explanation?.id === id) ui.analyze.disabled = false;
  }
}

function paintPatches(canvas, alpha, rings) {
  const { modelInput, grid, cell, total } = explanation;
  const ctx = setupCanvas(canvas, total, total);
  const src = modelInput.width / grid;
  const at = (i) => [GAP + (i % grid) * (cell + GAP), GAP + Math.floor(i / grid) * (cell + GAP)];
  for (let i = 0; i < grid * grid; i++) {
    const [x, y] = at(i);
    ctx.globalAlpha = alpha ? alpha(i) : 1;
    ctx.drawImage(modelInput, (i % grid) * src, Math.floor(i / grid) * src, src, src, x, y, cell, cell);
  }
  ctx.globalAlpha = 1;
  ctx.lineWidth = 2;
  for (const [indices, color] of rings) {
    ctx.strokeStyle = color;
    for (const i of indices) {
      const [x, y] = at(i);
      ctx.strokeRect(x - 1.5, y - 1.5, cell + 3, cell + 3);
    }
  }
}

function drawExplanation() {
  if (!explanation) return;
  const ring = hover.patches === null ? [] : [[[hover.patches], textColor()]];
  paintPatches(ui.patchesCanvas, null, ring);
  paintPatches(ui.saliencyCanvas, (i) => 0.12 + 0.88 * explanation.values[i],
               [[explanation.top, cssVar("--accent")], ...ring]);
}

function showSegmentation({ segmentation: seg }) {
  ui.seg.hidden = !seg || !explanation;
  if (ui.seg.hidden) { segmentation = null; return; }
  const { groups, grid, probs, shares } = seg;
  const n = grid * grid;
  const best = Array.from({ length: n }, (_, i) =>
    groups.reduce((b, _, g) => (probs[g * n + i] > probs[b * n + i] ? g : b), 0));
  segmentation = { ...seg, n, best, selected: null };
  const named = (g) => `${groups[g]} ${percent(shares[g])}`;
  const color = (g) => `var(${groupVar(g, groups)})`;

  ui.segIntro.textContent = `A linear layer on the patch tokens of block ${seg.layer + 1} of the same ViT says ` +
    "what each patch shows. It learned it from a segmentation model (DETR panoptic, trained on COCO) on " +
    `the training images, and agrees with it on ${percent(seg.test_patch_accuracy)} of the test patches.`;
  ui.segBar.replaceChildren(...groups.flatMap((_, g) => (shares[g] < 0.005 ? []
    : [el("span", { title: named(g), style: `flex: ${shares[g]} 1 0; background: ${color(g)}` })])));
  ui.segBar.setAttribute("aria-label", "Share of the image: " + groups.map((_, g) => named(g)).join(", "));
  radioPills(ui.segOptions, "segGroup",
    groups.map((_, g) => [g, el("i", { className: "swatch", style: `background: ${color(g)}` }), named(g)]),
    selectGroup);
  selectGroup(groups.slice(0, -1).reduce((b, _, g) => (shares[g] > shares[b] ? g : b), 0));
}

function selectGroup(g) {
  segmentation.selected = g;
  hover.seg = null;
  checkPill(ui.segOptions, g);
  const { groups, best, n } = segmentation;
  const mostly = best.filter((b) => b === g).length;
  ui.segCaption.textContent = `Bright patches are likely ${groups[g]}; outlined ones show ${groups[g]} more ` +
    `than anything else (${mostly} of ${n} patches).`;
  ui.segCanvas.setAttribute("aria-label", `${mostly} of ${n} patches show mostly ${groups[g]}.`);
  drawSegmentation();
}

function drawSegmentation() {
  if (!segmentation || !explanation) return;
  const { groups, probs, best, n, selected } = segmentation;
  const rings = [[best.flatMap((b, i) => (b === selected ? [i] : [])), cssVar(groupVar(selected, groups))]];
  if (hover.seg !== null) rings.push([[hover.seg], textColor()]);
  paintPatches(ui.segCanvas, (i) => 0.12 + 0.88 * probs[selected * n + i], rings);
}

function cellAt(canvas, e) {
  const { grid, cell, total } = explanation;
  const scale = total / canvas.clientWidth;
  const col = Math.floor((e.offsetX * scale - GAP / 2) / (cell + GAP));
  const row = Math.floor((e.offsetY * scale - GAP / 2) / (cell + GAP));
  return col >= 0 && row >= 0 && col < grid && row < grid ? row * grid + col : null;
}

function trackHover(canvases, key, ready, redraw, describe) {
  const setHover = (i) => {
    if (i !== hover[key]) { hover[key] = i; redraw(); }
  };
  for (const canvas of canvases) {
    canvas.addEventListener("pointermove", (e) => {
      if (!ready()) return;
      const i = cellAt(canvas, e);
      setHover(i);
      if (i === null) ui.tip.hidden = true;
      else showTip(e, describe(i));
    });
    canvas.addEventListener("pointerleave", () => {
      ui.tip.hidden = true;
      setHover(null);
    });
  }
}

trackHover([ui.patchesCanvas, ui.saliencyCanvas], "patches", () => explanation, drawExplanation, (i) => {
  const { grid, values, top, key, labels } = explanation;
  const what = key === ATTENTION ? "attention" : `evidence for ${labels.get(key)}`;
  return `Patch ${i + 1} · ${rowCol(i, grid)} · ${what} ${percent(values[i])}` + (top.has(i) ? " · top 10%" : "");
});

trackHover([ui.segCanvas], "seg", () => segmentation && explanation, drawSegmentation, (i) => {
  const { groups, probs, n, best, selected } = segmentation;
  const pct = (g) => percent(probs[g * n + i]);
  return `Patch ${i + 1} · ${rowCol(i, explanation.grid)} · ${groups[selected]} ${pct(selected)}` +
    (best[i] !== selected ? ` · mostly ${groups[best[i]]} ${pct(best[i])}` : "");
});

window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  drawExplanation();
  drawSegmentation();
  drawObjects();
});

function loadFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    setStatus("Selected file is not an image.", true);
    return;
  }
  resetResult();
  ui.analyze.disabled = true;
  if (currentUrl) URL.revokeObjectURL(currentUrl);
  currentFile = file;
  detection = drawnObjects = null;
  currentUrl = URL.createObjectURL(file);
  setStatus("Loading…");
  ui.preview.src = currentUrl;
}

ui.preview.addEventListener("load", () => {
  ui.original.hidden = false;
  ui.analyze.disabled = false;
  ui.previewMeta.textContent = `Original: ${currentFile.name} · ${ui.preview.naturalWidth} × ` +
    `${ui.preview.naturalHeight} px · ${formatBytes(currentFile.size)}`;
  setStatus("");
});

ui.preview.addEventListener("error", () => {
  if (!ui.preview.getAttribute("src")) return;
  ui.original.hidden = true;
  ui.analyze.disabled = true;
  setStatus("Could not read the image (format not supported by the browser).", true);
});

async function run() {
  if (ui.analyze.disabled) return;
  ui.analyze.disabled = ui.model.disabled = true;
  const name = ui.model.value;
  const modelLabel = ui.model.selectedOptions[0].textContent;
  analysisId++;
  try {
    setStatus(`Loading ${modelLabel}…`);
    await loadModel(name);
    setStatus("Analyzing…");
    const output = await classify(ui.preview, name);
    showResult(output, modelLabel);
    showExplanation(output, name);
    showSegmentation(output);
    setStatus("Detecting objects…");
    try {
      await showBayes(output, name);
      setStatus("");
    } catch (err) {
      console.error(err);
      ui.bayes.hidden = true;
      setStatus(`Objects and Bayesian network unavailable: ${err.message}`, true);
    }
  } catch (err) {
    console.error(err);
    resetResult();
    setStatus(`Analysis failed: ${err.message}`, true);
  } finally {
    ui.analyze.disabled = ui.model.disabled = false;
  }
}

ui.analyze.addEventListener("click", run);

ui.model.addEventListener("change", () => {
  if (!ui.original.hidden && !ui.analyze.disabled) run();
  else loadModel(ui.model.value).catch(() => {});
});

ui.file.addEventListener("change", () => {
  loadFile(ui.file.files[0]);
  ui.file.value = "";
});

window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  loadFile(e.dataTransfer.files[0]);
});

loadModel(ui.model.value).catch(() => {});
loadDetector().catch(() => {});
loadBayesNet().catch(() => {});
