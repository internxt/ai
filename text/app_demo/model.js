import { loadWordPiece } from "./wordpiece.js";
import { normalizeText } from "./spelling.js";

export const LABELS = ["safe", "terrorism", "drugs", "weapons"];
export const NAMES = { safe: "seguro", terrorism: "terrorismo", drugs: "drogas", weapons: "armas" };
export const DEFAULT_THRESHOLD = 0.5;
const LENTOKENS = 128;
const EMOJI_MODIFIERS = /[\u{1F3FB}-\u{1F3FF}︎️]/gu;
const MAX_GROUPS = 32;
const BATCH = 8;

const MODELS = {
  selectra_es_v4: () => loadSelectra("selectra_es_v4", true),
  selectra_es_v3: () => loadSelectra("selectra_es_v3", true),
};
const loaded = {};


export function loadModel(name) {
  loaded[name] ??= MODELS[name]().catch(e => {
    delete loaded[name];
    throw e;
  });
  return loaded[name];
}


async function loadThresholds(path) {
  try {
    const response = await fetch(path.replace(/\.onnx$/, "_thresholds.json"));
    return response.ok ? await response.json() : {};
  } catch (e) {
    return {};
  }
}


async function loadSelectra(name, normalize = false) {
  const modelPath = `./onnx/${name}_int8.onnx`;
  const [tokenizer, thresholds, session] = await Promise.all([
    loadWordPiece(`./vocab/tokenizer_${name}.json`),
    loadThresholds(modelPath),
    ort.InferenceSession.create(modelPath, { executionProviders: ["wasm"] }),
  ]);
  const withEvidence = session.outputNames.includes("evidence");
  const withLexical = session.outputNames.includes("lexical");

  async function run(sequences, names = session.outputNames) {
    const length = Math.max(...sequences.map(s => s.length));
    const ids = new BigInt64Array(sequences.length * length).fill(BigInt(tokenizer.pad));
    const mask = new BigInt64Array(sequences.length * length);
    sequences.forEach((sequence, i) => sequence.forEach((id, j) => {
      ids[i * length + j] = BigInt(id);
      mask[i * length + j] = 1n;
    }));
    const shape = [sequences.length, length];
    return session.run({
      input_ids: new ort.Tensor("int64", ids, shape),
      attention_mask: new ort.Tensor("int64", mask, shape),
    }, names);
  }

  async function logits(sequences) {
    const { output } = await run(sequences, ["output"]);
    const nclasses = output.dims[1];
    return sequences.map((_, i) => Array.from(output.data.slice(i * nclasses, (i + 1) * nclasses)));
  }

  return {
    thresholds,
    legend: withEvidence
      ? "Debajo de cada palabra, los puntos de probabilidad que pierde la clase si esa palabra deja de "
        + "contar como evidencia de ella, con el resto del texto leído igual (el contrafactual de la capa "
        + "probabilística, sin volver a ejecutar el modelo). Pasa el ratón para ver la probabilidad de que "
        + "la palabra sea causa de la clase. Si el resultado es seguro, se explica la clase ilícita más "
        + "probable. Si todas están cerca de 0, ninguna decide sola: el texto lo dice más de una vez."
      : "Debajo de cada palabra, los puntos de probabilidad que pierde el resultado si se quita esa "
        + "palabra del texto. Negativo: sin la palabra el resultado es más probable, la palabra tira en "
        + "contra. Si todas están cerca de 0, ninguna decide sola: el texto lo dice más de una vez. En "
        + `textos de más de ${MAX_GROUPS} palabras, las palabras seguidas se quitan juntas y comparten el número.`,
    async analyze(text) {
      text = text.replace(EMOJI_MODIFIERS, "");
      if(normalize){
        text = normalizeText(text);
      }
      const encoding = tokenizer.encode(text, LENTOKENS);
      const outputs = await run([encoding.ids]);
      const scores = Array.from(outputs.output.data);
      const probabilities = softmax(scores);
      const evidence = withEvidence ? rows(outputs.evidence) : undefined;
      const leak = withEvidence ? Array.from(outputs.leak.data) : undefined;
      return {
        normalized: normalize ? text : undefined,
        tokens: encoding.ids.map(id => tokenizer.token(id)),
        ids: encoding.ids,
        logits: scores,
        probabilities,
        internals: {
          embeddings: rows(outputs.embeddings),
          clsLayers: rows(outputs.cls_layers),
          clsAttention: rows(outputs.cls_attention),
          head: withEvidence ? undefined : Array.from(outputs.head.data),
          evidence,
          lexical: withLexical ? rows(outputs.lexical) : undefined,
          leak,
        },
        explain: label => withEvidence
          ? counterfactuals(text, encoding, evidence, leak, scores, label)
          : occlusion(logits, text, encoding, label, probabilities[label]),
      };
    },
  };
}


function rows(tensor) {
  const [, count, size] = tensor.dims;
  return Array.from({ length: count }, (_, i) => Array.from(tensor.data.slice(i * size, (i + 1) * size)));
}


function groupWords(pieces) {
  const words = [];
  pieces.forEach(piece => {
    if (piece.word !== words.at(-1)?.at(-1).word) {
      words.push([]);
    }
    words.at(-1).push(piece);
  });
  return words;
}


async function occlusion(logits, text, encoding, label, probability) {
  const { ids, pieces } = encoding;
  const words = groupWords(pieces);
  const size = Math.ceil(words.length / MAX_GROUPS);
  const groups = [];
  for (let i = 0; i < words.length; i += size) {
    groups.push(new Set(words.slice(i, i + size).flat()));
  }
  const drops = [];
  for (let i = 0; i < groups.length; i += BATCH) {
    const texts = groups.slice(i, i + BATCH).map(group =>
      [ids[0], ...pieces.filter(p => !group.has(p)).map(p => p.id), ids.at(-1)]);
    (await logits(texts)).forEach(scores => drops.push(probability - softmax(scores)[label]));
  }
  return words.map((word, i) => ({
    text: text.slice(word[0].start, word.at(-1).end),
    title: word.map(p => p.text).join(" · "),
    score: percent(drops[Math.floor(i / size)]),
    space: i > 0 && word[0].start > words[i - 1].at(-1).end,
  }));
}


export function classProbabilities(logits) {
  return logits.slice(1).map(x => 1 / (1 + Math.exp(-x)));
}


async function counterfactuals(text, encoding, evidence, leak, logits, label) {
  const probabilities = classProbabilities(logits);
  const c = label > 0 ? label - 1 : probabilities.indexOf(Math.max(...probabilities));
  const probability = probabilities[c];
  const words = groupWords(encoding.pieces);
  const rowOf = new Map(encoding.pieces.map((piece, i) => [piece, i + 1]));
  const absent = row => Math.max(1 - row[c], 1e-7);
  return words.map((word, i) => {
    const wordRows = new Set(word.map(piece => rowOf.get(piece)));
    const others = evidence.reduce((product, row, r) => wordRows.has(r) ? product : product * absent(row), 1);
    const without = 1 - (1 - leak[c]) * others;
    const own = word.reduce((product, piece) => product * absent(evidence[rowOf.get(piece)]), 1);
    const cause = Math.min(1, (1 - own) / probability);
    return {
      text: text.slice(word[0].start, word.at(-1).end),
      title: `${word.map(p => p.text).join(" · ")} · causa de ${NAMES[LABELS[c + 1]]}: ${percent(cause, 1)}`,
      score: percent(probability - without),
      space: i > 0 && word[0].start > words[i - 1].at(-1).end,
    };
  });
}


export function cleanText(text) {
  return text
    .replace(/(\bhttps?\S*|www\.\S+|\S+\.co\/\S+)/gi, " ")
    .replace(/@\w+:?/g, " ")
    .replace(/#(\w+)/g, (_, word) => word.replaceAll("_", " "))
    .replace(/^\s*RT\b:?/i, " ")
    .replace(/[*=~_\-#]{3,}/g, " ")
    .split(/\s+/).filter(Boolean).join(" ")
    .replace(/\s*(\.\.\.|…)\s*$/, "");
}


function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map(x => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(x => x / sum);
}


export function decide(probabilities, thresholds) {
  let best = 1;
  for(let i = 2; i < probabilities.length; i++){
    if(probabilities[i] > probabilities[best]){
      best = i;
    }
  }
  const threshold = thresholds[LABELS[best]] ?? DEFAULT_THRESHOLD;
  return { label: probabilities[best] >= threshold ? LABELS[best] : LABELS[0], best, threshold };
}


const FORMATS = [0, 1, 2].map(digits => new Intl.NumberFormat("es-ES",
  { minimumFractionDigits: digits, maximumFractionDigits: digits, signDisplay: "negative" }));

export function number(x) {
  return FORMATS[2].format(x);
}

export function percent(v, digits = 0) {
  return `${FORMATS[digits].format(100 * v)} %`;
}
