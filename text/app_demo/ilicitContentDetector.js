import {
  LABELS, NAMES, DEFAULT_THRESHOLD, loadModel, classProbabilities, cleanText, decide, number, percent,
} from "./model.js";

const SHOWN = 8;
const TOP_ATTENTION = 5;


function perClass(values, format) {
  return values.map((v, i) => `${NAMES[LABELS[i]]} ${format(v)}`).join(" · ");
}


function step(title, ...content) {
  const li = document.createElement("li");
  const head = document.createElement("div");
  head.className = "step-title";
  head.textContent = title;
  li.append(head, ...content);
  document.getElementById("steps").append(li);
}

function line(text, className = "") {
  const p = document.createElement("p");
  p.className = className;
  p.textContent = text;
  return p;
}

function paragraph(...content) {
  const p = document.createElement("p");
  p.append(...content);
  return p;
}

function chips(values, className) {
  const p = document.createElement("p");
  values.forEach(value => {
    const span = document.createElement("span");
    span.className = className;
    span.textContent = value;
    p.append(span, " ");
  });
  return p;
}

function vector(values) {
  const span = document.createElement("span");
  span.className = "vector";
  span.textContent = `${values.slice(0, SHOWN).map(number).join("  ")}  … (${values.length})`;
  span.title = values.map(number).join(" ");
  return span;
}

function table(header, body) {
  const box = document.createElement("div");
  box.className = "scroll";
  const t = document.createElement("table");
  const head = t.createTHead().insertRow();
  header.forEach(text => {
    const th = document.createElement("th");
    th.textContent = text;
    head.append(th);
  });
  const tbody = t.createTBody();
  body.forEach(row => {
    const tr = tbody.insertRow();
    row.forEach(cell => tr.insertCell().append(cell instanceof Node ? cell : String(cell)));
  });
  box.append(t);
  return box;
}


function words(items){
  const p = document.createElement("p");
  p.className = "words";
  items.forEach(item => {
    if(item.space){
      p.append(" ");
    }
    const word = document.createElement("span");
    word.className = "word";
    if(item.title){
      word.title = item.title;
    }
    const text = document.createElement("span");
    text.textContent = item.text;
    const score = document.createElement("small");
    score.textContent = item.score;
    word.append(text, score);
    p.append(word);
  });
  return p;
}


function provide_internals(tokens, ids, internals, logits){
  const { embeddings, clsLayers, clsAttention, head, evidence, lexical, leak } = internals;
  const hidden = clsLayers[0].length;
  const nlayers = clsAttention.length;
  step(`4a. Embeddings: cada token se convierte en ${hidden} números, que son su significado (aprendido `
    + `en el preentrenamiento) más su posición en el texto. Se ven los ${SHOWN} primeros, pasa el ratón para ver todos`,
    table(["Token", "Id", "Números"], tokens.map((token, i) => [token, ids[i], vector(embeddings[i])])));
  const looks = row => row
    .map((attention, i) => [attention, tokens[i]])
    .sort((a, b) => b[0] - a[0])
    .slice(0, TOP_ATTENTION)
    .map(([attention, token]) => `${token} ${percent(attention)}`)
    .join(" · ");
  step(`4b. ${nlayers} capas: en cada una, cada token mira a los demás y mezcla en sus ${hidden} números lo `
    + "que ve. [CLS] es la casilla de resumen del texto: aquí, a qué tokens mira más en cada capa y sus "
    + "números al salir de ella. Es a dónde mira, no cuánto pesa en la decisión: eso es el paso 7",
    table(["Capa", "[CLS] mira a", `[CLS] al salir (${hidden} números)`],
      clsAttention.map((row, layer) => [layer + 1, looks(row), vector(clsLayers[layer + 1])])));
  step(`4c. Resumen del texto: los ${hidden} números de [CLS] al salir de la capa ${nlayers}`,
    paragraph(vector(clsLayers.at(-1))));
  if(evidence){
    provide_evidence(tokens, evidence, lexical, leak, logits);
    return;
  }
  step(`4d. Cabeza de clasificación, creada al afinar con los datos: una capa densa con GELU convierte el `
    + `resumen en otros ${hidden} números`, paragraph(vector(head)));
  step(`4e. Y una última capa convierte esos ${hidden} números en una nota por clase (logits)`,
    line(perClass(logits, number), "numbers"));
}


function provide_evidence(tokens, evidence, lexical, leak, logits){
  const illicit = LABELS.slice(1);
  const special = "[CLS], [SEP] y el relleno nunca lo son: ven el texto entero y esconderían qué palabras son la causa";
  if(lexical){
    step("4d. Capa probabilística local: cada token es evidencia de cada clase ilícita con una probabilidad, "
      + "una variable de Bernoulli oculta por token y clase, y solo la crea la propia palabra. Su evidencia "
      + "léxica sale de la palabra leída sola, sin el resto del texto (los trozos de una palabra van juntos, "
      + "en el primero); el contexto (sus números al salir de la última capa) solo puede vetarla: evidencia = "
      + `léxica × (1 − veto). Así quitar una palabra quita su evidencia. ${special}`,
      table(["Token", ...illicit.map(l => `${NAMES[l]}: léxica → en contexto`)], tokens.map((token, i) =>
        [token, ...evidence[i].map((e, c) => `${percent(lexical[i][c], 1)} → ${percent(e, 1)}`)])));
  } else {
    step("4d. Capa probabilística: cada token es evidencia de cada clase ilícita con una probabilidad, una "
      + `variable de Bernoulli oculta por token y clase. ${special}`,
      table(["Token", ...illicit.map(l => NAMES[l])], tokens.map((token, i) => [token, ...evidence[i].map(e => percent(e, 1))])));
  }
  step("4e. Noisy-OR: el texto es de una clase si alguno de sus tokens es evidencia de ella, o por la fuga, "
    + "la evidencia que ningún token lleva solo. P(clase) = 1 − (1 − fuga) × ∏ (1 − evidencia de cada token). "
    + "Las notas (logits) son 0 para seguro y el log-odds de cada clase, así el softmax del paso 5 es cada "
    + "clase frente a seguro",
    line(classProbabilities(logits).map((p, c) => `${NAMES[illicit[c]]} ${percent(p, 1)} (fuga ${percent(leak[c], 1)})`)
      .join(" · "), "numbers"),
    line(`Notas: ${perClass(logits, number)}`, "numbers"));
}


function provide_steps(model, message, analysis, decision){
  const { normalized, tokens, ids, logits, probabilities, internals } = analysis;
  const best = LABELS[decision.best];
  const reaches = probabilities[decision.best] >= decision.threshold;
  const thresholds = LABELS.slice(1).map(l => `${NAMES[l]} ${percent(model.thresholds[l] ?? DEFAULT_THRESHOLD)}`).join(" · ");
  const rule = `Clase ilícita más probable: ${NAMES[best]} ${percent(probabilities[decision.best])} `
    + `${reaches ? "≥" : "<"} su umbral ${percent(decision.threshold)} → ${NAMES[decision.label]}`;
  step("1. Texto tras la limpieza: se quitan los enlaces, las @menciones y los #", line(message, "text"));
  if(normalized !== undefined){
    step("1b. Normalización: se deshacen los trucos para esconder palabras (c0caina, c o c a, cocaaaina, "
      + "textos en MAYÚSCULAS)", line(normalized === message ? "Sin cambios" : normalized, "text"));
  }
  step(`2. Tokens: los trozos de su vocabulario que lee el modelo (${tokens.length}). `
    + "## significa que sigue la palabra anterior", chips(tokens, "piece"));
  step("3. Ids: el número de cada token en el vocabulario", chips(ids, "id"));
  provide_internals(tokens, ids, internals, logits);
  step("5. Probabilidades: las notas pasadas a porcentajes que suman 100 (softmax)",
    line(perClass(probabilities, p => percent(p, 1)), "numbers"));
  step("6. Decisión: la clase ilícita más probable es el resultado si llega a su umbral; si no, seguro",
    line(`Umbrales: ${thresholds}`, "numbers"), line(rule, "numbers"));
  console.group(`${message} → ${NAMES[decision.label]}`);
  console.table(tokens.map((token, i) => ({ token, id: ids[i] })));
  console.log("embeddings [tokens × números]:", internals.embeddings);
  console.log("[CLS] al entrar y al salir de cada capa:", internals.clsLayers);
  console.log("a dónde mira [CLS] en cada capa:", internals.clsAttention);
  if(internals.evidence){
    console.log("evidencia de cada token [tokens × clases ilícitas]:", internals.evidence);
    if(internals.lexical){
      console.log("evidencia léxica de cada token, antes del veto del contexto:", internals.lexical);
    }
  } else {
    console.log("capa oculta de la cabeza:", internals.head);
  }
  console.log("notas (logits):", perClass(logits, number));
  console.log("probabilidades:", perClass(probabilities, p => percent(p, 1)));
  console.log("umbrales:", thresholds);
  console.log("decisión:", rule);
  console.groupEnd();
}


async function analyzeContent(){
  const button = document.getElementById("evaluate");
  const result = document.getElementById("result");
  const name = document.getElementById("model").value;
  const message = cleanText(document.getElementById("subject").value);
  button.disabled = true;
  document.getElementById("steps").replaceChildren();
  try {
    result.textContent = "Cargando el modelo...";
    const model = await loadModel(name);
    const analysis = await model.analyze(message);
    const decision = decide(analysis.probabilities, model.thresholds);
    result.innerHTML = `<b>${NAMES[decision.label]}</b> <small>${perClass(analysis.probabilities, p => percent(p, 1))}</small>`;
    provide_steps(model, message, analysis, decision);
    const items = await analysis.explain(LABELS.indexOf(decision.label));
    step("7. Peso de cada palabra", words(items), line(model.legend, "legend"));
    console.table(items.map(({ text, score }) => ({ palabra: text, peso: score })));
  } catch (e) {
    console.error(e);
    result.textContent = `El modelo ${name} ha fallado, mira la consola`;
  } finally {
    button.disabled = false;
  }
}


document.getElementById("evaluate").addEventListener("click", analyzeContent);
const select = document.getElementById("model");
select.addEventListener("change", () => loadModel(select.value).catch(console.error));
loadModel(select.value).catch(console.error);
