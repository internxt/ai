let netPromise = null;

function loadBayesNet() {
  if (!netPromise) {
    netPromise = fetch("models/bayes_net.json").then((response) => {
      if (!response.ok) throw new Error(`models/bayes_net.json not found (${response.status})`);
      return response.json();
    });
    netPromise.catch(() => { netPromise = null; });
  }
  return netPromise;
}

function observeObjects(net, objects) {
  return net.nodes.map((node) => {
    const n = objects.filter((o) => node.labels.includes(o.label)).length;
    if (node.bins) return node.bins.reduce((state, low, i) => (n >= low ? i : state), 0);
    return n > 0 ? 1 : 0;
  });
}

function bayesPosterior(net, { vitProbs, objects, segmentation, typical, model }) {
  const prior = net.class_prior;
  const states = observeObjects(net, objects);
  const evidence = [{
    name: "ViT",
    state: `${(Math.max(...vitProbs) * 100).toFixed(0)}% ${net.classes[vitProbs.indexOf(Math.max(...vitProbs))]}`,
    weight: net.weights.vit,
    likelihoods: vitProbs.map((p, c) => Math.max(p, 1e-12) / prior[c]),
  }];
  net.nodes.forEach((node, j) => {
    evidence.push({
      name: node.name,
      state: node.states[states[j]],
      weight: net.weights.objects,
      likelihoods: node.table.map((row) => row[states[j]]),
    });
  });
  const scene = net.scene?.[model];
  if (scene && segmentation) {
    scene.nodes.forEach((node) => {
      const share = segmentation.shares[node.group];
      const state = scene.bins.reduce((s, low, i) => (share >= low ? i : s), 0);
      evidence.push({
        name: `${node.name} area`,
        state: scene.states[state],
        weight: net.weights.scene,
        likelihoods: node.table.map((row) => row[state]),
      });
    });
  }

  const logClass = prior.map((p, c) =>
    Math.log(p) + evidence.reduce((sum, e) => sum + e.weight * Math.log(e.likelihoods[c]), 0));
  const max = Math.max(...logClass);
  const unnormalized = logClass.map((l) => Math.exp(l - max));
  const total = unnormalized.reduce((a, b) => a + b, 0);
  const pClass = unnormalized.map((p) => p / total);

  let domain = null;
  const t = net.typicality[model];
  if (t && typical !== null && typical !== undefined) {
    const likelihoods = typical ? { known: t.known, none: t.none } : { known: 1 - t.known, none: 1 - t.none };
    const a = net.p_none * likelihoods.none;
    const pNone = a / (a + (1 - net.p_none) * likelihoods.known);
    domain = { pNone, typical, likelihoods };
  }
  const pNone = domain ? domain.pNone : 0;
  const ranking = net.classes
    .map((label, c) => ({ label, prob: (1 - pNone) * pClass[c], none: false }))
    .concat(domain ? [{ label: net.none_label, prob: pNone, none: true }] : [])
    .sort((a, b) => b.prob - a.prob);
  return { ranking, evidence, domain };
}

function explainClasses(net, result, a, b) {
  const ia = net.classes.indexOf(a);
  const ib = net.classes.indexOf(b);
  return result.evidence
    .map((e) => ({ name: e.name, state: e.state, factor: (e.likelihoods[ia] / e.likelihoods[ib]) ** e.weight }))
    .sort((x, y) => Math.abs(Math.log(y.factor)) - Math.abs(Math.log(x.factor)));
}

function explainDomain(result) {
  if (!result.domain) return null;
  const { likelihoods, typical, pNone } = result.domain;
  return { typical, pKnown: 1 - pNone, factor: likelihoods.known / likelihoods.none };
}
