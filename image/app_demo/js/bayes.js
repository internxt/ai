// The Bayesian network learned by training/fit_bayes_net.py (models/bayes_net.json):
//
//   Domain --> Gaussian mixture says "typical"?     is the image one of the classes at all?
//   Class  --> ViT; objects (people, sports ball, baseball bat, baseball glove, vehicle, animal);
//              scene, from the ViT's segmentation (how much dirt/sand, trees/plants, floor, grass/field, road)
//
//   P(none) = P(Domain = none | mixture)
//   P(c)    = P(Domain = one of the classes | mixture) * P(Class = c | ViT, objects, scene)
//
// Same computation as bayes_posterior in fit_bayes_net.py.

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

// State of every evidence node from the detected objects (observe in fit_bayes_net.py)
function observeObjects(net, objects) {
  return net.nodes.map((node) => {
    const n = objects.filter((o) => node.labels.includes(o.label)).length;
    if (node.bins) return node.bins.reduce((state, low, i) => (n >= low ? i : state), 0);
    return n > 0 ? 1 : 0;
  });
}

// vitProbs: the ViT's probabilities in net.classes order; segmentation: classify()'s, or null;
// typical: the mixture's verdict, or null.
// Returns {
//   ranking: [{ label, prob, none }] most probable first (the classes + "none of the classes"),
//   evidence: [{ name, state, weight, likelihoods: per class }]: what each node contributes to the class,
//   domain: { pNone, typical, likelihoods: { known, none } } or null without a Gaussian mixture
// }
function bayesPosterior(net, { vitProbs, objects, segmentation, typical, model }) {
  const prior = net.class_prior;
  const states = observeObjects(net, objects);
  const evidence = [{
    name: "ViT",
    state: `${(Math.max(...vitProbs) * 100).toFixed(0)}% ${net.classes[vitProbs.indexOf(Math.max(...vitProbs))]}`,
    weight: net.weights.vit,
    likelihoods: vitProbs.map((p, c) => Math.max(p, 1e-12) / prior[c]), // virtual evidence
  }];
  net.nodes.forEach((node, j) => {
    evidence.push({
      name: node.name,
      state: node.states[states[j]],
      weight: net.weights.objects,
      likelihoods: node.table.map((row) => row[states[j]]),
    });
  });
  // Scene: how much of the image each group covers, binned (observe_scene in fit_bayes_net.py)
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

  // Which class: prior x each piece of evidence raised to its weight
  const logClass = prior.map((p, c) =>
    Math.log(p) + evidence.reduce((sum, e) => sum + e.weight * Math.log(e.likelihoods[c]), 0));
  const max = Math.max(...logClass);
  const unnormalized = logClass.map((l) => Math.exp(l - max));
  const total = unnormalized.reduce((a, b) => a + b, 0);
  const pClass = unnormalized.map((p) => p / total);

  // One of the classes at all: prior x mixture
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

// How much each piece of evidence favors class a over class b (labels): [{ name, state, factor }],
// biggest effect first; factor > 1 favors a
function explainClasses(net, result, a, b) {
  const ia = net.classes.indexOf(a);
  const ib = net.classes.indexOf(b);
  return result.evidence
    .map((e) => ({ name: e.name, state: e.state, factor: (e.likelihoods[ia] / e.likelihoods[ib]) ** e.weight }))
    .sort((x, y) => Math.abs(Math.log(y.factor)) - Math.abs(Math.log(x.factor)));
}

// The mixture's say on "one of the classes" against "none": factor > 1 favors the classes.
// It is the only evidence about it: the ViT, the objects and the scene say which class, not whether.
function explainDomain(result) {
  if (!result.domain) return null;
  const { likelihoods, typical, pNone } = result.domain;
  return { typical, pKnown: 1 - pNone, factor: likelihoods.known / likelihoods.none };
}
