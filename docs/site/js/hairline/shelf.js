/**
 * Shelf: the vfairness library as a shelf of eleven volumes, one per part of
 * the API reference, in three sets: four for the model (preprocessing,
 * in-processing, post-processing, evaluation), four from vfairness.operations
 * (monitoring, reporting, experimentation, CI/CD) and three for LLMs, agents
 * and multi-agent systems. Each set has its own height, depth and pattern of
 * raised bands across the spine; each volume carries its place in its set in
 * dots, and is thicker where its part of the reference says more (the square
 * root of its word count on 20 Nov 2026). An end board closes the far end, a
 * bent metal bookend the near one. The pointer pulls a volume out by its
 * spine and gives it the bright edge; the rest of its set comes forward a
 * little, staggered outwards. The read-out names the part's package. A host
 * that passes `note` (the docs site's host.js) also shows the part's name and
 * what it is for in a card, which the figure joins to the spine with a leader;
 * the words stay in the card, outside the drawing. The host can also pick a
 * volume itself (`pick`), so a list of the parts beside the figure can drive
 * it. The slider is the stagger, in ms.
 *
 * The pattern: one of many (Riffle). Tweens, a stagger by distance, and a hit
 * test on the spines' rest positions, which never move.
 */
const {
  Cam, clamp, facing, fillet, fit, open, poly, prism, proj, ringAt, rings, rrect,
  tdone, tset, tval, tween, disposer, mk, place, pointer, put, register, solid,
} = HL;

// Each part as the landing page's Library architecture names it, its package (the read-out) and what it is for (the host's note).
const PARTS = [
  ["Data & Preprocessing", "vfairness.preprocessing", "Finds bias in training data before it reaches a model, and transforms features to reduce it."],
  ["Training-Time Interventions", "vfairness.in_processing", "Builds fairness into training: fair scikit-learn wrappers, PyTorch losses, constraints and regularizers."],
  ["Prediction-Time Interventions", "vfairness.post_processing", "Adjusts a trained model's predictions: group-specific calibration, thresholds and reweighting."],
  ["Evaluation & Measurement", "vfairness.evaluation", "Measures fairness: classification, regression and ranking metrics, statistical tests, and a plain explanation of every result."],
  ["Monitoring", "vfairness.operations.monitoring", "Watches fairness in production: drift detection, adaptive alert thresholds and trends over time."],
  ["Reporting & Dashboards", "vfairness.operations.reporting", "Turns metrics into reports and dashboards for executives, engineers and auditors."],
  ["Experimentation", "vfairness.operations.experimentation", "Tests interventions in controlled A/B experiments, with Pareto trade-offs and causal inference."],
  ["Workflow Integration", "vfairness.operations.cicd", "Checks fairness in the build pipeline: model gates, report cards, pre-commit hooks and a pytest plugin."],
  ["LLM Fairness Testing", "vfairness.llm", "Tests a language model for bias through its API alone: counterfactual prompts, benchmarks and output analysis."],
  ["Agent Fairness Testing", "vfairness.agents", "Tests agents that act, use tools and retrieve information, for seven agent-specific bias types."],
  ["Multi-Agent Fairness Testing", "vfairness.multi_agent", "Finds bias that emerges when agents interact, such as groupthink and collusion, which testing each agent alone misses."],
];
const NOTE = [16, 250, 228];                                              // the note's top-left corner and width, in the viewBox
const SET = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2];
const T = [17, 13.4, 13.2, 15.5, 14, 11.1, 10.6, 12.9, 11.7, 9.9, 10.5];  // thickness: sqrt of the part's word count
const H = [64, 55, 60], DP = [42, 37, 40];                                // each set's height and depth
const BANDS = [[-6, -9, 7], [-8, 6], [-6, -10, -14]];                     // raised bands: from the head (negative) or the tail
const N = 11, GIN = 0.6, GSET = 6, OUT = 20, MATE = 5, SH = 48;
const REST = [7, 0, 0, 2, 0, 0, 4, 0, 0, 0, 3];                           // left a little out at rest: a shelf in use
const X = [];
for (let k = 0, x = 0; k < N; k++) { X[k] = x; x += T[k] + (SET[k + 1] !== SET[k] ? GSET : GIN); }
const XR = X[N - 1] + T[N - 1];

/** A rounded footprint whose front corners (largest y) take radius rf and back corners rb, as a ring of samples. */
function ring4(x0, y0, x1, y1, rf, rb, n = 5) {
  const out = [];
  for (const [cu, cv, r, a0] of [[x1 - rf, y1 - rf, rf, 0], [x0 + rf, y1 - rf, rf, 90], [x0 + rb, y0 + rb, rb, 180], [x1 - rb, y0 + rb, rb, 270]]) {
    for (let j = 0; j <= n; j++) {
      const a = ((a0 + (90 * j) / n) * Math.PI) / 180, nu = Math.cos(a), nv = Math.sin(a);
      out.push({ u: cu + r * nu, v: cv + r * nv, nu, nv });
    }
  }
  return out;
}

function mount({ stage, svg, read, note }, value) {
  const bag = disposer();
  let stag = value;
  const C = Cam(45, 0.5, 1.42);
  fit(C, [[-7, -4, 74], [-7, SH, -6], [XR + 14, -4, -6], [XR + 14, SH, -6], [XR, DP[2] + OUT, 0], [0, DP[0] + OUT, 0]], 212, 150);
  const P = proj(C), front = facing(C);

  const g = mk("g", {}, svg);
  // the shelf board and the end board at the far end
  const [sr, si] = rings(-7, -4, XR + 14, SH, 2.5, 1.2);
  put(solid(g), prism(P, front, sr, si, -6, 0));
  const [er, ei] = rings(-6, -4, -1.4, SH, 1.6, 0.8);
  put(solid(g), prism(P, front, er, ei, 0, 74));

  // the volumes, far to near, so each covers the one before it
  const bk = [];
  for (let k = 0; k < N; k++) {
    const grp = mk("g", {}, g), box = solid(grp);
    const frame = mk("path", { class: "nf lo" }, grp), bands = mk("path", { class: "nf lo" }, grp);
    const dots = [];
    for (let j = 0, n = SET.slice(0, k + 1).filter((s) => s === SET[k]).length; j < n; j++) dots.push(mk("circle", { r: 0.95, class: "dot off" }, grp));
    bk.push({ box, frame, bands, dots, out: tween(REST[k]), drawn: NaN });
  }

  // the bookend: a bent plate standing past the last volume, a slot pressed in it
  const BX = XR + 1, TK = 1.4;
  const shape = fillet([[6, 0], [34, 0], [34, 40], [6, 40]], [1, 1, 9, 9]);
  mk("path", { class: "lo", d: poly(shape.map(([v, z]) => P(BX, v, z))) }, g);
  mk("path", { class: "sil", d: poly(shape.map(([v, z]) => P(BX + TK, v, z))) }, g);
  mk("path", { class: "nf lo", d: poly(rrect(15, 29, 25, 33, 2, 3).map((q) => P(BX + TK, q.u, q.v))) }, g);

  // with a host that shows a note: a leader from the pulled spine's foot straight down to the note's top edge
  const lead = note ? mk("path", { class: "nf sil" }, g) : null, pin = note ? mk("circle", { r: 0, class: "dot" }, g) : null;
  let leadKey = "", act = -1;
  function drawLead(now) {
    if (!lead) return;
    const key = act >= 0 ? `${act}:${tval(bk[act].out, now)}` : "";
    if (key === leadKey) return;
    leadKey = key;
    if (act < 0) { lead.setAttribute("d", ""); pin.setAttribute("r", 0); return; }
    const s = P(X[act] + T[act] / 2, DP[SET[act]] + tval(bk[act].out, now), 3);
    const xr = NOTE[0] + NOTE[2], path = [s, [s[0], NOTE[1]]];
    if (s[0] > xr) path.push([xr, NOTE[1]]);                              // right of the note: down, then along to it
    lead.setAttribute("d", open(path));
    pin.setAttribute("r", 1.5);
    place(pin, s);
  }

  function drawBook(k, now) {
    const b = bk[k], o = tval(b.out, now);
    if (o === b.drawn) return;
    b.drawn = o;
    const s = SET[k], h = H[s], x0 = X[k], x1 = x0 + T[k], y0 = o, y1 = DP[s] + o, xc = (x0 + x1) / 2, rf = T[k] * 0.45;
    const ring = ring4(x0, y0, x1, y1, rf, 1.2), inner = ring4(x0 + 0.9, y0 + 0.9, x1 - 0.9, y1 - 0.9, rf - 0.9, 0.3);
    put(b.box, prism(P, front, ring, inner, 0, h));
    const arc = ring.filter((q) => q.nv > 0.25 && front(q));
    b.bands.setAttribute("d", BANDS[s].map((v) => open(ringAt(P, arc, v < 0 ? h + v : v))).join(""));
    // the cover's tooled frame, on the side that faces the next volume
    b.frame.setAttribute("d", poly(rrect(y0 + 4, 5, y1 - rf - 2, h - 5, 2, 3).map((q) => P(x1, q.u, q.v))));
    b.dots.forEach((el, j) => place(el, P(xc, y1, h * 0.36 + j * 3.4)));
  }

  const B = register(stage, (_dt, now) => {
    let m = false;
    for (let k = 0; k < N; k++) { drawBook(k, now); if (!tdone(bk[k].out, now)) m = true; }
    drawLead(now);
    return m;
  });
  bag.add(B.unregister);

  // Hit: the volume whose spine at REST (pushed home) is nearest the pointer's x, within that volume's height and reach.
  const sx = T.map((t, k) => P(X[k] + t / 2, DP[SET[k]], H[SET[k]] / 2)[0]);
  function hit([x, y]) {
    let best = 0;
    sx.forEach((v, k) => { if (Math.abs(v - x) < Math.abs(sx[best] - x)) best = k; });
    const s = SET[best], xc = X[best] + T[best] / 2;
    if (Math.abs(sx[best] - x) > 14) return -1;
    if (y < P(xc, 0, H[s])[1] - 4 || y > P(xc, DP[s] + OUT, 0)[1] + 6) return -1;
    return best;
  }

  function setActive(a) {
    if (a === act) return;
    const now = performance.now(), from = a >= 0 ? a : Math.max(act, 0);
    act = a;
    bk.forEach((b, k) => {
      const want = a < 0 ? REST[k] : k === a ? OUT : SET[k] === SET[a] ? MATE : 0;
      tset(b.out, want, now, Math.abs(k - from) * stag);
      b.box.sil.classList.toggle("hi", a < 0 ? k === 0 : k === a);
    });
    read.textContent = a < 0 ? "rest" : PARTS[a][1];
    if (note) { if (a < 0) note.hide(); else note.show(`${String(a + 1).padStart(2, "0")} · ${PARTS[a][0]}`, PARTS[a][2], NOTE, a); }
    B.wake();
  }
  for (const b of bk) b.box.sil.classList.toggle("hi", b === bk[0]);
  read.textContent = "rest";

  bag.add(pointer(stage, { move: (p) => setActive(hit(p)), leave: () => setActive(-1) }));
  bag.add(() => { svg.replaceChildren(); if (note) note.hide(); });
  // pick(k) lets the host choose a volume from outside the stage (k from 0, or -1 for rest), as the pointer would
  return { set: (v) => { stag = clamp(v, 0, 120); }, pick: (k) => setActive(clamp(Math.round(k), -1, N - 1)), destroy: bag.dispose };
}

hairline({
  name: "shelf",
  means: "vfairness as eleven volumes in three sets: model, operations, LLMs and agents. Pull one out and its set comes forward.",
  rules: [1, 2, 5, 10],
  range: [0, 45, 90],
  tour: [[138, 134], [206, 168], [256, 193], null],
  mount,
});
