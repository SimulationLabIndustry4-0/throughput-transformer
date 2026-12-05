// Front end of the estimator: token explorer, line builder, results. ES module; everything is computed in this
// browser by js/backend.js (the former server endpoints) through js/browser.js (network with ONNX Runtime Web,
// simulation in a Web Worker). Texts come from js/i18n.js (window.I18N, English and Italian); a language switch
// redraws everything below.
import { backend, ensureModel, onModel } from "./browser.js";

const T = (k, p) => I18N.t(k, p);

const $ = (s, el = document) => el.querySelector(s);
const h = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
};
const SVGNS = "http://www.w3.org/2000/svg";
const s = (tag, attrs = {}, ...kids) => {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  for (const k of kids) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmt = (x, d = 4) => (x === null || x === undefined || !isFinite(x)) ? "–" : I18N.decimal(Number(x).toFixed(d));
const fmtg = (x) => {
  if (!isFinite(x)) return "–";
  const a = Math.abs(x);
  return I18N.decimal(a >= 100 ? x.toFixed(1) : a >= 1 ? x.toFixed(3) : a >= 0.01 ? x.toFixed(4) : x.toPrecision(3));
};
const famLabel = (f) => T("fam." + f);
const unitLabel = (u) => T("u." + u);

// ------------------------------------------------------------------ families and parameters
const FAM = {
  exponential: { params: ["mean"] },
  gamma: { params: ["mean", "scv"] },
  erlang: { params: ["mean", "k"] },
  lognormal: { params: ["mean", "scv"] },
  weibull: { params: ["mean", "scv"] },
  deterministic: { params: ["mean"] },
  near_det: { params: ["mean", "scv"] },
  bimodal: { params: ["mean", "w", "ratio", "scv_c"] },
  uniform: { params: ["mean", "scv"] },
  failure: { params: ["c", "p", "r"] },
  samples: { params: [] },
};
const PARAM = {   // label: fixed symbol, or a dictionary key (lab.*); the tooltip is par.<name>
  mean: { label: "E[T]", step: "any", min: 0 },
  scv: { label: "SCV", step: "any", min: 0 },
  k: { label: "k", step: 1, min: 1 },
  w: { key: "lab.w", step: "any", min: 0, max: 1 },
  ratio: { key: "lab.ratio", step: "any", min: 1 },
  scv_c: { key: "lab.scv_c", step: "any", min: 0 },
  c: { label: "c", step: "any", min: 0 },
  p: { label: "p", step: "any", min: 0, max: 1 },
  r: { label: "r", step: "any", min: 0, max: 1 },
};
const DEFAULTS = { mean: 10, scv: 0.5, k: 4, w: 0.2, ratio: 3, scv_c: 0.05, c: 1, p: 0.01, r: 0.1 };
const FAMDEF = { near_det: { scv: 0.02 }, uniform: { scv: 0.1 } };

function defaultsFor(fam, keepMean) {
  const o = { family: fam };
  for (const p of FAM[fam].params) o[p] = (FAMDEF[fam] || {})[p] ?? DEFAULTS[p];
  if (keepMean !== undefined && "mean" in o) o.mean = keepMean;
  if (fam === "samples") o.samples = [];
  return o;
}
function stationMean(st) {
  if (st.family === "failure") return st.c * (1 + st.p / st.r);
  if (st.family === "samples") return st.samples.length ? st.samples.reduce((a, b) => a + b, 0) / st.samples.length : NaN;
  return +st.mean;
}

// An error whose text can be redrawn in the other language: {key, p} from the dictionary or {msg, text} from the estimator (js/backend.js).
class MsgError extends Error {
  constructor(spec) { super(spec.text || spec.key || "error"); this.spec = spec; }
}
function errText(e) {
  const sp = e && e.spec;
  if (!sp) return String(e && e.message || e);
  if (sp.msg) return I18N.msg(sp.msg, sp.text);
  return T(sp.key, sp.p);
}

// local dispatcher in place of the former server: same paths, same answers, same error bodies {error, msg}
async function api(path, body, hooks) {
  const req = body === undefined ? undefined : JSON.parse(JSON.stringify(body));
  try {
    switch (path) {
      case "/api/meta": return backend.meta();
      case "/api/station": return backend.station(req);
      case "/api/predict": return await backend.predict(req);
      case "/api/simulate": return await backend.simulate(req, hooks);
      default: throw new Error("unknown path " + path);
    }
  } catch (e) {
    if (e && e.msg) throw new MsgError({ msg: e.msg, text: e.error });
    throw e;
  }
}

// ------------------------------------------------------------------ param editor (shared)
function paramEditor(st, onchange, compact) {
  const box = h("span", { class: "st-params" });
  const famSel = h("select", { "aria-label": T("ui.distfamily") },
    ...Object.keys(FAM).map((k) => h("option", { value: k, selected: k === st.family ? "" : null }, famLabel(k))));
  famSel.addEventListener("change", () => {
    const m = stationMean(st);
    const nst = defaultsFor(famSel.value, isFinite(m) ? +m.toPrecision(6) : undefined);
    Object.keys(st).forEach((k) => delete st[k]);
    Object.assign(st, nst);
    onchange(true);
  });
  box.append(h("span", { class: "field" }, h("label", {}, T("ui.distribution")), famSel));
  for (const p of FAM[st.family].params) {
    const d = PARAM[p], title = T("par." + p), lab = d.key ? T(d.key) : d.label;
    const inp = h("input", { type: "number", step: d.step, min: d.min, max: d.max, value: st[p], title, "aria-label": title });
    inp.addEventListener("input", () => { st[p] = inp.value === "" ? null : +inp.value; onchange(false); });
    box.append(h("span", { class: "field" }, h("label", { title }, lab), inp));
  }
  return box;
}

function parseNumbers(text, csv) {
  const out = [];
  if (csv) {
    for (const line of text.split(/\r?\n/)) {
      for (const f of line.split(/[,;\t]/)) {
        const v = parseFloat(f.trim());
        if (f.trim() !== "" && isFinite(v)) { out.push(v); break; }
      }
    }
  } else {
    for (const t of text.split(/[\s,;]+/)) { if (t !== "" && isFinite(+t)) out.push(+t); }
  }
  return out;
}

function samplesEditor(st, onchange, limits) {
  const ta = h("textarea", { placeholder: T("ui.paste", { lo: limits.MIN_SAMPLES_STATION, hi: limits.MAX_SAMPLES_STATION }) });
  if (st.samples && st.samples.length) ta.value = st.samples.join("\n");
  const info = h("span", { class: "small" });
  const upd = () => { info.textContent = st.samples.length ? T("ui.nsamples", { n: st.samples.length, m: fmtg(stationMean(st)) }) : T("ui.nosamples"); };
  ta.addEventListener("change", () => { st.samples = parseNumbers(ta.value, false).slice(0, limits.MAX_SAMPLES_STATION); upd(); onchange(false); });
  const file = h("input", { type: "file", accept: ".csv,.txt,text/csv,text/plain" });
  file.addEventListener("change", async () => {
    const f = file.files[0];
    if (!f) return;
    if (f.size > 2e6) { info.textContent = T("ui.file2mb"); return; }
    st.samples = parseNumbers(await f.text(), true).slice(0, limits.MAX_SAMPLES_STATION);
    ta.value = st.samples.join("\n");
    upd(); onchange(false);
  });
  upd();
  return h("div", { class: "samplesbox" }, ta, h("div", {}, h("label", {}, T("ui.csv")), file, " ", info));
}

// ------------------------------------------------------------------ token explorer
const TX = { st: defaultsFor("lognormal"), timer: null, last: null };
function txRender(redrawOnly) {
  const c = $("#tx-controls");
  c.replaceChildren(paramEditor(TX.st, (rebuild) => { if (rebuild) txRender(); else txSchedule(); }));
  if (TX.st.family === "samples") c.append(samplesEditor(TX.st, txSchedule, META.limits));
  if (redrawOnly) txDraw(); else txSchedule();
}
function txSchedule() { clearTimeout(TX.timer); TX.timer = setTimeout(txUpdate, 250); }
async function txUpdate() {
  try {
    TX.last = await api("/api/station", TX.st);
    txDraw();
  } catch (e) { TX.last = null; TX.err = e; $("#tx-msg").textContent = errText(e); }
}
function txDraw() {
  const r = TX.last;
  if (!r) { if (TX.err) $("#tx-msg").textContent = errText(TX.err); return; }
  $("#tx-msg").textContent = r.warnings.length ? T("ui.note") + r.warnings_msg.map((m, i) => I18N.msg(m, r.warnings[i])).join("; ") : "";
  drawHist(r); drawQF(r); drawStrip(r);
}
function axes(g, x0, y0, w, hgt, xt, yt, xs, ys, xlabel, ylabel) {
  g.append(s("line", { x1: x0, y1: y0, x2: x0 + w, y2: y0, stroke: css("--line") }));
  g.append(s("line", { x1: x0, y1: y0, x2: x0, y2: y0 - hgt, stroke: css("--line") }));
  const tf = (v) => I18N.decimal(String(parseFloat(v.toFixed(4))));
  for (const t of xt) g.append(s("text", { x: xs(t), y: y0 + 14, "text-anchor": "middle" }, tf(t)));
  for (const t of yt) g.append(s("text", { x: x0 - 5, y: ys(t) + 4, "text-anchor": "end" }, tf(t)));
  g.append(s("text", { x: x0 + w / 2, y: y0 + 30, "text-anchor": "middle" }, xlabel));
  g.append(s("text", { x: 10, y: y0 - hgt / 2, transform: `rotate(-90 10 ${y0 - hgt / 2})`, "text-anchor": "middle" }, ylabel));
}
function ticks(lo, hi, n = 5) {
  const span = hi - lo, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((v) => v >= step0) || step0;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function drawHist(r) {
  const W = 460, H = 190, x0 = 50, y0 = 150, w = W - x0 - 12, hh = 130;
  const lo = r.edges[0], hi = r.edges[r.edges.length - 1];
  const ymax = Math.max(...r.hist) * 1.08 || 1;
  const xs = (v) => x0 + (v - lo) / (hi - lo) * w, ys = (v) => y0 - v / ymax * hh;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": T("tx.histaria") });
  const g = s("g");
  svg.append(g);
  r.hist.forEach((v, i) => {
    g.append(s("rect", { x: xs(r.edges[i]), y: ys(v), width: Math.max(xs(r.edges[i + 1]) - xs(r.edges[i]) - 0.6, 0.5), height: y0 - ys(v), fill: css("--bar") }));
  });
  r.quantiles.forEach((q) => g.append(s("line", { x1: xs(q), x2: xs(q), y1: y0, y2: y0 - hh - 4, stroke: css("--q-color"), "stroke-width": 1.2, "stroke-dasharray": "3 2" })));
  axes(g, x0, y0, w, hh, ticks(lo, hi), ticks(0, ymax, 3), xs, ys, T("tx.histx"), T("tx.density"));
  svg.prepend(s("text", { x: x0, y: 12, style: `fill:${css("--ink")};font-weight:600` }, `${famLabel(TX.st.family)}: SCV ${fmtg(r.scv)}`));
  $("#tx-hist").replaceChildren(svg);
}
function drawQF(r) {
  const W = 460, H = 190, x0 = 50, y0 = 150, w = W - x0 - 12, hh = 125;
  const ymax = Math.max(r.qf[r.qf.length - 1], r.quantiles[15]) * 1.05 || 1;
  const xs = (u) => x0 + u * w, ys = (v) => y0 - v / ymax * hh;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": T("tx.qfaria") });
  const g = s("g");
  svg.append(g);
  const dpath = r.qf.map((v, i) => `${i ? "L" : "M"}${xs(r.qf_levels[i]).toFixed(1)},${ys(v).toFixed(1)}`).join("");
  g.append(s("path", { d: dpath, fill: "none", stroke: css("--muted"), "stroke-width": 1.3 }));
  r.levels.forEach((u, i) => {
    g.append(s("line", { x1: xs(u), x2: xs(u), y1: y0, y2: ys(r.quantiles[i]), stroke: css("--line"), "stroke-width": 0.8 }));
    g.append(s("circle", { cx: xs(u), cy: ys(r.quantiles[i]), r: 3.2, fill: css("--q-color") }));
  });
  axes(g, x0, y0, w, hh, [0, 0.25, 0.5, 0.75, 1], ticks(0, ymax, 3), xs, ys, T("tx.qfx"), "Q(u)");
  $("#tx-qf").replaceChildren(svg);
}
function cellColor(v, vmax) {
  const a = Math.min(Math.abs(v) / vmax, 1);
  return `color-mix(in srgb, var(--accent) ${Math.round(12 + 70 * a)}%, var(--surface))`;
}
function drawStrip(r) {
  const vals = [...r.token_q, null, r.token_scv];
  const vmax = Math.max(1.5, ...r.token_q);
  const strip = h("div", { class: "tokstrip" });
  vals.forEach((v, i) => {
    if (v === null) { strip.append(h("div", { class: "tokcell", style: "background:var(--surface-2)", title: T("tx.tbline") }, "·")); return; }
    const cell = h("div", { class: "tokcell", title: i < 16 ? `log(1 + Q(${2 * i + 1}/32)), Q = ${fmtg(r.quantiles[i])}` : `log(1 + SCV), SCV = ${fmtg(r.scv)}` }, I18N.decimal(v.toFixed(2)).replace(/^0([.,])/, "$1"));
    cell.style.background = cellColor(v, vmax);
    strip.append(cell);
  });
  $("#tx-strip").replaceChildren(
    h("div", { class: "small", style: "margin-top:6px" }, T("tx.first18")),
    strip, h("div", { class: "toklabels" }, h("span", {}, T("tx.qlab")), h("span", {}, "t/tb"), h("span", {}, "SCV")),
    h("div", { class: "small", style: "margin-top:4px" }, T("tx.rest")));
}

// ------------------------------------------------------------------ sequence diagram
function drawSeq() {
  const K = 4, W = 760, H = 150, bw = 120, gap = 38, x0 = 10, y = 34;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": T("seq.aria") });
  const box = (x, label, sub, fill) => {
    svg.append(s("rect", { x, y, width: bw, height: 62, rx: 5, fill, stroke: css("--line") }));
    svg.append(s("text", { x: x + bw / 2, y: y + 24, "text-anchor": "middle", style: "font-weight:600" }, label));
    svg.append(s("text", { x: x + bw / 2, y: y + 44, "text-anchor": "middle", style: `fill:${css("--muted")};font-size:11px` }, sub));
  };
  box(x0, "g", T("seq.flags"), css("--accent-2-soft"));
  for (let i = 0; i < K; i++) {
    const x = x0 + (i + 1) * (bw + gap) - 10 * i;
    box(x, T("seq.station", { i: i + 1 }), "16 q · t/tb · SCV", css("--accent-soft"));
    if (i < K - 1) {
      const bx = x + bw + 2, bxx = bx + gap - 14;
      svg.append(s("path", { d: `M${bx},${y + 31} L${bxx},${y + 31}`, stroke: css("--ink-2"), "stroke-width": 1.4, "marker-end": "url(#arr)" }));
      svg.append(s("text", { x: (bx + bxx) / 2, y: y + 22, "text-anchor": "middle", style: `fill:${css("--ink-2")};font-size:11px` }, `b${i + 1}`));
    }
  }
  const defs = s("defs");
  const m = s("marker", { id: "arr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" });
  m.append(s("path", { d: "M0,0 L10,5 L0,10 z", fill: css("--ink-2") }));
  defs.append(m);
  svg.prepend(defs);
  svg.append(s("text", { x: x0, y: 18, style: `fill:${css("--muted")};font-size:11px` }, T("seq.token0")));
  svg.append(s("text", { x: x0 + bw + gap, y: 18, style: `fill:${css("--muted")};font-size:11px` }, T("seq.tokens")));
  svg.append(s("text", { x: W / 2, y: H - 8, "text-anchor": "middle", style: `fill:${css("--muted")};font-size:11px` }, T("seq.flow")));
  $("#seqdiag").replaceChildren(svg);
}

// ------------------------------------------------------------------ line builder
let MODEL_STATE = () => ({ state: "idle" });
const LINE = { mode: "bas", W: 10, unit: "min", stations: [], buffers: [], preset: null, dirty: false };
let META = null;

function setPreset(p) {
  LINE.mode = p.mode; LINE.W = p.W || 10; LINE.unit = p.unit;
  LINE.stations = p.stations.map((x) => ({ ...defaultsFor(x.family), ...x }));
  LINE.buffers = p.mode === "conwip" ? Array(p.stations.length - 1).fill(2) : [...p.buffers];
  LINE.preset = p; LINE.dirty = false;
  presetNote();
  renderLine();
}
const pName = (p) => (I18N.lang === "it" && p.name_it) || p.name;
const pNote = (p) => (I18N.lang === "it" && p.note_it) || p.note || "";
function presetNote() {
  const p = LINE.preset;
  $("#presetnote").textContent = p ? pNote(p) + (LINE.dirty ? T("est.modified") : "") : (LINE.loaded ? T("load.note") : "");
}
function markDirty() {
  if (LINE.preset && !LINE.dirty) { LINE.dirty = true; presetNote(); }
}
function resize(K) {
  K = Math.max(2, Math.min(META.limits.K_MAX, Math.round(K) || 2));
  const st = LINE.stations;
  while (st.length < K) st.push(JSON.parse(JSON.stringify(st[st.length - 1])));
  st.length = K;
  while (LINE.buffers.length < K - 1) LINE.buffers.push(LINE.buffers.length ? LINE.buffers[LINE.buffers.length - 1] : 2);
  LINE.buffers.length = K - 1;
  markDirty(); renderLine();
}
function renderLine() {
  $("#K").value = LINE.stations.length;
  $("#mode").value = LINE.mode; $("#W").value = LINE.W; $("#unit").value = LINE.unit;
  $("#Wfield").style.display = LINE.mode.startsWith("conwip") ? "" : "none";
  $("#allbuf").style.display = LINE.mode === "conwip" ? "none" : "";
  $("#allbuflab").textContent = LINE.mode === "bbs" ? T("est.allN") : T("est.allb");
  const box = $("#stations");
  box.replaceChildren();
  const means = LINE.stations.map(stationMean);
  const mx = Math.max(...means.filter(isFinite));
  LINE.stations.forEach((st, i) => {
    const meanbox = h("span", { class: "meanbox" });
    const upd = () => {
      const m = stationMean(st);
      meanbox.textContent = isFinite(m) ? T("est.mean", { m: fmtg(m), u: T("upl." + LINE.unit) }) : "";
    };
    upd();
    const row = h("div", { class: "st-row" + (means[i] === mx ? " bneck" : "") }, h("span", { class: "st-idx", title: means[i] === mx ? T("est.bottleneck") : "" }, `${i + 1}`));
    row.append(paramEditor(st, (rebuild) => { markDirty(); if (rebuild) renderLine(); else upd(); }));
    const side = h("span", { class: "st-side" }, meanbox);
    if (i < LINE.stations.length - 1 && LINE.mode !== "conwip") {
      const lab = LINE.mode === "bbs" ? "N" : "b";
      const inp = h("input", { type: "number", min: LINE.mode === "bbs" ? 1 : 0, step: 1, value: LINE.buffers[i], "aria-label": T("est.bufaria", { i: i + 1 }) });
      inp.addEventListener("input", () => { LINE.buffers[i] = inp.value === "" ? null : +inp.value; markDirty(); });
      side.append(h("span", { class: "field bufbox", title: LINE.mode === "bbs" ? T("est.buftitleN") : T("est.buftitleb") }, h("label", {}, `${lab} → ${i + 2}`), inp));
    }
    side.append(h("span", { class: "field" }, h("label", {}, " "), h("button", { class: "link", title: T("est.copytitle"), onclick: () => {
      LINE.stations = LINE.stations.map(() => JSON.parse(JSON.stringify(st))); markDirty(); renderLine();
    } }, T("est.copy"))));
    row.append(side);
    if (st.family === "samples") row.append(samplesEditor(st, () => { markDirty(); upd(); }, META.limits));
    box.append(row);
  });
}
function request() {
  const body = { mode: LINE.mode, stations: LINE.stations };
  if (LINE.mode.startsWith("conwip")) body.W = LINE.W;
  if (LINE.mode !== "conwip") body.buffers = LINE.buffers;
  return body;
}

// ------------------------------------------------------------------ results
function unitRate(thAbs) {
  const u = LINE.unit;
  const main = T("res.perunit", { x: fmtg(thAbs), u: unitLabel(u) });
  if (u === "min") return `${main} = ${T("res.perhour", { x: fmtg(thAbs * 60) })}`;
  if (u === "s") return `${main} = ${T("res.perhour", { x: fmtg(thAbs * 3600) })}`;
  return main;
}
function warnBox(r) {
  const ws = r.warnings_msg || [];
  if (!ws.length) return h("div", { class: "msg ok" }, T("res.allin"));
  return h("div", { class: "msg warn" }, h("b", {}, T("res.outside")), h("ul", {}, ...ws.map((m, i) => h("li", {}, I18N.msg(m, r.warnings[i])))));
}
// last thing shown in the results area, so that a language switch can redraw it without computing it again
let LAST = null;
function renderEstimate(r, sim) {
  LAST = { kind: "est", r, sim };
  const res = $("#results");
  const bandTxt = T("band." + r.band.name);
  const kp = (lab, big, ...sub) => h("div", { class: "card kpi" }, h("div", { class: "lab" }, lab), h("div", { class: "big" }, big), ...sub.map((x) => h("div", { class: "sub" }, x)));
  const bn = r.bottleneck.length > 3 ? T("res.nst", { n: r.bottleneck.length }) : T(r.bottleneck.length > 1 ? "res.stn" : "res.st1", { s: r.bottleneck.join(", ") });
  const boundTxt = r.W > 0 ? T("res.cwbound", { b: fmt(r.bound_norm, 4), w0: fmtg(r.W0) }) : T("res.bnbound");
  const grid = h("div", { class: "resgrid" },
    kp(T("res.th_norm"), fmt(r.th_norm, 4), T("res.meanseeds")),
    kp(T("res.th"), fmtg(r.th_abs), unitRate(r.th_abs)),
    kp(T("res.bound"), fmt(r.bound_norm, 4), T("res.rb", { tb: fmtg(r.t_b), rb: fmtg(r.r_b), u: unitLabel(LINE.unit) }), T("res.boundsub", { bt: boundTxt, bn })),
    kp(T("res.dis"), `${fmt(r.disagreement_pct, 3)}%`,
      h("span", {}, T("res.level"), h("span", { class: `pill ${r.band.name}` }, bandTxt), T("res.seeds", { a: fmt(r.th_seeds[0], 5), b: fmt(r.th_seeds[1], 5) })),
      T("res.bandtxt", { m: fmt(r.band.mean_error_pct, 2), p: fmt(r.band.p95_error_pct, 2) })));
  const out = [grid, warnBox(r)];
  const p = LINE.preset;
  if (p && p.reference && !LINE.dirty) {
    out.push(h("div", { class: "msg ok" }, T("res.ref", { ref: I18N.decimal(String(p.reference)), u: unitLabel(p.unit), est: fmtg(r.th_abs), d: fmt(100 * (r.th_abs / p.reference - 1), 2) })));
  }
  if (r.band.name !== "low" && !sim) out.push(h("div", { class: "msg warn" }, T("res.verify")));
  if (sim) out.push(renderSim(r, sim));
  out.push(renderHeat(r));
  res.replaceChildren(...out);
}
function renderSim(r, sim) {
  const ci = sim.ci_half;
  const t = h("table", {},
    h("thead", {}, h("tr", {}, h("th", {}, ""), h("th", { class: "num" }, "TH / r_b"), h("th", { class: "num" }, T("sim.thunit", { u: unitLabel(LINE.unit) })))),
    h("tbody", {},
      h("tr", {}, h("td", {}, T("sim.tr")), h("td", { class: "num" }, fmt(r.th_norm, 4)), h("td", { class: "num" }, fmtg(r.th_abs))),
      h("tr", {}, h("td", {}, T("sim.sim", { n: sim.n_reps })), h("td", { class: "num" }, `${fmt(sim.th_norm, 4)} ± ${fmt(ci, 4)}`),
        h("td", { class: "num" }, `${fmtg(sim.th_norm / r.t_b)} ± ${fmtg(ci / r.t_b)}`)),
      h("tr", {}, h("td", {}, T("sim.diff")), h("td", { class: "num" }, `${sim.diff_pct >= 0 ? "+" : ""}${fmt(sim.diff_pct, 2)}%`),
        h("td", { class: "num" }, T("sim.half", { h: fmt(100 * ci / sim.th_norm, 2) })))));
  return h("div", { class: "card", style: "margin-top:12px" }, h("h3", { style: "margin-top:0" }, T("sim.title")), h("div", { class: "tablewrap" }, t),
    h("p", { class: "small", style: "margin-top:8px" }, T("sim.note", { parts: sim.parts_per_rep.toLocaleString(I18N.lang === "it" ? "it-IT" : "en-GB"), sec: fmt(sim.seconds, 1) })));
}
function renderHeat(r) {
  const mu = META.norm.tok_mu, sd = META.norm.tok_sd, gmu = META.norm.g_mu, gsd = META.norm.g_sd;
  const K = r.tokens.length, F = 25, cw = 18, ch = Math.max(5, Math.min(16, Math.floor(420 / (K + 1)))), x0 = 50, y0 = 36;
  const W = x0 + F * cw + 10, H = y0 + (K + 1) * ch + 8;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: W, role: "img", "aria-label": T("heat.aria") });
  const col = (z) => {
    const a = Math.min(Math.abs(z) / 3, 1);
    return `color-mix(in srgb, ${z >= 0 ? "var(--accent)" : "var(--accent-2)"} ${Math.round(85 * a)}%, var(--surface))`;
  };
  const groups = [[0, 16, T("heat.q")], [16, 1, "t/tb"], [17, 1, "SCV"], [18, 4, T("heat.buf")], [22, 3, T("heat.pos")]];
  for (const [a, n, lab] of groups) {
    svg.append(s("text", { x: x0 + (a + n / 2) * cw, y: 14, "text-anchor": "middle" }, lab));
    svg.append(s("line", { x1: x0 + a * cw + 1, x2: x0 + (a + n) * cw - 1, y1: 20, y2: 20, stroke: css("--line") }));
  }
  svg.append(s("text", { x: x0 - 6, y: y0 - 6 + ch / 2 + 3, "text-anchor": "end" }, T("heat.global")));
  r.global_token.forEach((v, j) => {
    const rect = s("rect", { x: x0 + j * cw, y: y0 - 6, width: cw - 1, height: ch - 1, fill: col((v - gmu[j]) / gsd[j]) });
    rect.append(s("title", {}, `${META.feat_gl[j]} = ${fmtg(v)}`));
    svg.append(rect);
  });
  r.tokens.forEach((row, i) => {
    if (K <= 30 || i % 5 === 0 || i === K - 1) svg.append(s("text", { x: x0 - 6, y: y0 + (i + 1) * ch + ch / 2 + 3, "text-anchor": "end" }, `${i + 1}`));
    row.forEach((v, j) => {
      const rect = s("rect", { x: x0 + j * cw, y: y0 + (i + 1) * ch, width: cw - 1, height: ch - 1, fill: col((v - mu[j]) / sd[j]) });
      rect.append(s("title", {}, T("heat.cell", { i: i + 1, f: META.feat_st[j], v: fmtg(v) })));
      svg.append(rect);
    });
  });
  return h("details", { class: "card heat", style: "margin-top:12px" }, h("summary", {}, T("heat.summary")),
    h("p", { class: "small", style: "margin:8px 0" }, T("heat.note")),
    h("div", { style: "overflow-x:auto" }, svg));
}
function showError(e, prefixKey) {
  LAST = { kind: "err", e, prefixKey };
  const txt = errText(e);
  $("#results").replaceChildren(h("div", { class: "msg err" }, prefixKey ? T(prefixKey, { m: txt }) : txt));
}
async function run(sim) {
  const btn = sim ? $("#sim") : $("#go");
  const other = sim ? $("#go") : $("#sim");
  btn.disabled = true; other.disabled = true;
  const res = $("#results");
  const label = h("span", {}, sim ? T("run.sim") : T("run.est"));
  const status = h("p", { class: "small" }, h("span", { class: "spin" }), label);
  res.replaceChildren(status);
  LAST = null;
  let ctrl = null;
  try {
    if (!MODEL_READY) {                       // the network is still downloading: wait for it, then go on
      label.textContent = T("run.model");
      try { await ensureModel(); } catch (e) { showError(e, "model.failed"); return; }
      label.textContent = sim ? T("run.sim") : T("run.est");
    }
    if (sim) {
      ctrl = new AbortController();
      status.append(" ", h("button", { class: "link", onclick: () => ctrl.abort() }, T("run.cancel")));
      const onProgress = (done, frac, reps) => { label.textContent = T("run.simprog", { i: Math.min(done + 1, reps), n: reps, p: Math.round(100 * frac) }); };
      const r = await api("/api/simulate", { ...request(), reps: +$("#reps").value }, { onProgress, signal: ctrl.signal });
      renderEstimate(r.estimate, r.simulation);
    } else {
      renderEstimate(await api("/api/predict", request()));
    }
    res.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    showError(e);
  } finally { btn.disabled = false; other.disabled = false; }
}

// ------------------------------------------------------------------ network download (28 MB, once per visit)
let MODEL_READY = false;
function modelStatus(m) {
  const box = $("#modelstatus");
  if (!box) return;
  const mb = (x) => I18N.decimal((x / 1e6).toFixed(1));
  MODEL_READY = m.state === "ready";
  box.className = "small modelstatus " + m.state;
  if (m.state === "loading") {
    box.replaceChildren(h("span", { class: "spin" }), m.total ? T("model.loading", { a: mb(m.loaded), b: mb(m.total) }) : T("model.loadingn", { a: mb(m.loaded) }));
    if (m.total) box.append(h("progress", { max: m.total, value: m.loaded }));
  } else if (m.state === "starting") {
    box.replaceChildren(h("span", { class: "spin" }), T("model.starting"));
  } else if (m.state === "ready") {
    box.replaceChildren(T("model.ready", { mb: mb(m.loaded) }));
  } else if (m.state === "error") {
    box.replaceChildren(T("model.failed", { m: String((m.error && m.error.message) || m.error) }), " ",
      h("button", { class: "link", onclick: () => { ensureModel().catch(() => {}); } }, T("model.retry")));
  } else box.replaceChildren();
}

// ------------------------------------------------------------------ accuracy tables
function renderAccuracy() {
  const A = META.accuracy[I18N.lang] || META.accuracy.en;
  const dash = (x) => I18N.lang === "it" ? String(x).replace(/(\d)-(\d)/g, "$1–$2") : String(x);
  $("#acc-main").replaceChildren(
    h("thead", {}, h("tr", {}, h("th", {}, T("acc.set")), h("th", {}, "K"), h("th", { class: "num" }, T("acc.floor")), h("th", { class: "num" }, "MAPE %"))),
    h("tbody", {}, ...A.main.map(([n, k, f, m]) => h("tr", {}, h("td", {}, n), h("td", {}, dash(k)), h("td", { class: "num" }, fmt(f, 3)), h("td", { class: "num" }, fmt(m, 3))))));
  $("#acc-base").replaceChildren(
    h("thead", {}, h("tr", {}, h("th", {}, T("acc.lines")), h("th", {}, T("acc.method")), h("th", { class: "num" }, T("acc.mmape")), h("th", { class: "num" }, T("acc.tmape")))),
    h("tbody", {}, ...A.baselines.map(([n, m, a, b]) => h("tr", {}, h("td", {}, dash(n)), h("td", {}, m), h("td", { class: "num" }, dash(I18N.decimal(String(a)))), h("td", { class: "num" }, dash(I18N.decimal(String(b))))))));
  $("#acc-notes").replaceChildren(h("li", {}, A.source), ...A.notes.map((n) => h("li", {}, n)));
}

// ------------------------------------------------------------------ init
async function init() {
  META = await api("/api/meta");
  drawSeq();
  txRender();
  renderAccuracy();
  const sel = $("#preset");
  presetOptions();
  sel.addEventListener("change", () => setPreset(META.presets[+sel.value]));
  $("#K").addEventListener("change", (e) => resize(+e.target.value));
  $("#mode").addEventListener("change", (e) => {
    LINE.mode = e.target.value;
    if (LINE.mode === "bbs") LINE.buffers = LINE.buffers.map((b) => Math.max(1, b ?? 1));
    markDirty(); renderLine();
  });
  $("#W").addEventListener("input", (e) => { LINE.W = +e.target.value; markDirty(); });
  $("#unit").addEventListener("change", (e) => { LINE.unit = e.target.value; renderLine(); });
  $("#allbufb").addEventListener("click", () => { LINE.buffers = LINE.buffers.map(() => +$("#allbufv").value); markDirty(); renderLine(); });
  $("#go").addEventListener("click", () => run(false));
  $("#sim").addEventListener("click", () => run(true));
  $("#export").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify({ ...request(), unit: LINE.unit }, null, 1)], { type: "application/json" });
    const a = h("a", { href: URL.createObjectURL(blob), download: "line.json" });
    document.body.append(a); a.click(); a.remove();
  });
  $("#importb").addEventListener("click", () => $("#importf").click());
  $("#importf").addEventListener("change", async (e) => {
    try {
      const j = JSON.parse(await e.target.files[0].text());
      if (!Array.isArray(j.stations) || j.stations.length < 2) throw new MsgError({ key: "err.nostations" });
      setPreset({ name: "loaded", mode: j.mode || "bas", W: j.W || 10, unit: j.unit || "min",
        buffers: j.buffers || Array(j.stations.length - 1).fill(2), stations: j.stations.slice(0, META.limits.K_MAX) });
      LINE.preset = null; LINE.loaded = true; presetNote();
    } catch (err) { showError(err, "err.load"); }
  });
  setPreset(META.presets[0]);
  I18N.onchange(relabel);
  onModel((m) => { MODEL_STATE = () => m; modelStatus(m); });
  ensureModel().catch(() => {});
}
function presetOptions() {
  const sel = $("#preset"), v = sel.value;
  sel.replaceChildren(...META.presets.map((p, i) => h("option", { value: i }, pName(p))));
  if (v !== "") sel.value = v;
}
// language switch: redraw everything built by this script, keeping the line and the last result
function relabel() {
  if (!META) return;
  drawSeq();
  txRender(true);
  renderAccuracy();
  presetOptions();
  presetNote();
  renderLine();
  modelStatus(MODEL_STATE());
  if (LAST && LAST.kind === "est") renderEstimate(LAST.r, LAST.sim);
  else if (LAST && LAST.kind === "err") showError(LAST.e, LAST.prefixKey);
}
init().catch((e) => {
  const box = h("div", { class: "msg err" });
  const draw = () => { box.textContent = T("err.nostart", { m: errText(e) }); };
  draw(); I18N.onchange(draw);
  document.body.prepend(box);
});
