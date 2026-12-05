// Local replacement of the endpoints of the original server (/api/meta, /api/station, /api/predict, /api/simulate):
// same return shapes, computed in this page. The network runs through an injected function, so that the same code
// serves the browser (onnxruntime-web) and the node tests (onnxruntime-node):
//   runModel(tokens Float32Array [B*L*25], mask Uint8Array [B*L], glob Float32Array [B*8], B, L) -> Float32Array [2*B]
//   runSim(payload, hooks) -> result of core.simulateLine (in the browser: a Web Worker)
// Errors are thrown as {error: English text, msg: {code, params}}, the body the server returned.
import DATA from "./data.js";
import * as core from "./core.js";

export const SIM_K_MAX = 100;
export const SIM_REPS = [3, 10];
export const SIM_TIMEOUT = 600;            // seconds: the worker is stopped after this (the page also has a Stop button)

function fail(m) { return { error: core.msgText(m), msg: m }; }
function wrap(fn) {
  try { return fn(); } catch (e) {
    if (e instanceof core.InputError) throw fail(e.msg);
    throw e;
  }
}

export function sampleStationForPlot(st) {
  if (st.family === "deterministic") return new Float64Array(20000).fill(1);
  return core.sample({ ...st, mean: 1.0 }, 20000, new core.Rng("plot|1"));
}

export function createBackend({ runModel, runSim }) {
  function meta() {
    return {
      families: DATA.families, train: DATA.train,
      limits: { K_MAX: DATA.limits.K_MAX, MAX_SAMPLES_STATION: DATA.limits.MAX_SAMPLES_STATION,
        MAX_SAMPLES_TOTAL: DATA.limits.MAX_SAMPLES_TOTAL, MIN_SAMPLES_STATION: DATA.limits.MIN_SAMPLES_STATION,
        SIM_K_MAX, SIM_REPS, SIM_TIMEOUT },
      presets: DATA.presets, accuracy: DATA.accuracy, bands: DATA.bands, feat_st: DATA.feat_st, feat_gl: DATA.feat_gl,
      n_params: DATA.n_params, norm: DATA.norm,
    };
  }

  function station(spec) {
    const [st, x, w] = wrap(() => core.parseStation(spec));
    const q = core.stationQuantiles(st, x);
    let s;
    if (x === null) s = sampleStationForPlot(st);
    else { let m = 0; for (const v of x) m += v; m /= x.length; s = Float64Array.from(x, (v) => v / m); }
    const sorted = Float64Array.from(s).sort();
    const hi = Math.max(core.quantileSorted(sorted, 0.995), q[15]) * 1.08;
    const bins = 60, counts = new Float64Array(bins);
    for (const v0 of s) {
      const v = Math.min(Math.max(v0, 0), hi);
      let k = Math.floor(v / hi * bins);
      if (k >= bins) k = bins - 1;
      if (k >= 0) counts[k] += 1;
    }
    const width = hi / bins;
    const hist = Array.from(counts, (c) => c / (s.length * width));
    const edges = Array.from({ length: bins + 1 }, (_, i) => i * hi / bins);
    const lv = Array.from({ length: 200 }, (_, i) => 0.0025 + i * (0.9975 - 0.0025) / 199);
    return {
      mean: st.mean, scv: st.scv, family: st.family, quantiles: q, levels: core.Q_LEVELS.slice(),
      token_q: q.map(Math.log1p), token_scv: Math.log1p(st.scv), hist, edges,
      qf_levels: lv, qf: lv.map((u) => core.quantileSorted(sorted, u)), warnings: w.map(core.msgText), warnings_msg: w,
      atoms: ["failure", "deterministic", "empirical"].includes(st.family),
    };
  }

  async function estimate(line) {
    const { tok, g, tB, W0 } = core.build(line);
    const K = line.K;
    const mask = new Uint8Array(K).fill(1);
    const p = await runModel(tok, mask, g, 1, K);
    const p0 = p[0], p1 = p[1];
    const m = (p0 + p1) / 2;
    const d = 100 * Math.abs(p0 - p1) / m;
    const b = core.band(d);
    const means = line.stations.map((s) => s.mean);
    const mx = Math.max(...means);
    const r5 = (v) => Math.round(v * 1e5) / 1e5;
    const tokens = [];
    for (let i = 0; i < K; i++) tokens.push(Array.from(tok.subarray(i * 25, i * 25 + 25), r5));
    return {
      th_norm: m, th_seeds: [p0, p1], disagreement_pct: d,
      band: { name: b.name, mean_error_pct: b.mean_error, p95_error_pct: b.p95_error },
      t_b: tB, r_b: 1 / tB, th_abs: m / tB, W0,
      bound_norm: core.bounds(means, line.W),
      bottleneck: means.map((v, i) => (v >= mx * (1 - 1e-12) ? i + 1 : 0)).filter((i) => i > 0),
      warnings: line.warnings, warnings_msg: line.warnings_msg, K: line.K, mode: line.mode, W: line.W,
      tokens, global_token: Array.from(g, r5), means, scvs: line.stations.map((s) => s.scv),
    };
  }

  async function predict(req) {
    const line = wrap(() => core.parseLine(req));
    const t0 = Date.now();
    const out = await estimate(line);
    out.seconds = (Date.now() - t0) / 1000;
    return out;
  }

  // hooks: {onProgress(done, frac, reps), signal: AbortSignal}
  async function simulate(req, hooks = {}) {
    const [line, reps] = wrap(() => [core.parseLine(req), core.num(req, "reps", SIM_REPS[0], SIM_REPS[1], 5, true)]);
    if (line.K > SIM_K_MAX) throw fail(core.msg("sim_k", { kmax: SIM_K_MAX }));
    const payload = { stations: line.stations, samples: line.samples, buf: line.buf, W: line.W, mode: line.mode, reps };
    let sim;
    try {
      sim = await runSim(payload, hooks);
    } catch (e) {
      if (e && e.msg) throw e;
      throw fail(core.msg("sim_failed", { detail: String((e && e.message) || e).slice(0, 200) }));
    }
    const est = await estimate(line);
    sim.diff_pct = 100 * (est.th_norm / sim.th_norm - 1);
    return { estimate: est, simulation: sim };
  }

  return { meta, station, predict, simulate, estimate };
}
