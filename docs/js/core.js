// Core of the estimator, without DOM: random numbers, samplers of the distribution families, station quantiles,
// messages, validation of stations and lines, tokens, bounds, max-plus simulation of the line.
// The estimator and the simulation worker share the sampling and simulation conventions of sim/famiglie.py and sim/maxplus.py.
import DATA from "./data.js";

export const N_QUANTILES = 16;
export const Q_LEVELS = DATA.q_levels;                  // (k + 0.5) / 16
export const N_SAMPLES_Q = DATA.n_samples_q;            // 100,000 draws per station, as in training
export const QSEED = 20261121;
export const UNLIMITED = -1;
export const LIMITS = DATA.limits;
export const TRAIN = DATA.train;
export const FAMILIES = DATA.families;
export const MODES = ["bas", "bbs", "conwip", "conwip_bas"];
const { K_MAX, MAX_SAMPLES_STATION, MAX_SAMPLES_TOTAL, MIN_SAMPLES_STATION, W_MAX, BUF_MAX } = LIMITS;

// ------------------------------------------------------------------------------------------------ random numbers
// xoshiro128** (Blackman & Vigna), 53-bit doubles from two outputs; seeded from a 128-bit string hash (cyrb128).
export function hash128(str) {
  let h1 = 1779033703, h2 = 3144134277, h3 = 1013904242, h4 = 2773480762;
  for (let i = 0; i < str.length; i++) {
    const k = str.charCodeAt(i);
    h1 = h2 ^ Math.imul(h1 ^ k, 597399067);
    h2 = h3 ^ Math.imul(h2 ^ k, 2869860233);
    h3 = h4 ^ Math.imul(h3 ^ k, 951274213);
    h4 = h1 ^ Math.imul(h4 ^ k, 2716044179);
  }
  h1 = Math.imul(h3 ^ (h1 >>> 18), 597399067);
  h2 = Math.imul(h4 ^ (h2 >>> 22), 2869860233);
  h3 = Math.imul(h1 ^ (h3 >>> 17), 951274213);
  h4 = Math.imul(h2 ^ (h4 >>> 19), 2716044179);
  h1 ^= (h2 ^ h3 ^ h4); h2 ^= h1; h3 ^= h1; h4 ^= h1;
  return [h1 >>> 0, h2 >>> 0, h3 >>> 0, h4 >>> 0];
}

export class Rng {
  constructor(seedString) {
    const s = hash128(String(seedString));
    this.a = s[0] | 0; this.b = s[1] | 0; this.c = s[2] | 0; this.d = s[3] | 0;
    if ((this.a | this.b | this.c | this.d) === 0) this.a = 1;
    this.spare = NaN;
    for (let i = 0; i < 16; i++) this.u32();        // decorrelate from the hash
  }
  u32() {
    const b5 = Math.imul(this.b, 5);
    const r = Math.imul((b5 << 7) | (b5 >>> 25), 9);
    const t = this.b << 9;
    this.c ^= this.a; this.d ^= this.b; this.b ^= this.c; this.a ^= this.d;
    this.c ^= t;
    this.d = (this.d << 11) | (this.d >>> 21);
    return r >>> 0;
  }
  random() {                                         // uniform in [0, 1), 53 bits
    return ((this.u32() >>> 5) * 67108864 + (this.u32() >>> 6)) / 9007199254740992;
  }
  normal() {                                         // Marsaglia polar method
    if (this.spare === this.spare) { const z = this.spare; this.spare = NaN; return z; }
    let u, v, s;
    do { u = 2 * this.random() - 1; v = 2 * this.random() - 1; s = u * u + v * v; } while (s >= 1 || s === 0);
    const f = Math.sqrt(-2 * Math.log(s) / s);
    this.spare = v * f;
    return u * f;
  }
  gamma(a) {                                         // shape a, scale 1 (Marsaglia & Tsang 2000; a < 1 by boosting)
    if (a < 1) {
      const g = this.gamma(a + 1);
      return g * Math.pow(this.random(), 1 / a);
    }
    const d = a - 1 / 3, c = 1 / Math.sqrt(9 * d);
    for (;;) {
      let x, v;
      do { x = this.normal(); v = 1 + c * x; } while (v <= 0);
      v = v * v * v;
      const u = this.random();
      if (u < 1 - 0.0331 * x * x * x * x) return d * v;
      if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  }
  exponential() { return -Math.log(1 - this.random()); }
  geometric(r) {                                     // number of trials to the first success, on {1, 2, ...}
    if (r >= 1) return 1;
    const k = Math.ceil(Math.log(1 - this.random()) / Math.log1p(-r));
    return k < 1 ? 1 : k;
  }
}

// ------------------------------------------------------------------------------------------------ special functions
const LANCZOS = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
  12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
export function gammaFn(x) {                         // Lanczos (g = 7, n = 9), relative error ~1e-15
  if (x < 0.5) return Math.PI / (Math.sin(Math.PI * x) * gammaFn(1 - x));
  x -= 1;
  let a = LANCZOS[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += LANCZOS[i] / (x + i);
  return Math.sqrt(2 * Math.PI) * Math.pow(t, x + 0.5) * Math.exp(-t) * a;
}

export function weibullShapeForScv(scv) {            // same bisection as famiglie._weibull_shape_for_scv
  const cv = Math.sqrt(scv);
  const cvOf = (k) => { const g1 = gammaFn(1 + 1 / k); return Math.sqrt(Math.max(gammaFn(1 + 2 / k) / (g1 * g1) - 1, 0)); };
  let lo = 0.2, hi = 80.0;
  for (let i = 0; i < 80; i++) {
    const mid = Math.sqrt(lo * hi);
    if (cvOf(mid) > cv) lo = mid; else hi = mid;
  }
  return Math.sqrt(lo * hi);
}

// ------------------------------------------------------------------------------------------------ samplers
// sample(st, n, rng, out): n times with mean st.mean, as famiglie.sample (same parametrisation by mean and SCV).
export function sample(st, n, rng, out) {
  const x = out || new Float64Array(n);
  const mu = st.mean, fam = st.family;
  if (fam === "gamma" || fam === "erlang") {
    const a = 1 / st.scv, sc = mu / a;
    for (let j = 0; j < n; j++) x[j] = rng.gamma(a) * sc;
  } else if (fam === "exponential") {
    for (let j = 0; j < n; j++) x[j] = rng.exponential() * mu;
  } else if (fam === "lognormal") {
    const s2 = Math.log1p(st.scv), m = -s2 / 2, s = Math.sqrt(s2);
    for (let j = 0; j < n; j++) x[j] = Math.exp(m + s * rng.normal()) * mu;
  } else if (fam === "weibull") {
    const k = st.shape, sc = mu / gammaFn(1 + 1 / k), ik = 1 / k;
    for (let j = 0; j < n; j++) x[j] = Math.pow(-Math.log(1 - rng.random()), ik) * sc;
  } else if (fam === "deterministic") {
    for (let j = 0; j < n; j++) x[j] = mu;
  } else if (fam === "bimodal") {
    const w = st.w, m1 = 1 / (1 - w + w * st.ratio), a = 1 / st.scv_c;
    const fast = m1 / a * mu, slow = m1 * st.ratio / a * mu;
    for (let j = 0; j < n; j++) { const sl = rng.random() < w; x[j] = rng.gamma(a) * (sl ? slow : fast); }
  } else if (fam === "empirical") {
    const v = st.vals, k = v.length;
    if (!st.probs) {
      for (let j = 0; j < n; j++) x[j] = v[Math.min(k - 1, Math.floor(rng.random() * k))] * mu;
    } else {
      const cdf = new Float64Array(k);
      let c = 0;
      for (let i = 0; i < k; i++) { c += st.probs[i]; cdf[i] = c; }
      for (let j = 0; j < n; j++) {
        const u = rng.random() * c;
        let i = 0;
        while (i < k - 1 && u >= cdf[i]) i++;
        x[j] = v[i] * mu;
      }
    }
  } else if (fam === "failure") {
    const p = st.p, r = st.r, sc = mu / (1 + p / r);
    for (let j = 0; j < n; j++) x[j] = (rng.random() < p ? 1 + rng.geometric(r) : 1) * sc;
  } else if (fam === "uniform") {
    const h = Math.sqrt(3 * st.scv);
    for (let j = 0; j < n; j++) x[j] = (1 - h + 2 * h * rng.random()) * mu;
  } else {
    throw new Error("unknown family " + fam);
  }
  return x;
}

// numpy's default ('linear') quantile of a sorted sample
export function quantileSorted(a, q) {
  const n = a.length, h = (n - 1) * q;
  const lo = Math.floor(h), hi = Math.min(lo + 1, n - 1), t = h - lo;
  const x = a[lo], y = a[hi], d = y - x;
  return t >= 0.5 ? y - d * (1 - t) : x + d * t;
}
export function quantiles(arr, levels) {
  const a = Float64Array.from(arr).sort();
  return levels.map((q) => quantileSorted(a, q));
}

function stableStringify(o) {
  if (Array.isArray(o)) return "[" + o.map(stableStringify).join(",") + "]";
  if (o && typeof o === "object") return "{" + Object.keys(o).sort().map((k) => JSON.stringify(k) + ":" + stableStringify(o[k])).join(",") + "}";
  return JSON.stringify(o);
}
function stKey(st) {
  const o = {};
  for (const k of Object.keys(st)) if (k !== "mean" && k !== "c" && k !== "n") o[k] = st[k];
  return stableStringify(o);
}

// one random stream per (parameters, position), as core._quantiles_cached: identical stations at different positions
// get independent sampling noise, which averages out across the line
const QCACHE = new Map();
const QCACHE_MAX = 8192;
export function stationQuantiles(st, x = null, pos = 0) {
  if (x) {
    let m = 0;
    for (const v of x) m += v;
    m /= x.length;
    return quantiles(x.map((v) => v / m), Q_LEVELS);
  }
  if (st.family === "deterministic") return new Array(N_QUANTILES).fill(1);
  const key = stKey(st) + "#" + pos;
  let q = QCACHE.get(key);
  if (!q) {
    const rng = new Rng(`${QSEED}|${key}`);
    const s = sample({ ...st, mean: 1 }, N_SAMPLES_Q, rng).sort();
    q = Q_LEVELS.map((u) => quantileSorted(s, u));
    if (QCACHE.size >= QCACHE_MAX) QCACHE.delete(QCACHE.keys().next().value);
    QCACHE.set(key, q);
  }
  return q.slice();
}
export function clearQuantileCache() { QCACHE.clear(); }

// ------------------------------------------------------------------------------------------------ messages
// Every error and warning is a code with parameters (as core.MSG). English text here, Italian in i18n.js.
export const MSG = DATA.msg;
export function msg(code, params = {}) { return { code, params }; }

export function pyG(x) {                             // Python's format(x, "g")
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  if (x === 0) return "0";
  const e = x.toExponential(5);
  const [mant, ex] = e.split("e");
  const exp = parseInt(ex, 10);
  if (exp < -4 || exp >= 6) {
    const m = mant.includes(".") ? mant.replace(/0+$/, "").replace(/\.$/, "") : mant;
    return `${m}e${exp < 0 ? "-" : "+"}${String(Math.abs(exp)).padStart(2, "0")}`;
  }
  let s = x.toFixed(Math.max(0, 5 - exp));
  if (s.includes(".")) s = s.replace(/0+$/, "").replace(/\.$/, "");
  return s;
}
export function msgText(m) {
  const tpl = MSG[m.code] || m.code;
  return tpl.replace(/\{(\w+)(?::([^}]*))?\}/g, (_, k, spec) => {
    const v = m.params[k];
    if (v && typeof v === "object" && !Array.isArray(v) && v.code) return msgText(v);
    if (Array.isArray(v)) return v.slice(0, 8).map(String).join(", ") + (v.length > 8 ? "…" : "");
    if (typeof v === "number") {
      if (spec === "g") return pyG(v);
      const f = spec && /^\.(\d+)f$/.exec(spec);
      if (f) return v.toFixed(+f[1]);
    }
    return String(v);
  });
}
export class InputError extends Error {
  constructor(code, params = {}) {
    const m = msg(code, params);
    super(msgText(m));
    this.msg = m;
  }
}

function toFloat(v) {                                // Python float(v) for JSON values
  if (typeof v === "number") return v;
  if (typeof v === "boolean") return v ? 1 : 0;
  if (typeof v === "string" && v.trim() !== "") {
    const t = v.trim().toLowerCase();
    if (/^[+-]?(inf|infinity)$/.test(t)) return t.startsWith("-") ? -Infinity : Infinity;
    if (/^[+-]?nan$/.test(t)) return NaN;
    const x = Number(t.replace(/_/g, ""));
    if (!Number.isNaN(x)) return x;
  }
  return undefined;
}
export function num(d, key, lo = null, hi = null, def = null, integer = false) {
  let v = d[key] === undefined ? def : d[key];
  if (v === null || v === undefined) throw new InputError("missing_param", { key });
  v = toFloat(v);
  if (v === undefined) throw new InputError("not_number", { key });
  if (!Number.isFinite(v)) throw new InputError("not_finite", { key });
  if (integer) {
    if (Math.abs(v - Math.round(v)) > 1e-9) throw new InputError("not_integer", { key });
    v = Math.round(v);
  }
  if (lo !== null && v < lo) throw new InputError("below", { key, v, lo });
  if (hi !== null && v > hi) throw new InputError("above", { key, v, hi });
  return v;
}

// ------------------------------------------------------------------------------------------------ stations and lines
export function failureMoments(p, r) {
  const m = 1 + p / r;
  const m2 = (1 - p) + p * (1 + 2 / r + (2 - r) / (r * r));
  return [m, m2 / (m * m) - 1];
}

// user spec -> [st (format of famiglie.py), samples or null, warnings]
export function parseStation(spec) {
  if (!spec || typeof spec !== "object" || Array.isArray(spec)) throw new InputError("station_object");
  const fam = spec.family;
  if (!FAMILIES.includes(fam)) throw new InputError("unknown_family", { fam: String(fam).slice(0, 40) });
  const w = [];
  if (fam === "samples") {
    let x = spec.samples;
    if (!Array.isArray(x)) throw new InputError("samples_list");
    if (x.length < MIN_SAMPLES_STATION || x.length > MAX_SAMPLES_STATION) {
      throw new InputError("samples_count", { lo: MIN_SAMPLES_STATION, hi: MAX_SAMPLES_STATION, n: x.length });
    }
    x = x.map((v) => { const f = toFloat(v); if (f === undefined) throw new InputError("samples_numbers"); return f; });
    if (!x.every((v) => Number.isFinite(v) && v >= 0)) throw new InputError("samples_finite");
    let m = 0;
    for (const v of x) m += v;
    m /= x.length;
    if (!(m > 0)) throw new InputError("samples_zero");
    let s2 = 0;
    for (const v of x) s2 += (v - m) * (v - m);
    const scv = s2 / x.length / (m * m);             // population variance, as the 'empirical' family
    const st = { family: "empirical", mean: m, scv, vals: x.map((v) => v / m), probs: null, n: x.length };
    if (x.length < 200) w.push(msg("w_few_samples", { n: x.length }));
    if (scv > 2.5) w.push(msg("w_samples_scv", { scv }));
    return [st, x, w];
  }
  if (fam === "failure") {
    const c = num(spec, "c", 1e-9, 1e9), p = num(spec, "p", 1e-6, 0.95), r = num(spec, "r", 1e-4, 1.0);
    const [mm, scv] = failureMoments(p, r);
    const st = { family: "failure", mean: c * mm, p, r, scv, c };
    const e = r / (r + p), R = TRAIN.failure;
    if (!(R.r[0] <= r && r <= R.r[1])) w.push(msg("w_fail_r", { r, lo: R.r[0], hi: R.r[1] }));
    if (e < R.e[0]) w.push(msg("w_fail_e_low", { e, lo: R.e[0] }));
    // The upper efficiency limit describes the transfer lines with a common base time.
    if (e > R.e[1] && p > 0) w.push(msg("w_fail_e_high", { e, hi: R.e[1] }));
    return [st, null, w];
  }
  const m = num(spec, "mean", 1e-9, 1e9);
  let st;
  if (fam === "exponential") st = { family: "exponential", mean: m, scv: 1.0 };
  else if (fam === "deterministic") st = { family: "deterministic", mean: m, scv: 0.0 };
  else if (["gamma", "lognormal", "weibull", "near_det"].includes(fam)) {
    const scv = num(spec, "scv", 1e-4, 50.0);
    const f = fam === "near_det" ? "gamma" : fam;
    if (fam === "weibull") {
      if (!(scv >= 0.005 && scv <= 20)) throw new InputError("weibull_scv");
      st = { family: "weibull", mean: m, scv, shape: weibullShapeForScv(scv) };
    } else {
      st = { family: f, mean: m, scv };
    }
    const [lo, hi] = TRAIN.scv[f];
    if (!(lo <= scv && scv <= hi)) w.push(msg("w_scv", { fam: f, scv, lo, hi }));
  } else if (fam === "erlang") {
    const k = num(spec, "k", 1, 200, null, true);
    st = { family: "erlang", mean: m, k, scv: 1 / k };
    const [lo, hi] = TRAIN.erlang_k;
    if (!(lo <= k && k <= hi)) w.push(msg("w_erlang", { k, lo, hi }));
  } else if (fam === "bimodal") {
    const wt = num(spec, "w", 0.001, 0.999), ratio = num(spec, "ratio", 1.0001, 100.0), scvC = num(spec, "scv_c", 1e-4, 1.0);
    const m1 = 1 / (1 - wt + wt * ratio), m2 = m1 * ratio;
    const scv = ((1 - wt) * m1 * m1 * (1 + scvC) + wt * m2 * m2 * (1 + scvC)) - 1.0;
    st = { family: "bimodal", mean: m, w: wt, ratio, scv_c: scvC, scv };
    for (const [key, val] of [["w", wt], ["ratio", ratio], ["scv_c", scvC]]) {
      const [lo, hi] = TRAIN.bimodal[key];
      if (!(lo <= val && val <= hi)) w.push(msg("w_bimodal", { key, v: val, lo, hi }));
    }
  } else if (fam === "uniform") {
    const scv = num(spec, "scv", 1e-6, 0.3333);
    st = { family: "uniform", mean: m, scv };
    w.push(msg("w_uniform"));
    const [lo, hi] = TRAIN.uniform_scv;
    if (!(lo <= scv && scv <= hi)) w.push(msg("w_uniform_scv", { scv, lo, hi }));
  } else {
    throw new InputError("unknown_family", { fam: String(fam).slice(0, 40) });
  }
  return [st, null, w];
}

export function parseLine(req) {
  if (!req || typeof req !== "object" || Array.isArray(req)) throw new InputError("request_object");
  const mode = req.mode;
  if (!MODES.includes(mode)) throw new InputError("mode_invalid", { modes: MODES.join(", ") });
  const stations = req.stations;
  if (!Array.isArray(stations) || stations.length < 2 || stations.length > K_MAX) throw new InputError("stations_count", { kmax: K_MAX });
  const K = stations.length;
  const warns = [], sts = [], xs = [], perMsg = new Map();
  let nTot = 0;
  stations.forEach((s, i) => {
    let st, x, w;
    try { [st, x, w] = parseStation(s); } catch (e) {
      if (e instanceof InputError) throw new InputError("station_error", { station: i + 1, detail: e.msg });
      throw e;
    }
    if (x) {
      nTot += x.length;
      if (nTot > MAX_SAMPLES_TOTAL) throw new InputError("samples_total", { max: MAX_SAMPLES_TOTAL });
    }
    sts.push(st); xs.push(x);
    for (const m of w) {
      const k = stableStringify(m);
      if (!perMsg.has(k)) perMsg.set(k, { m, ii: [] });
      perMsg.get(k).ii.push(i + 1);
    }
  });
  for (const { m, ii } of perMsg.values()) {
    warns.push(ii.length === 1 ? msg("at_station", { station: ii[0], detail: m }) : msg("at_stations", { stations: ii, n: ii.length, detail: m }));
  }
  let W = 0;
  if (mode === "conwip" || mode === "conwip_bas") W = num(req, "W", 1, W_MAX, null, true);
  let buf;
  if (mode === "conwip") {
    buf = new Array(K).fill(UNLIMITED);
  } else {
    const b = req.buffers;
    if (!Array.isArray(b) || b.length !== K - 1) throw new InputError("buffers_count", { n: K - 1 });
    const lo = mode === "bbs" ? 1 : 0;
    let bb;
    try { bb = b.map((v) => num({ b: v }, "b", lo, BUF_MAX, null, true)); } catch (e) {
      if (e instanceof InputError) throw new InputError("buffers_error", { detail: e.msg });
      throw e;
    }
    buf = [...bb, UNLIMITED];
    // general lines (reliable stations, no BBS) were trained with buffers of 0-10 places; lines with failures or BBS with 0-40
    const general = mode !== "bbs" && !sts.some((s) => s.family === "failure");
    const [loT, hiT] = mode === "bbs" ? TRAIN.bbs_N : (general ? [0, 10] : TRAIN.bas_b);
    const out = [];
    bb.forEach((v, i) => { if (!(loT <= v && v <= hiT)) out.push(i + 1); });
    if (out.length) warns.push(msg(out.length === 1 ? "w_buffer_one" : "w_buffer_many", { stations: out, lo: loT, hi: hiT }));
  }
  const means = sts.map((s) => s.mean);
  const mx = Math.max(...means);
  const tRel = means.map((m) => m / mx);
  // general lines were trained up to 40 stations, lines with failures or BBS up to 60
  const kmax = (mode !== "bbs" && !sts.some((s) => s.family === "failure")) ? 40 : TRAIN.K[1];
  if (K > kmax) warns.unshift(msg("w_K", { K, kmax }));
  const low = [];
  tRel.forEach((t, i) => { if (t < TRAIN.t_rel_min - 1e-9) low.push(i + 1); });
  if (low.length) warns.push(msg(low.length === 1 ? "w_lowmean_one" : "w_lowmean_many", { stations: low }));
  let W0 = 0;
  for (const t of tRel) W0 += t;
  if (W > 0) {
    const r = W / W0, [lo, hi] = TRAIN.W_over_W0;
    if ((r < lo && W > 1) || r > hi) warns.push(msg("w_W", { r, lo, hi, W0 }));
  }
  return { K, mode, W, buf, stations: sts, samples: xs, warnings: warns.map(msgText), warnings_msg: warns, W0 };
}

// station tokens (25 features) and global token (8), exactly as core.line_tokens / model/collect_v3.py
export function lineTokens(qs, means, scvs, buf, W, bbs) {
  const K = means.length;
  let tB = -Infinity;
  for (const m of means) if (m > tB) tB = m;
  const b = buf.slice();
  b[K - 1] = UNLIMITED;
  const tok = new Float32Array(K * 25);
  let W0 = 0;
  for (let i = 0; i < K; i++) W0 += means[i] / tB;
  for (let i = 0; i < K; i++) {
    const o = i * 25;
    for (let k = 0; k < 16; k++) tok[o + k] = Math.log1p(qs[i][k]);
    const bu = i === 0 ? UNLIMITED : b[i - 1], bd = b[i];
    tok[o + 16] = means[i] / tB;
    tok[o + 17] = Math.log1p(scvs[i]);
    tok[o + 18] = Math.log1p(Math.max(bu, 0));
    tok[o + 19] = bu < 0 ? 1 : 0;
    tok[o + 20] = Math.log1p(Math.max(bd, 0));
    tok[o + 21] = bd < 0 ? 1 : 0;
    tok[o + 22] = i / (K - 1);
    tok[o + 23] = i === 0 ? 1 : 0;
    tok[o + 24] = i === K - 1 ? 1 : 0;
  }
  const conw = W > 0;
  const logW = conw ? Math.log(Math.max(W, 1)) : 0;
  let anyFinite = false;
  for (let i = 0; i < K - 1; i++) if (b[i] >= 0) anyFinite = true;
  const g = Float32Array.from([logW, W / K, W / W0, conw ? 1 : 0, Math.log(K), W0 / K, anyFinite ? 1 : 0, bbs ? 1 : 0]);
  return { tok, g, tB, W0 };
}

export function build(line) {
  const qs = line.stations.map((s, i) => stationQuantiles(s, line.samples[i], i));
  const means = line.stations.map((s) => s.mean), scvs = line.stations.map((s) => s.scv);
  const { tok, g, tB, W0 } = lineTokens(qs, means, scvs, line.buf, line.W, line.mode === "bbs");
  return { tok, g, tB, W0, qs };
}

export function bounds(means, W) {                    // bottleneck (1) and, with CONWIP, min(1, W / W0)
  const mx = Math.max(...means);
  let W0 = 0;
  for (const m of means) W0 += m;
  W0 /= mx;
  return W === 0 ? 1.0 : Math.min(1.0, W / W0);
}

export function band(d) {
  for (const b of DATA.bands.bands) if (b.hi === null || d < b.hi) return b;
  return DATA.bands.bands[DATA.bands.bands.length - 1];
}

// ------------------------------------------------------------------------------------------------ max-plus simulation
// Same recursion as sim/maxplus.run_line (numba), operation by operation, so results agree to the last bit.
export const MIN_PER_H = 60.0;
export const WARM_MIN = 720 * 60.0;
export const WINDOW_MIN = 33336 * 60.0;
export const END_MIN = WARM_MIN + WINDOW_MIN;

// rows: {next(n) -> Float64Array(K) of the times of part n, or null when exhausted}; parts are asked for in order
export function runLine(rows, K, buf, W, warm, end, bbs = false, hook = null) {
  let maxb = 0;
  for (let i = 0; i < K - 1; i++) if (buf[i] > maxb) maxb = buf[i];
  const R = Math.max(W + 1, maxb + 2, 2);
  const ring = new Float64Array(R * K);
  let nOut = 0, ctSum = 0, area = 0, covered = false;
  for (let n = 0; ; n++) {
    const p = rows.next(n);
    if (p === null) break;
    if (hook !== null && (n & 65535) === 0) hook(n);
    const r = (n % R) * K, rp = ((n - 1 + R) % R) * K;
    let rel = -1.0;
    if (W > 0) {
      rel = n >= W ? ring[((n - W) % R) * K + K - 1] : 0.0;
      if (rel >= end) { covered = true; break; }
    }
    let prev = W > 0 ? rel : 0.0, entry = 0.0;
    for (let i = 0; i < K; i++) {
      let s = prev;
      if (n > 0 && ring[rp + i] > s) s = ring[rp + i];
      if (i === 0) entry = W > 0 ? rel : s;
      const bi = buf[i];
      if (bbs && i < K - 1 && bi >= 0) {
        const k = n - bi;
        if (k >= 0 && ring[(k % R) * K + i + 1] > s) s = ring[(k % R) * K + i + 1];
      }
      let d = s + p[i];
      if (!bbs && i < K - 1 && bi >= 0) {
        const k = n - bi - 1;
        if (k >= 0) { const dk = ring[(k % R) * K + i + 1]; if (dk > d) d = dk; }
      }
      ring[r + i] = d;
      prev = d;
    }
    if (W === 0 && entry >= end) { covered = true; break; }
    const dep = prev;
    if (warm <= dep && dep < end) { nOut += 1; ctSum += dep - entry; }
    const lo = entry > warm ? entry : warm, hi = dep < end ? dep : end;
    if (hi > lo) area += hi - lo;
  }
  const elapsed = end - warm;
  return { th: MIN_PER_H * nOut / elapsed, ct: nOut > 0 ? ctSum / nOut : NaN, wip: area / elapsed, n_out: nOut, covered };
}

// rows from a fixed (N, K) row-major matrix (tests)
export function matrixRows(mat, N, K) {
  return { next(n) { return n < N ? mat.subarray(n * K, n * K + K) : null; } };
}

// rows sampled on the fly, one independent stream per station (as one rng per station in simworker.py); equivalent to
// sampling the (N, K) matrix a priori, without holding it in memory
export function streamRows(samplers, rngs, K, maxParts, block = 4096) {
  const bufs = samplers.map(() => new Float64Array(block));
  const row = new Float64Array(K);
  let pos = block;
  return {
    next(n) {
      if (n >= maxParts) return null;
      if (pos === block) { for (let i = 0; i < K; i++) samplers[i](bufs[i], rngs[i]); pos = 0; }
      for (let i = 0; i < K; i++) row[i] = bufs[i][pos];
      pos++;
      return row;
    },
  };
}

export const SIM_T_B = 10.0;
export const SIM_SEED = 20261121;
export function nPiecesNeeded(tB, W = 0, margin = 1.03, end = END_MIN) { return Math.floor(end / tB * margin) + W + 2000; }

// payload: {stations, samples, buf, W, mode, reps}; as simworker.run (times rescaled to a bottleneck mean of 10 min)
export function simulateLine(req, onProgress = null) {
  const t0 = Date.now();
  const sts0 = req.stations, xs = req.samples;
  const mx = Math.max(...sts0.map((s) => s.mean));
  const scale = SIM_T_B / mx;
  const sts = sts0.map((s) => ({ ...s, mean: s.mean * scale }));
  const K = sts.length;
  const samplers = sts.map((st, i) => {
    const x = xs[i];
    if (x) {                                          // pasted samples: resample them (bootstrap)
      let m = 0;
      for (const v of x) m += v;
      m /= x.length;
      const v = Float64Array.from(x, (y) => y / m * st.mean), k = v.length;
      return (out, rng) => { for (let j = 0; j < out.length; j++) out[j] = v[Math.min(k - 1, Math.floor(rng.random() * k))]; };
    }
    return (out, rng) => sample(st, out.length, rng, out);
  });
  const buf = req.buf, W = req.W | 0, reps = req.reps | 0, bbs = req.mode === "bbs";
  const maxParts = 64 * nPiecesNeeded(SIM_T_B, W);
  const th = [];
  for (let rep = 0; rep < reps; rep++) {
    const rngs = sts.map((_, i) => new Rng(`${SIM_SEED}|${rep}|${i}`));
    const hook = onProgress ? (n) => onProgress(rep, Math.min(1, n / nPiecesNeeded(SIM_T_B, W)), reps) : null;
    const out = runLine(streamRows(samplers, rngs, K, maxParts), K, buf, W, WARM_MIN, END_MIN, bbs, hook);
    if (!out.covered) throw new InputError("sim_failed", { detail: "window not covered" });
    th.push(out.th * SIM_T_B / 60.0);
    if (onProgress) onProgress(rep + 1, 0, reps);
  }
  let m = 0;
  for (const v of th) m += v;
  m /= reps;
  let half = NaN;
  if (reps > 1) {
    let ss = 0;
    for (const v of th) ss += (v - m) * (v - m);
    half = DATA.t975[String(reps - 1)] * Math.sqrt(ss / (reps - 1)) / Math.sqrt(reps);
  }
  return { th_norm: m, ci_half: half, reps: th, n_reps: reps, seconds: (Date.now() - t0) / 1000,
    parts_per_rep: Math.round(m * 33336 * 60 / SIM_T_B) };
}
