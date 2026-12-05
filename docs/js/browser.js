// Browser side of the backend: the network with ONNX Runtime Web (global `ort` from ort.min.js, wasm, one thread:
// GitHub Pages cannot send the headers that multithreaded WebAssembly needs) and the verification simulation in a
// Web Worker, so that the page stays responsive and the simulation can be stopped.
import { createBackend, SIM_TIMEOUT } from "./backend.js";
import { msg, msgText } from "./core.js";

export const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const MODEL_URL = new URL("../model/transformer.onnx", import.meta.url).href;

// ------------------------------------------------------------------ model download and session
const listeners = new Set();
export const model = { state: "idle", loaded: 0, total: 0, error: null };
function emit() { for (const fn of listeners) { try { fn(model); } catch (e) { console.error(e); } } }
export function onModel(fn) { listeners.add(fn); fn(model); }

let sessionPromise = null;
async function download() {
  const r = await fetch(MODEL_URL);
  if (!r.ok) throw new Error(`HTTP ${r.status} for ${MODEL_URL}`);
  const len = +r.headers.get("Content-Length") || 0;
  const enc = r.headers.get("Content-Encoding");
  model.total = enc ? 0 : len;                       // with compression the header is not the size of the data
  if (!r.body || !r.body.getReader) {
    const b = new Uint8Array(await r.arrayBuffer());
    model.loaded = b.length; emit();
    return b;
  }
  const reader = r.body.getReader();
  const parts = [];
  let n = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); n += value.length;
    model.loaded = n;
    const now = Date.now();
    if (now - last > 120) { last = now; emit(); }
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
export function ensureModel() {
  if (sessionPromise) return sessionPromise;
  sessionPromise = (async () => {
    if (typeof ort === "undefined") throw new Error("ONNX Runtime Web did not load (blocked network or CDN?)");
    ort.env.wasm.wasmPaths = ORT_DIST;
    ort.env.wasm.numThreads = 1;
    model.state = "loading"; emit();
    const bytes = await download();
    model.state = "starting"; emit();
    const s = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    model.state = "ready"; model.loaded = bytes.length; emit();
    return s;
  })();
  sessionPromise.catch((e) => { model.state = "error"; model.error = e; emit(); sessionPromise = null; });
  return sessionPromise;
}

async function runModel(tok, mask, g, B, L) {
  const session = await ensureModel();
  const out = await session.run({
    tokens: new ort.Tensor("float32", tok, [B, L, 25]),
    mask: new ort.Tensor("bool", mask, [B, L]),
    glob: new ort.Tensor("float32", g, [B, 8]),
  });
  return out.pred.data;
}

// ------------------------------------------------------------------ simulation in a worker
function runSim(payload, hooks = {}) {
  return new Promise((resolve, reject) => {
    let worker;
    try {
      worker = new Worker(new URL("./simworker.js", import.meta.url), { type: "module" });
    } catch (e) {
      reject(e);
      return;
    }
    const fail = (m) => { worker.terminate(); clearTimeout(timer); reject({ error: msgText(m), msg: m }); };
    const timer = setTimeout(() => fail(msg("sim_timeout", { s: SIM_TIMEOUT })), SIM_TIMEOUT * 1000);
    if (hooks.signal) {
      if (hooks.signal.aborted) { fail(msg("sim_cancelled")); return; }
      hooks.signal.addEventListener("abort", () => fail(msg("sim_cancelled")), { once: true });
    }
    worker.onmessage = (ev) => {
      const d = ev.data;
      if (d.type === "progress") { if (hooks.onProgress) hooks.onProgress(d.done, d.frac, d.reps); return; }
      worker.terminate(); clearTimeout(timer);
      if (d.type === "result") resolve(d.result);
      else reject(d.error && d.error.msg ? d.error : { error: String(d.error), msg: msg("sim_failed", { detail: String(d.error).slice(0, 200) }) });
    };
    worker.onerror = (ev) => {
      ev.preventDefault();
      fail(msg("sim_failed", { detail: String(ev.message || "worker error").slice(0, 200) }));
    };
    worker.postMessage(payload);
  });
}

export const backend = createBackend({ runModel, runSim });
