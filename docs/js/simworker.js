// Web Worker of the verification simulation: receives the payload of backend.simulate, runs core.simulateLine and
// sends back progress messages and the result. The page stops it with terminate() (Stop button or time limit).
import { simulateLine, msgText } from "./core.js";

self.onmessage = (ev) => {
  try {
    let last = 0;
    const result = simulateLine(ev.data, (done, frac, reps) => {
      const now = Date.now();
      if (frac === 0 || now - last > 200) { last = now; self.postMessage({ type: "progress", done, frac, reps }); }
    });
    self.postMessage({ type: "result", result });
  } catch (e) {
    self.postMessage({ type: "error", error: e && e.msg ? { error: msgText(e.msg), msg: e.msg } : String((e && e.message) || e) });
  }
};
