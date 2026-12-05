"use strict";
// Pictures of the page "How it works": a small line simulation in the browser, the distance part of attention (ALiBi)
// and the error of the final model by line length. Texts in English and Italian; redrawn when the language changes.
(function () {
  const el = Charts.el;
  const L = {
    en: {
      play: "▶ Play", pause: "❚❚ Pause",
      stats: "Simulated time {t} h · parts out {n} · throughput {th} parts/h (bottleneck alone: 6)",
      work: "works {p}%",
      aria_line: "four-station line with buffers: state of each station",
      st: "Stn {i}",
      h1: "Head 1 (penalty 1/2 per station): looks at the neighbours",
      h4: "Head 4 (penalty 1/16): looks halfway down the line",
      h8: "Head 8 (penalty 1/256): hears almost the whole line",
      aria_att: "distance weight of attention for the selected station, three heads",
      tap: "station {i}: tap to select", wt: "station {i}: weight {w}",
      aria_err: "error of the model and noise floor by number of stations",
      beyond: "{v}% · beyond training", part: "{v}% · partly beyond",
    },
    it: {
      play: "▶ Avvia", pause: "❚❚ Pausa",
      stats: "Tempo simulato {t} h · pezzi usciti {n} · throughput {th} pezzi/h (collo di bottiglia da solo: 6)",
      work: "lavora {p}%",
      aria_line: "linea di quattro stazioni con buffer: stato di ogni stazione",
      st: "Staz. {i}",
      h1: "Testa 1 (penalità 1/2 a stazione): guarda i vicini",
      h4: "Testa 4 (penalità 1/16): guarda fino a metà linea",
      h8: "Testa 8 (penalità 1/256): sente quasi tutta la linea",
      aria_att: "peso della distanza nell'attenzione per la stazione scelta, tre teste",
      tap: "stazione {i}: tocca per sceglierla", wt: "stazione {i}: peso {w}",
      aria_err: "errore del modello e pavimento del rumore per numero di stazioni",
      beyond: "{v}% · oltre l'addestramento", part: "{v}% · in parte oltre",
    },
  };
  const tr = (k, p) => {
    let s = (L[I18N.lang] || L.en)[k];
    if (s === undefined) s = L.en[k];
    return p ? s.replace(/\{(\w+)\}/g, (_, x) => (p[x] === undefined ? "" : p[x])) : s;
  };

  // ------------------------------------------------------------------ 1. line simulation (BAS, Erlang-2 times)
  // Real discrete-time simulation with steps of 0.05 min: first station never starved, last never blocked,
  // blocking after service, b waiting places between stations (0 = direct hand-over).
  const MEANS = [8, 9, 10, 8.5], K = MEANS.length, PHASES = 2;
  const LS = { cap: 1, speed: 1, running: false, visible: true, ref: null, last: 0, lastStats: 0 };
  const sample = (m) => { let s = 0; for (let j = 0; j < PHASES; j++) s -= Math.log(1 - Math.random()); return s * m / PHASES; };

  function lsReset() {
    LS.t = 0; LS.out = 0;
    LS.buf = Array(K - 1).fill(0);
    LS.st = MEANS.map(() => ({ state: "idle", rem: 0, tw: 0, ti: 0, tb: 0 }));
  }
  function start(i) { const s = LS.st[i]; s.state = "work"; s.rem = sample(MEANS[i]); }
  function step(h) {
    for (const s of LS.st) { if (s.state === "work") s.tw += h; else if (s.state === "block") s.tb += h; else s.ti += h; }
    LS.t += h;
    for (let i = K - 1; i >= 0; i--) {
      const s = LS.st[i];
      if (s.state === "work") { s.rem -= h; if (s.rem <= 0) s.state = "block"; }
      if (s.state === "block") {                        // finished: try to hand the part over
        if (i === K - 1) { LS.out++; s.state = "idle"; }
        else if (LS.st[i + 1].state === "idle" && LS.buf[i] === 0) { s.state = "idle"; start(i + 1); }
        else if (LS.buf[i] < LS.cap) { LS.buf[i]++; s.state = "idle"; }
      }
      if (s.state === "idle") {
        if (i === 0) start(0);
        else if (LS.buf[i - 1] > 0) { LS.buf[i - 1]--; start(i); }
      }
    }
  }

  const SX = (i) => 8 + i * 98, SW = 64, SY = 34, SH = 48;
  function lsBuild() {
    const svg = el("svg", { viewBox: "0 0 400 140", role: "img", "aria-label": tr("aria_line") });
    const defs = el("defs");
    const m = el("marker", { id: "lsah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" });
    m.append(el("path", { class: "sv-arrowhead", d: "M0,0 L10,5 L0,10 z" }));
    defs.append(m); svg.append(defs);
    LS.ref = { box: [], part: [], slots: [], bars: [], lab: [] };
    for (let i = 0; i < K; i++) {
      const x = SX(i);
      svg.append(el("text", { class: "sv-bold", x: x + SW / 2, y: SY - 8, "text-anchor": "middle" }, tr("st", { i: i + 1 })));
      const box = el("rect", { x, y: SY, width: SW, height: SH, rx: 5, class: "sv-starve" });
      svg.append(box);
      const part = el("circle", { cx: x + SW / 2, cy: SY + SH / 2, r: 8, fill: "var(--surface)", stroke: "var(--ink)", "stroke-width": 1.5 });
      svg.append(part);
      svg.append(el("text", { class: "sv-small", x: x + SW / 2, y: SY + SH + 14, "text-anchor": "middle" }, `${I18N.num(MEANS[i])} min`));
      const bars = ["sv-work", "sv-starve", "sv-block"].map((c) => el("rect", { class: c, x, y: SY + SH + 22, width: 0, height: 9 }));
      bars.forEach((b) => svg.append(b));
      const lab = el("text", { class: "sv-small", x: x + SW / 2, y: SY + SH + 45, "text-anchor": "middle" }, "");
      svg.append(lab);
      LS.ref.box.push(box); LS.ref.part.push(part); LS.ref.bars.push(bars); LS.ref.lab.push(lab);
      if (i < K - 1) {
        const cx = x + SW + 17, slots = [];
        if (LS.cap === 0) {
          svg.append(el("line", { class: "sv-line", x1: x + SW + 3, y1: SY + SH / 2, x2: SX(i + 1) - 3, y2: SY + SH / 2, "marker-end": "url(#lsah)" }));
        } else {
          const cols = LS.cap > 5 ? 2 : 1, per = Math.ceil(LS.cap / cols);
          for (let k = 0; k < LS.cap; k++) {
            const c = Math.floor(k / per), r = k % per;
            const sx = cols === 1 ? cx - 4.5 : cx - 10 + c * 11;
            const sl = el("rect", { x: sx, y: SY + SH - 9 - r * 10, width: 9, height: 9, rx: 1.5, class: "sv-slot" });
            svg.append(sl); slots.push(sl);
          }
        }
        LS.ref.slots.push(slots);
      }
    }
    svg.append(el("line", { class: "sv-line", x1: SX(K - 1) + SW + 3, y1: SY + SH / 2, x2: 396, y2: SY + SH / 2, "marker-end": "url(#lsah)" }));
    document.getElementById("linesim-svg").replaceChildren(svg);
    lsDraw(true);
  }
  function lsDraw(force) {
    const R = LS.ref;
    if (!R) return;
    LS.st.forEach((s, i) => {
      R.box[i].setAttribute("class", s.state === "work" ? "sv-work" : s.state === "block" ? "sv-block" : "sv-starve");
      R.part[i].style.display = s.state === "idle" ? "none" : "";
    });
    R.slots.forEach((slots, i) => slots.forEach((sl, k) => sl.setAttribute("class", k < LS.buf[i] ? "sv-part" : "sv-slot")));
    const now = performance.now();
    if (force || now - LS.lastStats > 250) {
      LS.lastStats = now;
      LS.st.forEach((s, i) => {
        const tot = s.tw + s.ti + s.tb || 1;
        let x = SX(i);
        [s.tw, s.ti, s.tb].forEach((v, j) => {
          const w = SW * v / tot;
          R.bars[i][j].setAttribute("x", x.toFixed(2)); R.bars[i][j].setAttribute("width", w.toFixed(2)); x += w;
        });
        R.lab[i].textContent = tr("work", { p: Math.round(100 * s.tw / tot) });
      });
      const h = LS.t / 60;
      document.getElementById("ls-stats").textContent = tr("stats", {
        t: I18N.num(h, 1), n: LS.out, th: h > 0.5 ? I18N.num(LS.out / h, 2) : "–" });
    }
  }
  function frame(ts) {
    if (!LS.running) return;
    const dt = Math.min(ts - (LS.last || ts), 100) / 1000;
    LS.last = ts;
    if (LS.visible) {
      let sim = dt * 16 * LS.speed;                    // 1 s on screen = 16 simulated minutes (×25 when fast)
      const h = 0.05;
      while (sim > 0) { step(Math.min(h, sim)); sim -= h; }
      lsDraw(false);
    }
    requestAnimationFrame(frame);
  }
  function setRunning(on) {
    LS.running = on;
    document.getElementById("ls-play").textContent = on ? tr("pause") : tr("play");
    if (on) { LS.last = 0; requestAnimationFrame(frame); }
  }
  function lsInit() {
    lsReset(); lsBuild();
    const play = document.getElementById("ls-play");
    play.addEventListener("click", () => setRunning(!LS.running));
    document.getElementById("ls-buf").addEventListener("change", (e) => { LS.cap = +e.target.value; lsReset(); lsBuild(); });
    document.getElementById("ls-speed").addEventListener("change", (e) => { LS.speed = +e.target.value; });
    let reduce = false;
    try { reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches; } catch (e) { reduce = false; }
    if ("IntersectionObserver" in window) {
      new IntersectionObserver((en) => { LS.visible = en.some((x) => x.isIntersecting); }).observe(document.getElementById("linesim"));
    }
    setRunning(!reduce);
  }

  // ------------------------------------------------------------------ 4. distance part of attention (ALiBi)
  // Head h adds -2^(-h)·|i-j| to the attention score between stations i and j (train_v3.LineTransformer): after the
  // softmax this multiplies the weight by exp(-|i-j| / 2^h). Shown for heads 1, 4 and 8, relative to the station itself.
  const AT = { n: 12, sel: 4, heads: [[1, "h1"], [4, "h4"], [8, "h8"]] };
  function attDraw() {
    const svg = el("svg", { viewBox: "0 0 400 312", role: "img", "aria-label": tr("aria_att") });
    const X = (j) => 14 + j * 31.5, BW = 27;
    for (let j = 0; j < AT.n; j++) {
      const g = el("g", { class: "sv-hit" + (j === AT.sel ? " sv-sel" : ""), tabindex: 0, role: "button",
        "aria-pressed": j === AT.sel ? "true" : "false", "aria-label": tr("tap", { i: j + 1 }) });
      g.append(el("rect", { class: "sv-st", x: X(j), y: 14, width: BW, height: 28, rx: 4 }));
      g.append(el("text", { class: "sv-bold", x: X(j) + BW / 2, y: 33, "text-anchor": "middle" }, String(j + 1)));
      const pick = () => { AT.sel = j; attDraw(); const f = document.querySelectorAll("#att-svg .sv-hit")[j]; if (f) f.focus(); };
      g.addEventListener("click", pick);
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); }
        if (e.key === "ArrowRight" && j < AT.n - 1) { e.preventDefault(); AT.sel = j + 1; attDraw(); document.querySelectorAll("#att-svg .sv-hit")[j + 1].focus(); }
        if (e.key === "ArrowLeft" && j > 0) { e.preventDefault(); AT.sel = j - 1; attDraw(); document.querySelectorAll("#att-svg .sv-hit")[j - 1].focus(); }
      });
      svg.append(g);
    }
    AT.heads.forEach(([hd, key], r) => {
      const ly = 66 + r * 88, base = ly + 62, m = 2 ** -hd;
      svg.append(el("text", { class: "sv-text", x: 14, y: ly }, tr(key)));
      svg.append(el("line", { class: "sv-guide", x1: 12, x2: 392, y1: base, y2: base }));
      for (let j = 0; j < AT.n; j++) {
        const w = Math.exp(-m * Math.abs(j - AT.sel)), hh = 50 * w;
        const b = el("rect", { class: j === AT.sel ? "sv-acc2" : "sv-acc", x: X(j), y: base - hh, width: BW, height: Math.max(hh, 0.8), rx: 2 });
        b.append(el("title", {}, tr("wt", { i: j + 1, w: I18N.num(w, 2) })));
        svg.append(b);
      }
    });
    document.getElementById("att-svg").replaceChildren(svg);
  }

  // ------------------------------------------------------------------ 6. error by line length (paper, Table 1, model M)
  const ERR = [["2–4", 0.061, 0.035], ["5–20", 0.056, 0.033], ["21–40", 0.054, 0.031], ["41–80", 0.077, 0.029, "part"], ["81–100", 0.137, 0.028, "beyond"]];
  function errDraw() {
    Charts.hbar(document.getElementById("err-svg"), {
      aria: tr("aria_err"), max: 0.25, labelWidth: 54, valueRoom: 200,
      series: [{ cls: "sv-acc" }, { cls: "sv-mut" }],
      rows: ERR.map(([k, e, f, note]) => ({ label: `K ${k}`, values: [e, f], note })),
      fmt: (v, j, r) => (j === 0 && r.note) ? tr(r.note, { v: I18N.num(v, 3) }) : `${I18N.num(v, 3)}%`,
    });
  }

  function drawAll() {
    lsBuild();
    const play = document.getElementById("ls-play");
    play.textContent = LS.running ? tr("pause") : tr("play");
    attDraw();
    errDraw();
  }
  document.addEventListener("DOMContentLoaded", () => {
    lsInit();
    attDraw();
    errDraw();
    I18N.onchange(drawAll);
  });
})();
