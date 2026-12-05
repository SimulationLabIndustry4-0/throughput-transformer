"use strict";
// Charts of the page "Why it works". Every number is copied from the paper (Tables 1 and 2).
(function () {
  const L = {
    en: {
      floor: "Noise floor (perfect model)", tr: "Transformer", lstm: "BiLSTM (recurrent network)",
      noatt: "No attention (Deep Sets)", nopos: "No position", mlp: "MLP on 16 line summaries",
      allrow: "all",
      a_all: "error of the variants on all lines", a_lstm: "Transformer, BiLSTM and the two graph networks by number of stations",
      a_ddx: "DDX, MFM and Transformer by number of machines",
    },
    it: {
      floor: "Pavimento del rumore (modello perfetto)", tr: "Transformer", lstm: "BiLSTM (rete ricorrente)",
      noatt: "Senza attenzione (Deep Sets)", nopos: "Senza posizione", mlp: "MLP su 16 statistiche della linea",
      allrow: "tutte",
      a_all: "errore delle varianti su tutte le linee", a_lstm: "Transformer, BiLSTM e le due reti a grafo per numero di stazioni",
      a_ddx: "DDX, MFM e Transformer per numero di macchine",
    },
  };
  const tr = (k, p) => {
    let s = (L[I18N.lang] || L.en)[k];
    if (s === undefined) s = L.en[k];
    return p ? s.replace(/\{(\w+)\}/g, (_, x) => (p[x] === undefined ? "" : p[x])) : s;
  };

  // General test lines of 5-20 stations, all regimes: noise floor and MAPE % of M_gen and of the ablations (paper, Table 1)
  const ABL = [["floor", 0.033], ["tr", 0.057], ["lstm", 0.057], ["noatt", 0.289], ["nopos", 0.362], ["mlp", 0.917]];
  // M_gen, BiLSTM, GNN and GNN+m by number of stations, mean of two seeds (paper, Table 1)
  const LSTM = [["2–4", 0.061, 0.066, 0.068, 0.068], ["5–20", 0.057, 0.057, 0.066, 0.060], ["21–40", 0.056, 0.054, 0.071, 0.058],
    ["41–80", 0.085, 0.136, 0.260, 0.102], ["81–100", 0.165, 0.371, 1.549, 0.281]];
  // held-out random grid of 500 transfer lines (paper, Table 2): DDX, MFM, Transformer
  const DDX = [["3–5", 0.28, 0.26, 0.122], ["6–10", 0.91, 0.81, 0.123], ["11–20", 2.35, 2.02, 0.137], ["21–40", 4.36, 4.03, 0.138],
    ["41–60", 6.02, 5.24, 0.199], ["61–80", 6.46, 5.51, 0.170], ["all", 4.70, 4.12, 0.161]];

  function draw() {
    const rowsAbl = ABL.map(([k, a]) => ({ label: tr(k), values: [a], strong: k === "tr",
      cls: [k === "floor" ? "sv-mut" : k === "tr" ? "sv-acc2" : "sv-acc"] }));
    Charts.hbar(document.getElementById("abl-all"), { aria: tr("a_all"), labelsAbove: true, max: 1.0, series: [{ cls: "sv-acc" }], rows: rowsAbl, valueRoom: 70 });
    Charts.hbar(document.getElementById("lstm"), {
      aria: tr("a_lstm"), labelWidth: 54, max: 0.4, valueRoom: 70, barH: 10, breakMark: true,
      series: [{ cls: "sv-acc" }, { cls: "sv-block" }, { cls: "sv-starve" }, { cls: "sv-st" }],
      rows: LSTM.map(([k, ...v]) => ({ label: `K ${k}`, values: v })),
    });
    Charts.hbar(document.getElementById("ddx"), {
      aria: tr("a_ddx"), labelWidth: 54, max: 6.6, valueRoom: 52, barH: 10, plainValues: true,
      series: [{ cls: "sv-starve" }, { cls: "sv-block" }, { cls: "sv-acc" }],
      rows: DDX.map(([k, a, b, c]) => ({ label: k === "all" ? tr("allrow") : `K ${k}`, values: [a, b, c], strong: k === "all" })),
      fmt: (v, j) => `${I18N.num(v, j === 2 ? 3 : 2)}%`,
    });
  }
  document.addEventListener("DOMContentLoaded", () => { draw(); I18N.onchange(draw); });
})();
