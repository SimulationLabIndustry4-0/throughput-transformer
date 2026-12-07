"use strict";
// Language of the site (English / Italian). Loaded in <head>, before the body is drawn, so the page appears directly in
// the chosen language. Order: ?lang= in the URL, then the choice saved in this browser, then Italian if the browser's first language is Italian, otherwise English.
// Long texts are written twice in the HTML (lang="en" / lang="it", CSS hides the other); short strings, attributes and
// everything drawn by the scripts come from the dictionary below. Errors and warnings of the estimator arrive as a code
// with parameters (js/core.js, MSG): English text from there, Italian rendered here from IT_MSG.
(function () {
  const KEY = "th-lang";
  const LANGS = ["en", "it"];
  let memory = null;              // fallback when localStorage is blocked (private mode, cookies disabled)
  let stored = true;
  const store = {
    get() { try { return window.localStorage.getItem(KEY) || memory; } catch (e) { stored = false; return memory; } },
    set(v) { memory = v; try { window.localStorage.setItem(KEY, v); } catch (e) { stored = false; } },
  };

  function initial() {
    let q = null;
    try { q = new URLSearchParams(window.location.search).get("lang"); } catch (e) { q = null; }
    if (LANGS.includes(q)) { store.set(q); return q; }
    const s = store.get();
    if (LANGS.includes(s)) return s;
    let first = "";                     // Italian if the browser's first language is Italian, otherwise English
    try { first = String((navigator.languages && navigator.languages[0]) || navigator.language || ""); } catch (e) { first = ""; }
    return first.slice(0, 2).toLowerCase() === "it" ? "it" : "en";
  }

  // ---------------------------------------------------------------- dictionary (short strings)
  const D = {
    en: {
      "title.index": "Line Throughput Transformer",
      "title.how": "How it works · Line Throughput Transformer",
      "title.why": "Why it works · Line Throughput Transformer",
      "lang.label": "Language",
      // families and parameters
      "fam.exponential": "Exponential", "fam.gamma": "Gamma", "fam.erlang": "Erlang", "fam.lognormal": "Lognormal",
      "fam.weibull": "Weibull", "fam.deterministic": "Deterministic", "fam.near_det": "Near-deterministic (gamma)",
      "fam.bimodal": "Bimodal mixture", "fam.uniform": "Uniform (held out)", "fam.failure": "Unreliable machine (c, p, r)",
      "fam.samples": "My samples",
      "par.mean": "mean processing time", "par.scv": "squared coefficient of variation Var/E²",
      "par.k": "number of phases (SCV = 1/k)", "par.w": "probability of the slow mode", "par.ratio": "ratio of the two mode means",
      "par.scv_c": "SCV of each mode (gamma)", "par.c": "base time per operation (1 = one cycle)",
      "par.p": "failure probability per operation", "par.r": "repair probability per cycle",
      "lab.w": "w slow", "lab.ratio": "slow/fast", "lab.scv_c": "SCV mode",
      "ui.distribution": "Distribution", "ui.distfamily": "distribution family",
      "ui.paste": "Paste {lo}–{hi} observed times, separated by spaces, commas or new lines",
      "ui.nsamples": "{n} samples, mean {m}", "ui.nosamples": "no samples yet", "ui.file2mb": "file larger than 2 MB",
      "ui.csv": "or a CSV file (first numeric field of each row) ",
      "ui.note": "Note: ",
      // token explorer
      "tx.histaria": "histogram of T / E[T] with the 16 token quantiles",
      "tx.histx": "X = T / E[T]   (dashed: the 16 token quantiles)", "tx.density": "density",
      "tx.qfaria": "quantile function of X with the 16 token levels",
      "tx.qfx": "level u   (dots: u = 1/32, 3/32, …, 31/32)",
      "tx.tbline": "t_i / t_b: depends on the line",
      "tx.first18": "The first 18 numbers of the token (the network reads these values, standardised):",
      "tx.qlab": "log(1 + quantile), levels 1/32 … 31/32",
      "tx.rest": "Then buffer up, unlimited up, buffer down, unlimited down, relative position, first, last.",
      // sequence diagram
      "seq.aria": "a four-station line as a sequence of five tokens", "seq.flags": "W, K, W₀, flags",
      "seq.station": "station {i}", "seq.token0": "token 0",
      "seq.tokens": "tokens 1 … K in flow order. Buffer bᵢ enters the tokens of stations i and i+1",
      "seq.flow": "6 encoder layers → [global output, mean of station outputs] → MLP → TH / r_b",
      // estimator
      "est.modified": "  (modified)", "est.allN": "Set all capacities N", "est.allb": "Set all buffers b",
      "est.mean": "mean {m} {u}", "est.bottleneck": "bottleneck",
      "est.bufaria": "buffer after station {i}",
      "est.buftitleN": "capacity N of the buffer after this station, counting the part on the next machine",
      "est.buftitleb": "waiting places after this station, the next machine excluded",
      "est.copytitle": "copy this station to every station", "est.copy": "copy to all",
      "unit.min": "minutes", "unit.s": "seconds", "unit.h": "hours", "unit.cycle": "cycles", "unit.other": "other",
      "u.min": "min", "u.s": "s", "u.h": "h", "u.cycle": "cycle", "u.time unit": "time unit",
      "upl.min": "min", "upl.s": "s", "upl.h": "h", "upl.cycle": "cycles", "upl.time unit": "time units",
      "res.perunit": "{x} parts per {u}", "res.perhour": "{x} parts per hour",
      "res.allin": "All inputs are within the training range of the model.",
      "res.outside": "Outside or at the edge of the training range:",
      "band.low": "low", "band.elevated": "elevated", "band.high": "high",
      "res.nst": "{n} stations", "res.st1": "station {s}", "res.stn": "stations {s}",
      "res.cwbound": "CONWIP best case min(1, W/W₀) = {b} (W₀ = {w0})", "res.bnbound": "bottleneck bound TH/r_b ≤ 1",
      "res.th_norm": "Throughput TH / r_b", "res.meanseeds": "mean of the two seeds", "res.th": "Throughput",
      "res.bound": "Bottleneck bound", "res.rb": "r_b = 1 / {tb} = {rb} parts per {u}", "res.boundsub": "{bt} · bottleneck: {bn}",
      "res.dis": "Seed disagreement", "res.level": "level ", "res.seeds": " · seeds {a} / {b}",
      "res.bandtxt": "On the test sets of the final model, lines in this band had a mean error of {m}% (95th percentile {p}%). These two figures were computed for this site from the test predictions and are not in the paper. The disagreement is a weak signal, not a confidence interval.",
      "res.ref": "Exact throughput of this line, from its Markov chain: {ref} parts per {u}. Estimate {est}, difference {d}%.",
      "res.verify": "The two networks disagree more than on 90% of the test lines: consider verifying by simulation.",
      "sim.thunit": "TH (parts per {u})", "sim.tr": "Transformer (2 seeds)", "sim.sim": "Simulation ({n} replications, 95% CI)",
      "sim.diff": "Difference", "sim.half": "CI half-width {h}%", "sim.title": "Estimate and simulation",
      "sim.note": "Max-plus simulation of the same line, times rescaled to a bottleneck mean of 10 min, warm-up 720 h and window 33,336 h per replication (about {parts} parts), {sec} s. When the difference is within the confidence interval the simulation cannot tell the estimate from the true value. The training labels used 5 such replications, the test labels 20.",
      "heat.aria": "standardised tokens of the line", "heat.q": "16 quantiles", "heat.buf": "buffers", "heat.pos": "position",
      "heat.global": "global", "heat.cell": "station {i}, {f} = {v}",
      "heat.summary": "The line as the network sees it (tokens)",
      "heat.note": "Rows: the global token, then stations 1…K. Colour: the standardised value that enters the network (teal above the training mean, orange below). Hover a cell for its raw value.",
      "run.sim": "Simulating…", "run.est": "Estimating…",
      "acc.set": "Test set", "acc.floor": "Floor", "acc.lines": "Lines", "acc.method": "Method",
      "acc.mmape": "Method MAPE %", "acc.tmape": "Transformer MAPE %",
      "err.nostart": "The estimator cannot start in this browser: {m}",
      "run.model": "Waiting for the network to download…", "run.cancel": "Stop",
      "run.simprog": "Simulating: replication {i} of {n} ({p}%)…",
      "model.loading": "Downloading the network: {a} of {b} MB…", "model.loadingn": "Downloading the network: {a} MB…",
      "model.starting": "Starting the network…", "model.ready": "Network ready ({mb} MB): it runs in this browser, nothing is sent anywhere.",
      "model.failed": "Cannot load the network: {m}", "model.retry": "Try again",
      "err.nostations": "no stations in the file", "err.load": "Cannot load the file: {m}",
      "load.name": "loaded", "load.note": "Line loaded from file.",
      "mode.bas": "BAS: finite buffers", "mode.bbs": "BBS / transfer line", "mode.conwip": "CONWIP",
      "mode.conwip_bas": "CONWIP + finite buffers",
      "how.speed1": "normal", "how.speed25": "fast (×25)",
      "svg.fig2": "Training loop", "svg.fig3": "16 quantiles of three stations", "svg.fig5": "From the station cards to the throughput",
      "nav.pages": "pages",
      "fig.alt": "Encoder layer, ALiBi attention bias between stations, regression head and the decay of the eight heads with distance",
    },
    it: {
      "title.index": "Transformer per il throughput delle linee",
      "title.how": "Come funziona · Transformer per il throughput delle linee",
      "title.why": "Perché funziona · Transformer per il throughput delle linee",
      "lang.label": "Lingua",
      "fam.exponential": "Esponenziale", "fam.gamma": "Gamma", "fam.erlang": "Erlang", "fam.lognormal": "Lognormale",
      "fam.weibull": "Weibull", "fam.deterministic": "Deterministica", "fam.near_det": "Quasi deterministica (gamma)",
      "fam.bimodal": "Miscela bimodale", "fam.uniform": "Uniforme (esclusa)", "fam.failure": "Macchina inaffidabile (c, p, r)",
      "fam.samples": "I miei campioni",
      "par.mean": "tempo medio di lavorazione", "par.scv": "quadrato del coefficiente di variazione Var/E²",
      "par.k": "numero di fasi (SCV = 1/k)", "par.w": "probabilità del modo lento", "par.ratio": "rapporto fra le medie dei due modi",
      "par.scv_c": "SCV di ciascun modo (gamma)", "par.c": "tempo base per operazione (1 = un ciclo)",
      "par.p": "probabilità di guasto per operazione", "par.r": "probabilità di riparazione per ciclo",
      "lab.w": "w lento", "lab.ratio": "lento/veloce", "lab.scv_c": "SCV modo",
      "ui.distribution": "Distribuzione", "ui.distfamily": "famiglia della distribuzione",
      "ui.paste": "Incolla da {lo} a {hi} tempi osservati, separati da spazi, virgole o a capo",
      "ui.nsamples": "{n} campioni, media {m}", "ui.nosamples": "nessun campione", "ui.file2mb": "file più grande di 2 MB",
      "ui.csv": "oppure un file CSV (il primo campo numerico di ogni riga) ",
      "ui.note": "Nota: ",
      "tx.histaria": "istogramma di T / E[T] con i 16 quantili del token",
      "tx.histx": "X = T / E[T]   (tratteggio: i 16 quantili del token)", "tx.density": "densità",
      "tx.qfaria": "funzione quantile di X con i 16 livelli del token",
      "tx.qfx": "livello u   (punti: u = 1/32, 3/32, …, 31/32)",
      "tx.tbline": "t_i / t_b: dipende dalla linea",
      "tx.first18": "I primi 18 numeri del token (la rete li legge standardizzati):",
      "tx.qlab": "log(1 + quantile), livelli da 1/32 a 31/32",
      "tx.rest": "Poi buffer a monte, illimitato a monte, buffer a valle, illimitato a valle, posizione relativa, prima, ultima.",
      "seq.aria": "una linea di quattro stazioni come sequenza di cinque token", "seq.flags": "W, K, W₀, indicatori",
      "seq.station": "stazione {i}", "seq.token0": "token 0",
      "seq.tokens": "token da 1 a K nell'ordine del flusso. Il buffer bᵢ entra nei token delle stazioni i e i+1",
      "seq.flow": "6 strati encoder → [uscita globale, media delle uscite delle stazioni] → MLP → TH / r_b",
      "est.modified": "  (modificata)", "est.allN": "Tutte le capacità N", "est.allb": "Tutti i buffer b",
      "est.mean": "media {m} {u}", "est.bottleneck": "collo di bottiglia",
      "est.bufaria": "buffer dopo la stazione {i}",
      "est.buftitleN": "capacità N del buffer dopo questa stazione, contando il pezzo sulla macchina successiva",
      "est.buftitleb": "posti di attesa dopo questa stazione, esclusa la macchina successiva",
      "est.copytitle": "copia questa stazione su tutte le stazioni", "est.copy": "copia su tutte",
      "unit.min": "minuti", "unit.s": "secondi", "unit.h": "ore", "unit.cycle": "cicli", "unit.other": "altra",
      "u.min": "min", "u.s": "s", "u.h": "h", "u.cycle": "ciclo", "u.time unit": "unità di tempo",
      "upl.min": "min", "upl.s": "s", "upl.h": "h", "upl.cycle": "cicli", "upl.time unit": "unità di tempo",
      "res.perunit": "{x} pezzi per {u}", "res.perhour": "{x} pezzi all'ora",
      "res.allin": "Tutti i dati sono dentro il campo di addestramento del modello.",
      "res.outside": "Fuori dal campo di addestramento, o al suo bordo:",
      "band.low": "basso", "band.elevated": "elevato", "band.high": "alto",
      "res.nst": "{n} stazioni", "res.st1": "stazione {s}", "res.stn": "stazioni {s}",
      "res.cwbound": "caso migliore CONWIP min(1, W/W₀) = {b} (W₀ = {w0})", "res.bnbound": "limite del collo di bottiglia TH/r_b ≤ 1",
      "res.th_norm": "Throughput TH / r_b", "res.meanseeds": "media dei due semi", "res.th": "Throughput",
      "res.bound": "Limite del collo di bottiglia", "res.rb": "r_b = 1 / {tb} = {rb} pezzi per {u}", "res.boundsub": "{bt} · collo di bottiglia: {bn}",
      "res.dis": "Disaccordo fra i semi", "res.level": "livello ", "res.seeds": " · semi {a} / {b}",
      "res.bandtxt": "Sugli insiemi di test del modello finale, le linee in questa fascia avevano in media un errore dello {m}% (95° percentile {p}%). Questi due valori sono stati calcolati per questo sito dalle predizioni di test e non sono nell'articolo. Il disaccordo è un segnale debole, non un intervallo di confidenza.",
      "res.ref": "Throughput esatto di questa linea, dalla sua catena di Markov: {ref} pezzi per {u}. Stima {est}, differenza {d}%.",
      "res.verify": "Le due reti sono in disaccordo più che sul 90% delle linee di test: conviene verificare con la simulazione.",
      "sim.thunit": "TH (pezzi per {u})", "sim.tr": "Transformer (2 semi)", "sim.sim": "Simulazione ({n} repliche, IC 95%)",
      "sim.diff": "Differenza", "sim.half": "semiampiezza IC {h}%", "sim.title": "Stima e simulazione",
      "sim.note": "Simulazione max-plus della stessa linea, con i tempi riscalati a una media di 10 min per il collo di bottiglia, warm-up di 720 h e finestra di 33.336 h per replica (circa {parts} pezzi), {sec} s. Se la differenza sta dentro l'intervallo di confidenza, la simulazione non distingue la stima dal valore vero. Le etichette di addestramento usavano 5 repliche come queste, quelle di prova 20.",
      "heat.aria": "token standardizzati della linea", "heat.q": "16 quantili", "heat.buf": "buffer", "heat.pos": "posizione",
      "heat.global": "globale", "heat.cell": "stazione {i}, {f} = {v}",
      "heat.summary": "La linea come la vede la rete (token)",
      "heat.note": "Righe: il token globale, poi le stazioni da 1 a K. Colore: il valore standardizzato che entra nella rete (verde acqua sopra la media di addestramento, arancio sotto). Passa sopra una cella per vederne il valore grezzo.",
      "run.sim": "Simulazione in corso…", "run.est": "Stima in corso…",
      "acc.set": "Insieme di test", "acc.floor": "Pavimento", "acc.lines": "Linee", "acc.method": "Metodo",
      "acc.mmape": "MAPE metodo %", "acc.tmape": "MAPE Transformer %",
      "err.nostart": "Lo stimatore non riesce a partire in questo browser: {m}",
      "run.model": "Attendo che la rete finisca di scaricarsi…", "run.cancel": "Ferma",
      "run.simprog": "Simulazione: replica {i} di {n} ({p}%)…",
      "model.loading": "Scaricamento della rete: {a} di {b} MB…", "model.loadingn": "Scaricamento della rete: {a} MB…",
      "model.starting": "Avvio della rete…", "model.ready": "Rete pronta ({mb} MB): gira in questo browser, non viene inviato nulla.",
      "model.failed": "Impossibile caricare la rete: {m}", "model.retry": "Riprova",
      "err.nostations": "nel file non ci sono stazioni", "err.load": "Impossibile caricare il file: {m}",
      "load.name": "caricata", "load.note": "Linea caricata da file.",
      "mode.bas": "BAS: buffer finiti", "mode.bbs": "BBS / transfer line", "mode.conwip": "CONWIP",
      "mode.conwip_bas": "CONWIP + buffer finiti",
      "how.speed1": "normale", "how.speed25": "veloce (×25)",
      "svg.fig2": "Ciclo di addestramento", "svg.fig3": "16 quantili di tre stazioni", "svg.fig5": "Dalle schede delle stazioni al throughput",
      "nav.pages": "pagine",
      "fig.alt": "Strato encoder, bias di attenzione ALiBi fra le stazioni, testa di regressione e decadimento delle otto teste con la distanza",
    },
  };

  // Italian text of the estimator messages (English comes from js/core.js). Same keys and placeholders as MSG there.
  const IT_MSG = {
    missing_param: "manca il parametro '{key}'",
    not_number: "il parametro '{key}' non è un numero",
    not_finite: "il parametro '{key}' non è finito",
    not_integer: "il parametro '{key}' deve essere un intero",
    below: "il parametro '{key}' = {v:g} è sotto {lo:g}",
    above: "il parametro '{key}' = {v:g} è sopra {hi:g}",
    station_object: "la stazione deve essere un oggetto",
    unknown_family: "famiglia sconosciuta '{fam}'",
    samples_list: "i campioni devono essere una lista di numeri",
    samples_count: "una stazione richiede da {lo} a {hi} campioni (ne sono arrivati {n})",
    samples_numbers: "i campioni devono essere numeri",
    samples_finite: "i campioni devono essere finiti e non negativi",
    samples_zero: "i campioni hanno media zero",
    weibull_scv: "lo SCV della Weibull deve stare fra 0,005 e 20",
    request_object: "la richiesta deve essere un oggetto",
    mode_invalid: "il tipo di linea deve essere uno fra {modes}",
    stations_count: "una linea richiede da 2 a {kmax} stazioni",
    station_error: "stazione {station}: {detail}",
    samples_total: "più di {max} campioni in tutto",
    buffers_count: "servono {n} buffer (uno fra ogni coppia di stazioni)",
    buffers_error: "buffer: {detail} (capacità BBS N ≥ 1, posti di attesa BAS b ≥ 0)",
    w_few_samples: "solo {n} campioni: i 16 quantili del token sono approssimativi",
    w_samples_scv: "SCV {scv:.2f} sopra 2,5, lo SCV più alto delle famiglie generali in addestramento",
    w_fail_r: "probabilità di riparazione r = {r:g} fuori dal campo di addestramento {lo:g}–{hi:g}",
    w_fail_e_low: "efficienza isolata r/(r+p) = {e:.3f} sotto {lo:g}, la più bassa in addestramento",
    w_fail_e_high: "efficienza isolata {e:.4f} superiore all’intervallo delle linee transfer con tempo base comune usate per l’addestramento (massimo {hi:g})",
    w_scv: "SCV della {fam} {scv:g} fuori dal campo di addestramento {lo:g}–{hi:g}",
    w_erlang: "Erlang k = {k} fuori dal campo di addestramento {lo}–{hi}",
    w_bimodal: "bimodale: {key} = {v:g} fuori dal campo di addestramento {lo:g}–{hi:g}",
    w_uniform: "famiglia uniforme: esclusa dall'addestramento (provata come famiglia mai vista)",
    w_uniform_scv: "SCV dell'uniforme {scv:g} fuori dal campo provato {lo:.4f}–{hi:.4f}",
    at_station: "stazione {station}: {detail}",
    at_stations: "stazioni {stations} ({n}): {detail}",
    w_buffer_one: "buffer dopo la stazione {stations} fuori dal campo di addestramento {lo}–{hi}",
    w_buffer_many: "buffer dopo le stazioni {stations} fuori dal campo di addestramento {lo}–{hi}",
    w_K: "K = {K} stazioni: oltre il campo di addestramento per questo tipo di linea (K ≤ {kmax}). Per le linee generali con macchine affidabili, la Tabella 1 riporta una MAPE di circa 0,06% con K ≤ 40, 0,08% con 41–80 e 0,14% con 81–100",
    w_lowmean_one: "stazione {stations}: tempo medio sotto il 40% di quello del collo di bottiglia (in addestramento ≥ 40%)",
    w_lowmean_many: "stazioni {stations}: tempo medio sotto il 40% di quello del collo di bottiglia (in addestramento ≥ 40%)",
    w_W: "W / W0 = {r:.2f} fuori dal campo di addestramento {lo:g}–{hi:g} (W0 = Σ E[T_i] / max E[T_i] = {W0:.2f})",
    sim_k: "la simulazione è limitata a {kmax} stazioni",
    sim_cancelled: "simulazione fermata",
    sim_timeout: "simulazione interrotta dopo {s} s",
    sim_failed: "simulazione non riuscita: {detail}",
  };
  const IT_FAM = { gamma: "gamma", lognormal: "lognormale", weibull: "Weibull" };

  // ---------------------------------------------------------------- state and helpers
  let lang = initial();
  const listeners = [];

  function decimal(str) { return lang === "it" ? String(str).replace(/(\d)\.(\d)/g, "$1,$2") : String(str); }
  function num(x, d) {
    if (x === null || x === undefined || !isFinite(x)) return "–";
    return decimal(d === undefined ? String(x) : Number(x).toFixed(d));
  }
  function g(x) {                       // Python's {:g}: 6 significant digits, no trailing zeros
    if (!isFinite(x)) return String(x);
    const a = Math.abs(x);
    let s = (a !== 0 && (a < 1e-4 || a >= 1e6)) ? Number(x).toExponential(5) : String(Number(Number(x).toPrecision(6)));
    s = s.replace(/\.?0+e/, "e");
    return s;
  }
  function fill(tpl, params) {
    return tpl.replace(/\{(\w+)(?::([^}]*))?\}/g, (_, k, spec) => {
      let v = params ? params[k] : undefined;
      if (v === undefined || v === null) return "";
      if (typeof v === "object" && !Array.isArray(v) && v.code) return renderMsg(v);
      if (Array.isArray(v)) return v.slice(0, 8).join(", ") + (v.length > 8 ? "…" : "");
      if (typeof v === "number") {
        if (spec === "g") return decimal(g(v));
        const m = spec && /^\.(\d+)f$/.exec(spec);
        if (m) return num(v, +m[1]);
        return decimal(String(v));
      }
      if (k === "fam" && lang === "it") return IT_FAM[v] || v;
      return String(v);
    });
  }
  function t(key, params) {
    const tpl = (D[lang] && D[lang][key] !== undefined) ? D[lang][key] : (D.en[key] !== undefined ? D.en[key] : key);
    return params ? tpl.replace(/\{(\w+)\}/g, (_, k) => (params[k] === undefined ? "" : String(params[k]))) : tpl;
  }
  function renderMsg(m, fallback) {
    if (!m || !m.code) return fallback || "";
    if (lang === "it" && IT_MSG[m.code]) return fill(IT_MSG[m.code], m.params || {});
    if (fallback) return fallback;
    return m.code;
  }

  function apply(root) {
    const doc = document.documentElement;
    doc.lang = lang;
    doc.setAttribute("data-lang", lang);
    if (!root) return;
    root.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.getAttribute("data-i18n")); });
    root.querySelectorAll("[data-i18n-attr]").forEach((el) => {
      for (const pair of el.getAttribute("data-i18n-attr").split(";")) {
        const [attr, key] = pair.split(":").map((x) => x.trim());
        if (attr && key) el.setAttribute(attr, t(key));
      }
    });
    root.querySelectorAll("[data-setlang]").forEach((b) => {
      b.setAttribute("aria-pressed", b.getAttribute("data-setlang") === lang ? "true" : "false");
    });
    if (!stored) {                       // no storage: carry the language in the links between pages
      root.querySelectorAll("a[data-page]").forEach((a) => {
        const base = a.getAttribute("href").split("?")[0].split("#");
        a.setAttribute("href", `${base[0]}?lang=${lang}${base[1] !== undefined ? "#" + base[1] : ""}`);
      });
    }
  }

  function set(l) {
    if (!LANGS.includes(l) || l === lang) return;
    lang = l;
    store.set(l);
    try {                                // keep a ?lang= already in the address consistent with the choice
      const u = new URL(window.location.href);
      if (u.searchParams.has("lang")) { u.searchParams.set("lang", l); window.history.replaceState(null, "", u.toString()); }
    } catch (e) { /* ignore */ }
    apply(document);
    for (const fn of listeners) { try { fn(lang); } catch (e) { console.error(e); } }
  }

  apply(null);                            // <html lang> and data-lang before the body is parsed
  document.addEventListener("DOMContentLoaded", () => {
    apply(document);
    document.querySelectorAll("[data-setlang]").forEach((b) => b.addEventListener("click", () => set(b.getAttribute("data-setlang"))));
  });

  window.I18N = {
    get lang() { return lang; }, t, num, decimal, msg: renderMsg, set,
    onchange(fn) { listeners.push(fn); }, dict: D, itMsg: IT_MSG,
  };
})();
