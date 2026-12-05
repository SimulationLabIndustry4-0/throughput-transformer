"""Analisi dello studio: guadagno sull'uniforme e scarto dalla migliore soluzione (valutazione finale indipendente,
40 rep x 2M, numeri casuali comuni, IC 95% appaiati), tempi, errore del Transformer sulle soluzioni, buffer ai limiti.
Le chiavi v6, v6_p0..p2, v6+sim, v6+saa (e la colonna err_v6) indicano il Transformer degli studi (modello finale, gpu_<istanza>.json).
Uscite: results/caso_buffer/studio/{tabella.csv, riassunto_studio.txt}."""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

OUT = "results/caso_buffer/studio"
I = {i["name"]: i for i in json.load(open(os.path.join(OUT, "istanze.json")))}
P = json.load(open(os.path.join(OUT, "pred_soluzioni.json"))) if os.path.exists(os.path.join(OUT, "pred_soluzioni.json")) else {}
rows = []
def carica(f):
    """File completo se ha la valutazione finale, altrimenti la valutazione parziale (finale_parziale.py), se c'e'."""
    c = json.load(open(f))
    p = f.replace(".json", ".parziale.json")
    if "final" not in c and os.path.exists(p):
        c = json.load(open(p))
    return c


FILES = sorted(f for f in glob.glob(os.path.join(OUT, "cpu_*.json")) if not f.endswith(".parziale.json"))
PARZIALI = []
for f in FILES:
    c = carica(f)
    if "final" not in c:
        continue
    nm = c["name"]
    if c["final"].get("parziale"):
        PARZIALI.append(nm)
    inst = I[nm]
    G = json.load(open(os.path.join(OUT, f"gpu_{nm}.json")))
    F = np.array(c["final"]["sim"])
    R = len(F)
    names = c["final"]["names"]
    A = np.array(c["final"]["allocs"])
    m = F.mean(0)
    iu, ib = names.index("uniforme"), int(np.argmax(m))
    tq = stats.t.ppf(0.975, R - 1)
    # tempi (parete, risorsa) per metodo
    tg = G["t_gpu_s"]
    T = {"uniforme": (0, 0, ""), "v6": (tg, 0, "V100")}
    sh, po = c["shortlist"], c["polish"]
    T["v6+sim"] = (tg + sh["wall_s"], sh["core_s"], "V100 + 46 core")
    T["v6+saa"] = (tg + sh["wall_s"] * 0 + po["wall_s"], po["core_s"], "V100 + 46 core")
    for r in c["saa"]:
        T[f"sim{r['M'] // 1000}k_p{r['start']}"] = (r["wall_s"], r["core_s"], "46 core")
    for r in c.get("ddx", []):
        T[f"ddx_p{r['start']}"] = (r["wall_s"], r["core_s"], "46 core")
    for i, k in enumerate(G["runs"]):
        T[f"v6_p{i}"] = (k["t_s"], 0, "V100")
    n_eval = {"v6": G["n_eval"], "v6+saa": po["n_eval"]}
    n_eval.update({f"sim{r['M'] // 1000}k_p{r['start']}": r["n_eval"] for r in c["saa"]})
    n_eval.update({f"ddx_p{r['start']}": r["n_eval"] for r in c.get("ddx", [])})
    for j, k in enumerate(names):
        du, db = F[:, j] - F[:, iu], F[:, j] - F[:, ib]
        a = A[j]
        rows.append(dict(
            istanza=nm, tipo=inst["kind"], k=inst["k"], B=inst["B"], b_medio=inst["B"] / (inst["k"] - 1), metodo=k,
            th=m[j], guadagno=100 * du.mean() / m[iu], guadagno_ic=100 * tq * du.std(ddof=1) / np.sqrt(R) / m[iu],
            scarto=100 * db.mean() / m[ib], scarto_ic=100 * tq * db.std(ddof=1) / np.sqrt(R) / m[ib], migliore=names[ib],
            parete_s=T.get(k, (np.nan,))[0], core_s=T.get(k, (0, np.nan))[1], risorsa=T.get(k, (0, 0, ""))[2],
            valutazioni=n_eval.get(k, np.nan),
            err_v6=100 * (P[nm][k] / m[j] - 1) if nm in P else np.nan,
            al_min=int((a == inst["lo"]).sum()), al_max=int((a == inst["hi"]).sum()), n_buf=len(a)))
D = pd.DataFrame(rows)
gmax = D.groupby("istanza").guadagno.transform("max")
D["saturata"] = gmax < 0.3                      # l'allocazione quasi non conta (TH ~ r_b anche con l'uniforme)
D["quota"] = np.where(D.saturata, np.nan, 100 * D.guadagno / gmax)    # % del guadagno disponibile catturato
D.to_csv(os.path.join(OUT, "tabella.csv"), index=False)

L = []
say = L.append
say(f"STUDIO ALLOCAZIONE BUFFER - {D.istanza.nunique()} istanze sintetiche; valutazione finale 40 rep x 2M pezzi, seme 20261126")
say("guadagno = TH rispetto all'uniforme (%); scarto = TH rispetto alla migliore soluzione trovata da qualunque metodo (%);")
say("IC 95% appaiati sulle repliche. Tempi: parete; v6 su 1 V100, simulazione e DDX su 46 core Xeon (core*s a parte).")
main = ["v6", "v6_p0", "v6+sim", "v6+saa", "sim10k_p0", "sim50k_p0", "sim250k_p0", "sim1000k_p0", "ddx_p0"]
for nm, g in D.groupby("istanza", sort=False):
    g = g.set_index("metodo")
    say(f"\n{nm} ({g.tipo.iloc[0]}, k {g.k.iloc[0]}, B {g.B.iloc[0]}): uniforme TH {g.loc['uniforme', 'th']:.4f}, "
        f"migliore {g.migliore.iloc[0]} {g.th.max():.4f}")
    for k in main:
        if k not in g.index:
            continue
        r = g.loc[k]
        say(f"  {k:12s} guadagno {r.guadagno:+6.2f} ± {r.guadagno_ic:.2f}  scarto {r.scarto:+6.3f} ± {r.scarto_ic:.3f}  "
            f"parete {r.parete_s:8.1f} s  core*s {r.core_s:9.0f}  valutazioni {r.valutazioni:8.0f}  err v6 {r.err_v6:+.3f}%  "
            f"ai limiti {r.al_min}+{r.al_max}/{r.n_buf}")
sat = sorted(D[D.saturata].istanza.unique())
say(f"\nIstanze sature (guadagno massimo < 0,3%, escluse dal riepilogo): {sat}")
say("RIEPILOGO per metodo (media sulle istanze non sature; tra parentesi transfer / BAS); quota = % del guadagno disponibile")
for k in main:
    g = D[(D.metodo == k) & ~D.saturata]
    if g.empty:
        continue
    t, b = g[g.tipo == "transfer"], g[g.tipo == "bas"]
    say(f"  {k:12s} n {len(g):2d}  guadagno {g.guadagno.mean():+.2f} ({t.guadagno.mean():+.2f} / {b.guadagno.mean():+.2f})  "
        f"scarto {g.scarto.mean():+.3f} ({t.scarto.mean():+.3f} / {b.scarto.mean():+.3f})  "
        f"scarto peggiore {g.scarto.min():+.3f}  quota media {g.quota.mean():.1f}% (min {g.quota.min():.1f})  parete mediana {g.parete_s.median():.1f} s  "
        f"core*s mediani {g.core_s.median():.0f}  |err v6| medio {g.err_v6.abs().mean():.3f}%")
open(os.path.join(OUT, "riassunto_studio.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))

# ---- duale (lettura dalle curve TH-budget): budget per buffer minimo per raggiungere il TH dell'uniforme a un budget dato
TARGET_AT = {"T30": 15, "B25": 4}
du = []
for line, bref in TARGET_AT.items():
    g = D[D.istanza.str.startswith(line + "-")]
    if g.istanza.nunique() < 5:
        continue
    tgt = float(g[(g.metodo == "uniforme") & (g.b_medio.round() == bref)].th.iloc[0])
    r = dict(linea=line, target=tgt, b_uniforme=float(bref))
    for k in ("v6", "sim1000k_p0", "ddx_p0", "v6+saa"):
        s = g[g.metodo == k].sort_values("b_medio")
        if len(s) < 5:
            continue
        x, y = np.log(s.b_medio.to_numpy()), s.th.to_numpy()
        i = int(np.searchsorted(y, tgt))          # TH crescente col budget
        r[f"b_{k}"] = float(np.exp(x[i - 1] + (tgt - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]))) if 0 < i < len(y) else np.nan
    du.append(r)
    say(f"duale {line}: TH obiettivo {tgt:.4f} (uniforme con {bref} per buffer) -> v6 {r.get('b_v6', np.nan):.2f}, "
        f"SAA 1M {r.get('b_sim1000k_p0', np.nan):.2f}, DDX {r.get('b_ddx_p0', np.nan):.2f} per buffer "
        f"(risparmio v6 {100 * (1 - r.get('b_v6', np.nan) / bref):.0f}%)")
# duale diretto (facoltativo: duale_gpu.json e duale_cpu.json, prodotti da script non inclusi nel repository)
fd = os.path.join(OUT, "duale_cpu.json")
if os.path.exists(fd):
    dd = json.load(open(fd))
    dg = json.load(open(os.path.join(OUT, "duale_gpu.json")))
    for r in du:
        x = dd[r["linea"]]
        k1 = I[x["ref"]]["k"] - 1
        r.update(B_ref=x["B_ref"], B_v6=x["B_star_v6"], B_verificato=x["B_min_verificato"],
                 b_v6_diretto=x["B_star_v6"] / k1, b_verificato=x["B_min_verificato"] / k1, t_v6_s=dg[r["linea"]]["t_s"],
                 th_sim_B_v6=next(z["th"] for z in x["rows"] if z["B"] == x["B_star_v6"]),
                 diff_B_v6=next(z["diff_vs_target"] for z in x["rows"] if z["B"] == x["B_star_v6"]),
                 ic_B_v6=next(z["ci"] for z in x["rows"] if z["B"] == x["B_star_v6"]))
        say(f"duale diretto {r['linea']}: obiettivo {r['target']:.4f} = uniforme con B {x['B_ref']}; bisezione v6 B* {x['B_star_v6']} "
            f"({r['b_v6_diretto']:.2f} per buffer, {r['t_v6_s']:.1f} s su V100), TH simulato a B* {r['diff_B_v6']:+.3f}% ± {r['ic_B_v6']:.3f} "
            f"dall'obiettivo; minimo B verificato fra quelli provati {x['B_min_verificato']} "
            f"(risparmio {100 * (1 - x['B_min_verificato'] / x['B_ref']):.1f}%)")
if du:
    pd.DataFrame(du).to_csv(os.path.join(OUT, "duale.csv"), index=False)
    open(os.path.join(OUT, "riassunto_studio.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-2 * len(du):]))

# ---- confronti appaiati v6 contro gli altri metodi, per istanza non satura (IC 95% sulle 40 repliche)
say("\nCONFRONTI APPAIATI v6 - metodo (punti % del TH dell'uniforme), istanze non sature")
cmp = {}
for f in FILES:
    c = carica(f)
    if "final" not in c or c["name"] in sat:
        continue
    F, n = np.array(c["final"]["sim"]), c["final"]["names"]
    tq = stats.t.ppf(0.975, len(F) - 1)
    for o in ("v6+sim", "v6+saa", "sim250k_p0", "sim1000k_p0", "ddx_p0"):
        if o in n:
            d = 100 * (F[:, n.index("v6")] - F[:, n.index(o)]) / F[:, n.index("uniforme")].mean()
            cmp.setdefault(o, []).append((d.mean(), tq * d.std(ddof=1) / np.sqrt(len(d))))
for o, v in cmp.items():
    w, l = sum(m - h > 0 for m, h in v), sum(m + h < 0 for m, h in v)
    say(f"  v6 - {o:12s} istanze {len(v):2d}: v6 meglio {w}, peggio {l}, pari {len(v) - w - l}; media {np.mean([m for m, _ in v]):+.3f}, "
        f"min {min(m for m, _ in v):+.3f}, max {max(m for m, _ in v):+.3f}")
open(os.path.join(OUT, "riassunto_studio.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L[-len(cmp) - 1:]))

# ---- IC sulle istanze (t di Student sulle istanze non sature) per scarto medio e per v6 - metodo
say("\nIC 95% SULLE ISTANZE NON SATURE (variabilita' fra istanze)")
ns = D[~D.saturata]
for k in main:
    x = ns[ns.metodo == k].scarto.to_numpy()
    if len(x) > 2:
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        say(f"  scarto medio {k:12s} {x.mean():+.3f} ± {h:.3f} (n {len(x)})")
for o, v in cmp.items():
    x = np.array([m for m, _ in v])
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    say(f"  v6 - {o:12s} {x.mean():+.3f} ± {h:.3f} pp (n {len(x)})")

# ---- semi dell'ottimizzatore: dispersione fra partenze (TH della valutazione finale)
say("\nDISPERSIONE FRA PARTENZE (max - min del TH finale fra le partenze, % del TH dell'uniforme; istanze non sature)")
disp = {"v6 (3 partenze)": [], "SAA 10k (2)": [], "SAA 50k (2)": [], "SAA 250k (2)": []}
for f in FILES:
    c = carica(f)
    if "final" not in c or c["name"] in sat:
        continue
    m, n = np.array(c["final"]["sim"]).mean(0), c["final"]["names"]
    mu = m[n.index("uniforme")]
    for lab, keys in (("v6 (3 partenze)", ["v6_p0", "v6_p1", "v6_p2"]), ("SAA 10k (2)", ["sim10k_p0", "sim10k_p1"]),
                      ("SAA 50k (2)", ["sim50k_p0", "sim50k_p1"]), ("SAA 250k (2)", ["sim250k_p0", "sim250k_p1"])):
        if all(k in n for k in keys):
            v = [m[n.index(k)] for k in keys]
            disp[lab].append(100 * (max(v) - min(v)) / mu)
for lab, v in disp.items():
    if v:
        say(f"  {lab:16s} mediana {np.median(v):.3f}  media {np.mean(v):.3f}  max {np.max(v):.3f}  (n {len(v)})")

# ---- confronto a pari tempo di parete (circa quello di v6)
say("\nPARI TEMPO: v6 (1 partenza) contro SAA con tempo di parete simile (mediane sulle istanze non sature)")
for k in ("v6_p0", "v6", "sim10k_p0", "sim50k_p0"):
    g = ns[ns.metodo == k]
    say(f"  {k:10s} parete mediana {g.parete_s.median():6.1f} s  quota media del guadagno {g.quota.mean():5.1f}%  scarto medio {g.scarto.mean():+.3f}")
say(f"\nConteggi: {D.istanza.nunique()} istanze con valutazione finale (di cui senza DDX, valutazione parziale: {PARZIALI}), {ns.istanza.nunique()} non sature, "
    f"{D[D.tipo == 'transfer'].istanza.nunique()} transfer, {D[D.tipo == 'bas'].istanza.nunique()} BAS")
open(os.path.join(OUT, "riassunto_studio.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L[[i for i, x in enumerate(L) if x.startswith("\nIC 95%")][0]:]))
