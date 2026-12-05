"""Scenario camme: riassunto finale (frontiere verificate, ammissibilita', budget in eccesso, tempi).
Uso: python caso_buffer/scenario/analisi.py -> results/caso_buffer/scenario/riassunto.txt e frontiere.csv
Il Transformer e' il modello TH_MODEL (variabile d'ambiente, default v6c = modello finale): legge gpu_<TH_MODEL>*.json;
per un modello diverso da quello finale legge finale_<TH_MODEL>.json e scrive riassunto_<TH_MODEL>.txt, frontiere_<TH_MODEL>.csv.
I numeri della Sez. 6 del paper vengono da TH_MODEL=v6cL: i cammini della corsa in lotto (gpu_lotto.py, lotto_come_metodo.py),
cosi' che tempo e progetti vengano dalla stessa corsa (scripts/design_studies.sh)."""
import glob
import json
import os

import numpy as np

OUT = "results/caso_buffer/scenario"
MODEL = os.environ.get("TH_MODEL", "v6c")
SUF = "" if MODEL == "v6c" else f"_{MODEL}"
F = json.load(open(os.path.join(OUT, f"finale{SUF}.json")))
TARGETS = F["targets"]
D = F["designs"]
L = []
src = [d for d in D if d["method"] == "fonte"][0]
L.append(f"Buffer pubblicati (41 -> 40, B {src['B']}), senza miglioramenti: TH simulato {src['sim']:.2f} +/- {1.96 * src['se']:.2f} pezzi/h")

# tempi delle ricerche esaustive (128 configurazioni)
G = json.load(open(os.path.join(OUT, f"gpu_{MODEL}.json")))
L.append(f"\nTEMPI DELLE RICERCHE (128 configurazioni, cammino greedy fino all'obiettivo piu' alto o a N = 40)")
if G.get("lotto"):   # cammini della corsa in lotto come metodo a se' (lotto_come_metodo.py, TH_MODEL=v6cL: il paper)
    L.append(f"{MODEL}: {sum(r['n_eval'] for r in G['runs'])} valutazioni, {G['t_total_s']:.1f} s di parete su 1 {G['gpu']} "
             f"(corsa IN LOTTO {G['source']}: {G['steps']} passi, al piu' {G['rows_max']} righe per lotto; modello {G['model']})")
else:
    L.append(f"{MODEL}: {sum(r['n_eval'] for r in G['runs'])} valutazioni, {G['t_total_s']:.0f} s di parete su 1 {G['gpu']} "
             f"(mediana {np.median([r['t_s'] for r in G['runs']]):.2f} s per configurazione)")
times = {MODEL: dict(wall=G["t_total_s"], core=0.0, n=sum(r["n_eval"] for r in G["runs"]))}
# tempi della prima corsa (ricerca fermata 12 passi dopo l'obiettivo piu' alto, come la userebbe un progettista); le
# corse di DDX, MFM e SAA 1M fino a N = 40 (seconda corsa) servono solo alla verifica lungo il cammino
for pat, lab in [("saa_M20000k_*.json", "saa20000k"), ("corsa1_saa_M1000k_*.json", "saa1000k"),
                 ("corsa1_mfm_*.json", "mfm"), ("corsa1_ddx_*.json", "ddx")]:
    groups = {}
    for f in glob.glob(os.path.join(OUT, pat)):
        key = lab
        groups.setdefault(key, []).append(json.load(open(f)))
    for key, ds in sorted(groups.items()):
        runs = [r for d in ds for r in d["runs"]]
        core = sum(r["core_s"] for r in runs)
        wall = max(d["wall_s"] for d in ds)
        times[key] = dict(wall=wall, core=core, n=sum(r["n_eval"] for r in runs), parts=len(ds), nconf=len(runs))
        L.append(f"{key}: {len(runs)} configurazioni, {times[key]['n']} valutazioni, {core:.0f} core*s "
                 f"({core / 3600:.1f} core*h), parete {wall:.0f} s su {len(ds)} nodi da 46 core")
fl = os.path.join(OUT, f"gpu_{MODEL}_lotto.json")
if os.path.exists(fl):
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from greedy import first_reach
    Z = json.load(open(fl))
    B1 = {r["name"]: r for r in G["runs"]}
    pairs = same = 0
    for r in Z["runs"]:
        for T in TARGETS:
            ia, ib = first_reach(B1[r["name"]]["vals"], T), first_reach(r["vals"], T)
            if ia is None and ib is None:
                continue
            pairs += 1
            same += ia is not None and ib is not None and sum(B1[r["name"]]["path"][ia]) == sum(r["path"][ib])
    L.append(f"{MODEL} in lotto (gpu_lotto.py): {Z['n_eval']} valutazioni, {Z['t_total_s']:.1f} s su 1 {Z['gpu']}, al piu' {Z['rows_max']} righe "
             f"per lotto; stime entro {Z['max_rel_diff_vals']:.1e} della corsa sequenziale; budget uguali in {same} coppie "
             f"configurazione-obiettivo su {pairs}; cammini identici {Z['same_paths']}/{Z['n_conf']} (pareggi fra mosse)")
if "verify" in F:
    v = F["verify"]
    for m, c in v["core_s"].items():
        L.append(f"verifica {m}: {v['n_points'][m]} punti simulati ({v['reps']} rep x {v['M'] // 1000}k), {c:.0f} core*s")
    L.append(f"verifica, parete complessiva {v['wall_s']:.0f} s ({v['rounds']} turni, tutti i metodi insieme su 46 core)")

# frontiere
L.append("\nFRONTIERE: per obiettivo e numero u di macchine migliorate, budget B = sum N del progetto di ogni metodo, "
         "stima del metodo, TH simulato (50 rep x 4M, IC 95%), ammissibile se sim >= obiettivo")
methods = sorted({d["method"] for d in D if d["method"] != "fonte"})
rows = []
for T in TARGETS:
    L.append(f"\nobiettivo {T:.0f} pezzi/h")
    us = sorted({d["u"] for d in D if d["T"] == T})
    for u in us:
        ds = [d for d in D if d["T"] == T and d["u"] == u]
        feas = [d for d in ds if d["sim"] >= T]
        best = min((d["B"] for d in feas), default=None)
        for d in sorted(ds, key=lambda d: d["method"]):
            ok = d["sim"] >= T
            ex = (d["B"] - best) if best is not None else None
            L.append(f"  u {u} {d['method']:14s} {d['name']:10s} B {d['B']:4d} stima {d['est']:6.2f} sim {d['sim']:6.2f} "
                     f"+/- {1.96 * d['se']:.2f}  scarto {100 * (d['sim'] / T - 1):+.2f}%  {'OK' if ok else 'NO'}"
                     + (f"  eccesso {ex:+d}" if ok and ex is not None else ""))
            rows.append(dict(T=T, u=u, method=d["method"], name=d["name"], B=d["B"], est=d["est"], sim=d["sim"],
                             se=d["se"], ok=int(ok), best=best if best is not None else -1, alloc=" ".join(map(str, d["alloc"]))))
# sintesi per metodo
L.append("\nSINTESI PER METODO (coppie obiettivo-u in cui il metodo propone un progetto). Classi con l'IC 95% della valutazione "
         "finale: sopra (TH - IC > T), sotto (TH + IC < T), indistinguibile. Riferimento B*: budget minimo fra i progetti "
         "verificati di tutti i metodi con TH simulato >= T. dB = B - B* (negativo: meno buffer del necessario).")
for (T, u) in sorted({(x["T"], x["u"]) for x in rows}):
    ok = [x["B"] for x in rows if x["T"] == T and x["u"] == u and x["method"].endswith("+ver") and x["sim"] >= T]
    for x in rows:
        if x["T"] == T and x["u"] == u:
            x["Bstar"] = min(ok) if ok else -1
for m in methods:
    r = [x for x in rows if x["method"] == m]
    sc = np.array([x["sim"] / x["T"] - 1 for x in r])
    hi = sum(x["sim"] - 1.96 * x["se"] > x["T"] for x in r)
    lo = sum(x["sim"] + 1.96 * x["se"] < x["T"] for x in r)
    dB = np.array([x["B"] - x["Bstar"] for x in r if x["Bstar"] > 0])
    rel = np.array([(x["B"] - x["Bstar"]) / x["Bstar"] for x in r if x["Bstar"] > 0])
    L.append(f"  {m:18s} n {len(r):3d}  sopra {hi:3d} indist. {len(r) - hi - lo:3d} sotto {lo:3d}  scarto da T medio "
             f"{100 * sc.mean():+.2f}% (min {100 * sc.min():+.2f}%, max {100 * sc.max():+.2f}%)  dB medio {dB.mean():+.1f} "
             f"(min {dB.min():+d}, max {dB.max():+d}; {100 * rel.mean():+.1f}% di B*)")
rows.append(dict(T=0.0, u=0, method="fonte", name="S-", B=src["B"], est=float("nan"), sim=src["sim"], se=src["se"], ok=1,
                 best=-1, alloc=" ".join(map(str, src["alloc"])), Bstar=-1))
import csv  # noqa: E402
with open(os.path.join(OUT, f"frontiere{SUF}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
# ordine per efficienza crescente (configurazioni annidate) contro ricerca esaustiva, SAA 20M
ex = {(x["T"], x["u"]): x for x in rows if x["method"] == "saa20000k"}
ne = {(x["T"], x["u"]): x for x in rows if x["method"] == "saa20000k-nested"}
k = [key for key in ex if key in ne]
L.append(f"\nORDINE PER EFFICIENZA (SAA 20M): stessa configurazione dell'esaustiva in {sum(ex[q]['name'] == ne[q]['name'] for q in k)} "
         f"coppie su {len(k)}; differenza di budget massima {max(ne[q]['B'] - ex[q]['B'] for q in k)} posti")
# decisione con un prezzo illustrativo: un miglioramento costa quanto U posti di buffer; costo = B + U u
L.append("\nDECISIONE ILLUSTRATIVA (costo = B + U * u, U = posti di buffer equivalenti a un miglioramento)")
for T in TARGETS:
    for U in (10, 25, 50):
        parts = []
        for m in [MODEL, MODEL + "+ver", "saa20000k", "saa20000k+ver", "ddx", "ddx+ver", "mfm", "mfm+ver"]:
            r = [x for x in rows if x["method"] == m and x["T"] == T]
            if not r:
                continue
            b = min(r, key=lambda x: x["B"] + U * x["u"])
            parts.append(f"{m} u{b['u']} B{b['B']} sim {b['sim']:.2f}{'' if b['ok'] else '!'}")
        L.append(f"  T {T:.0f} U {U}: " + "; ".join(parts))
open(os.path.join(OUT, f"riassunto{SUF}.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
