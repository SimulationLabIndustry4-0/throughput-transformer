"""Scenario camme: lettura del pilota (errore del Transformer, DDX e MFM sui punti dei cammini del Transformer; rumore della
simulazione). Modello: TH_MODEL (variabile d'ambiente, default v6c = modello finale), come in cpu.py.
Uso: python caso_buffer/scenario/analisi_pilota.py  -> results/caso_buffer/scenario/pilota.txt"""
import json
import os

import numpy as np

OUT = "results/caso_buffer/scenario"
MODEL = os.environ.get("TH_MODEL", "v6c")
SUF = "" if MODEL == "v6c" else f"_{MODEL}"
G = {r["name"]: r for r in json.load(open(os.path.join(OUT, f"gpu_{MODEL}.json")))["runs"]}
P = json.load(open(os.path.join(OUT, f"pilota{SUF}.json")))
L = []
err, sd_rep, se, dis, near = [], [], [], [], []
for nm, idx in P["points"].items():
    S = np.array(P["sim"][nm])                    # reps x punti
    m = S.mean(0)
    v = np.array(G[nm]["vals"])[idx]
    err += list(v / m - 1)
    sd_rep += list(S.std(0, ddof=1) / m)
    se += list(S.std(0, ddof=1) / np.sqrt(S.shape[0]) / m)
    if "seed_vals" in G[nm]:
        sv = np.array(G[nm]["seed_vals"])[idx]
        dis += list(np.abs(sv[:, 0] - sv[:, 1]) / v)
    near += list((m > 44) & (m < 52))
err, sd_rep, se, dis, near = map(np.array, (err, sd_rep, se, dis, near))
L.append(f"PILOTA scenario camme: {len(err)} punti dei cammini {MODEL} (128 configurazioni, un punto ogni {6} passi), "
         f"{P['reps']} rep x {P['M'] // 1000}k pezzi; simulazione {P['wall_sim_s']:.0f} s, {P['core_sim_s']:.0f} core*s")
for lab, sel in [("tutti", np.ones_like(near)), ("TH 44-52 pezzi/h", near)]:
    e = err[sel]
    if not e.size:
        L.append(f"{MODEL} contro simulazione ({lab}, n 0)")
        continue
    L.append(f"{MODEL} contro simulazione ({lab}, n {sel.sum()}): MAPE {100 * np.mean(np.abs(e)):.3f}%  bias {100 * np.mean(e):+.3f}%  "
             f"RMSE {100 * np.sqrt(np.mean(e ** 2)):.3f}%  p95 |err| {100 * np.quantile(np.abs(e), 0.95):.3f}%  max {100 * np.abs(e).max():.3f}%")
L.append(f"errore standard della media simulata: mediana {100 * np.median(se):.3f}% (pavimento del rumore sulla MAPE "
         f"{100 * np.sqrt(2 / np.pi) * np.median(se):.3f}%)")
L.append(f"deviazione standard relativa di UNA replica di {P['M'] // 1000}k pezzi: mediana {100 * np.median(sd_rep):.3f}%, "
         f"p90 {100 * np.quantile(sd_rep, 0.9):.3f}%")
s1 = np.median(sd_rep) * np.sqrt(P["M"])
for M in (1e6, 2e6, 5e6, 10e6, 20e6):
    L.append(f"  -> stimata per un campione di {M / 1e6:.0f}M pezzi: {100 * s1 / np.sqrt(M):.3f}%")
if dis.size:
    L.append(f"disaccordo fra i semi {MODEL} |s0-s1|/media: mediana {100 * np.median(dis):.3f}%")
# errore del Transformer con buffer uguali (primo passo: N = 2 ovunque; ultimo: N = 40 ovunque)
e0, eL = [], []
for nm, idx in P["points"].items():
    S = np.array(P["sim"][nm]).mean(0)
    v = np.array(G[nm]["vals"])[idx]
    e0.append(v[0] / S[0] - 1)
    eL.append(v[-1] / S[-1] - 1)
L.append(f"{MODEL} con N = 2 ovunque: bias {100 * np.mean(e0):+.3f}% (min {100 * min(e0):+.3f}, max {100 * max(e0):+.3f}); "
         f"con N = 40 ovunque: {100 * np.mean(eL):+.3f}% (min {100 * min(eL):+.3f}, max {100 * max(eL):+.3f})")
# DDX e MFM su tutti i punti simulati (pilota_ana.json, cpu.py pilota_ana)
fa = os.path.join(OUT, f"pilota_ana{SUF}.json")
if os.path.exists(fa):
    A = json.load(open(fa))["ana"]
    sim = {}
    for nm, idx in P["points"].items():
        S = np.array(P["sim"][nm]).mean(0)
        for k, i in enumerate(idx):
            sim[(nm, tuple(G[nm]["path"][i]))] = S[k]
    for k in ("ddx", "mfm"):
        e = np.array([x[k] / sim[(x["name"], tuple(x["alloc"]))] - 1 for x in A])
        t = np.array([x[k + "_s"] for x in A])
        L.append(f"{k.upper()} contro simulazione (tutti i {len(e)} punti): MAPE {100 * np.mean(np.abs(e)):.3f}%  bias {100 * np.mean(e):+.3f}%  "
                 f"RMSE {100 * np.sqrt(np.mean(e ** 2)):.3f}%  max {100 * np.abs(e).max():.3f}%; tempo per valutazione mediana {np.median(t):.3f} s; "
                 f"non convergenti {sum(not x[k + '_conv'] for x in A)}")
open(os.path.join(OUT, "pilota.txt"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
