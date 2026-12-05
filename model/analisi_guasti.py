"""Analisi della griglia DDX (results/guasti): DDX contro simulazione BBS, modello finale e M_gen (v4, zero-shot, BAS b = N-2),
per ogni file pred_*.json presente.
Uso: python model/analisi_guasti.py [results/guasti | results/guasti2]  -> <cartella>/riassunto.txt"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else "results/guasti"
df = pd.read_csv(f"{R}/casi.csv")
runs = {}
for f in sorted(glob.glob(f"{R}/pred_*.json")):
    name = os.path.basename(f)[5:-5]
    P = json.load(open(f))
    df[name] = df.cid.astype(str).map(P["pred"])
    runs[name] = 1e3 * P["t_s"] / P["n"]
g = df[df.het < 2].copy()
if g.k.nunique() > 10:                       # griglia casuale (v6): classi di k e dei parametri
    g = g.assign(k=pd.cut(g.k, [2, 5, 10, 20, 40, 60, 80], labels=["3-5", "6-10", "11-20", "21-40", "41-60", "61-80"]),
                 r0=pd.cut(g.r0, [0, 0.02, 0.05, 0.1, 0.4]), e0=pd.cut(g.e0, [0.7, 0.85, 0.9, 0.97]),
                 N0=pd.cut(g.N0, [1, 3, 5, 10, 30]))
g["in_range"] = (g.b_max <= 10) & (g.scv_max <= 2.5)
out = [f"Griglia DDX: {len(g)} linee (k {g.k.min()}-{g.k.max()}), + {int((df.het == 2).sum())} dell'esempio a 3 macchine delle dispense MIT",
       f"rumore simulazione (sd/media sulle 3 repliche) mediano {100 * np.median(g.th_bbs_sd / g.th_bbs):.3f}%",
       f"DDX tempo medio {g.t_ddx_s.mean():.2f} s, max {g.t_ddx_s.max():.1f} s; ms/linea Transformer: "
       + ", ".join(f"{k} {v:.2f}" for k, v in runs.items())]


def mape(s, c, t):
    return 100 * np.mean(np.abs(s[c] / s[t] - 1))


cols = [c for c in runs if not c.endswith("_bbs")]
cols_b = [c for c in runs if c.endswith("_bbs")]
for name, sub in [("tutte", g), ("in range v4 (b<=10, SCV<=2,5)", g[g.in_range]), ("fuori range v4", g[~g.in_range])]:
    out.append(f"\n{name} (n={len(sub)})")
    out.append(f"  verita' BBS (linea DDX):   DDX {mape(sub, 'th_ddx', 'th_bbs'):.3f}   BAS(N-2) sim {mape(sub, 'th_bas', 'th_bbs'):.3f}   "
               + "  ".join(f"{c} {mape(sub, c, 'th_bbs'):.3f}" for c in cols_b + cols))
    out.append("  verita' BAS(N-2) (zero-shot 'guasti come distribuzione'): "
               + "  ".join(f"{c} {mape(sub, c, 'th_bas'):.3f}" for c in cols))
best_b = cols_b[0] if cols_b else None
out.append("\nper k:")
for k, s in g.groupby("k", observed=True):
    line = f"  k={k!s:>5} n={len(s)}  DDX {mape(s, 'th_ddx', 'th_bbs'):.2f}  bias BAS {mape(s, 'th_bas', 'th_bbs'):.2f}"
    for c in cols_b + cols[:1]:
        line += f"  {c}/BBS {mape(s, c, 'th_bbs'):.2f}"
    if cols:
        line += f"  {cols[0]}/BAS {mape(s, cols[0], 'th_bas'):.2f}"
    out.append(line)
for col in ("N0", "e0", "r0"):
    out.append(f"\nper {col}:")
    for k, s in g.groupby(col, observed=True):
        out.append(f"  {k}: DDX {mape(s, 'th_ddx', 'th_bbs'):.2f}" + "".join(f"  {c} {mape(s, c, 'th_bbs'):.2f}" for c in cols_b))
f3 = df[df.het == 2]
if len(f3):
    out.append(f"\nesempio dispense (3 macchine, {len(f3)} punti): DDX {mape(f3, 'th_ddx', 'th_bbs'):.3f}"
               + "".join(f"  {c} {mape(f3, c, 'th_bbs'):.3f}" for c in cols_b))
txt = "\n".join(out)
print(txt)
open(f"{R}/riassunto.txt", "w").write(txt + "\n")
