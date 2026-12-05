"""Differenze appaiate di TH sul set test_bn (collo di bottiglia spostato da solo), una riga per coppia (Fig. 8 del
paper). Stessa logica di model/analisi_perm_v3.py (confronto di ogni posizione p > 0 con p = 0, stessa
linea base e stesso W, replica per replica con gli stessi numeri casuali), piu' le differenze predette dai modelli.

Uso: python model/coppie_test_bn.py data/v4/v4.npz OUT.csv.gz RUN1 [RUN2 ...]
con RUN = cartella in results/v4 che contiene preds.npz.
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

npz, out, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
which = "test_bn"
D = np.load(npz)
sel = np.flatnonzero(D["role"] == which)
base, perm, W, ctrl, mode = D["base"][sel], D["perm"][sel], D["W"][sel], D["control"][sel], D["mode"][sel]
reps, R, y = D["th_reps"][sel], D["reps"][sel], D["y"][sel]
K = D["K"][sel] if "K" in D.files else np.full(len(sel), -1)
preds = {}
for r in runs:
    P = np.load(f"results/v4/{r}/preds.npz")
    assert np.array_equal(P[f"{which}_idx"], sel), r
    preds[r] = P[f"{which}_pred"].astype(np.float64)
key0 = {(b, w): i for i, (b, w, p) in enumerate(zip(base, W, perm)) if p == 0}
rows = []
for i in np.flatnonzero(perm > 0):
    j = key0.get((base[i], W[i]))
    if j is None:
        continue
    n = int(R[i])
    d = reps[i, :n] - reps[j, :n]
    m, s = d.mean(), d.std(ddof=1)
    h = stats.t.ppf(.975, n - 1) * s / np.sqrt(n)
    g = ("control" if ctrl[i] == 1 else str(mode[i]))
    row = dict(group=g, base=int(base[i]), W=int(W[i]), pos=int(perm[i]), K=int(K[i]), reps=n,
               y_ref=float(y[j]), y=float(y[i]), diff_sim=100 * (y[i] - y[j]) / y[j],
               diff_rep_mean=100 * m / y[j], ci_half=100 * h / y[j], sig=bool(abs(m) > h))
    for r, p in preds.items():
        row[f"diff_{r}"] = 100 * (p[i] - p[j]) / p[j]
    rows.append(row)
T = pd.DataFrame(rows)
T.to_csv(out, index=False, float_format="%.6g")
for g, s in T.groupby("group"):
    msg = f"{g:12s} n {len(s):5d} |diff| {s.diff_rep_mean.abs().mean():.3f}% sig {100 * s.sig.mean():.1f}% max {s.diff_rep_mean.abs().max():.2f}%"
    for r in runs:
        msg += f" | {r} corr {np.corrcoef(s.diff_sim, s[f'diff_{r}'])[0, 1]:.4f}"
    print(msg)
