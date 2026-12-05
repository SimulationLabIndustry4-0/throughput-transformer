"""Analisi della corsa BAS variante AOR (results/v4/bas_aor) contro la corsa con il codice 2010 sulle stesse linee:
MAPE per ruolo con e senza le linee arrivate a 400 iterazioni, e per classi di K.
Uso: python model/bas_aor_analisi.py > results/revisione/bas_aor_analisi.txt"""
import numpy as np
D = np.load("data/v4/v4.npz")
y, role, lk, li = D["y"], D["role"], D["line_K"], D["line_idx"]
old = np.load("results/v4/baseline_bas.npz")
oldp = dict(zip(old["idx"].tolist(), old["pred"].tolist()))
P = [np.load(f"results/v4/bas_aor/shard_{s}.npz") for s in range(8)]
idx = np.concatenate([p["idx"] for p in P]); pred = np.concatenate([p["pred"] for p in P])
it = np.concatenate([p["it"] for p in P])
K = np.array([lk[li[i]] for i in idx]); yy = y[idx]; rr = role[idx]
ape = 100 * abs(pred / yy - 1); apeo = 100 * abs(np.array([oldp[i] for i in idx]) / yy - 1)
print("MAPE % variante AOR / codice 2010")
for r in ("test_short", "test_iid", "test_long"):
    s = rr == r; c = s & (it < 400); n = s & (it >= 400)
    print(f"{r:10s} tutte {ape[s].mean():.3f}/{apeo[s].mean():.3f} (n={s.sum()})  convergenti {ape[c].mean():.3f}/{apeo[c].mean():.3f}"
          f" (n={c.sum()})  a 400 iterazioni " + (f"{ape[n].mean():.3f}/{apeo[n].mean():.3f}" if n.any() else "-") + f" (n={n.sum()})")
for lo, hi in [(2, 2), (3, 4), (5, 10), (11, 20), (21, 30), (31, 40)]:
    s = (K >= lo) & (K <= hi)
    print(f"K {lo:2d}-{hi:2d}: AOR {ape[s].mean():.2f}  2010 {apeo[s].mean():.2f}  n={s.sum()}  a 400 it. {int((it[s] >= 400).sum())}")
