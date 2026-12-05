"""Controllo: model/baseline_ddx.py (codice di questo repository, parametri di default) contro la colonna Approximation
delle Tab. III-IV di Gershwin (1987), linee omogenee r = p = 0,1, N = 5 e 10, k 4-20."""
import sys, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
from model.baseline_ddx import ddx
KS = [4, 5, 6, 7, 8, 10, 13, 17, 20]
APX = {5: [0.2806, 0.2630, 0.2516, 0.2438, 0.2382, 0.2309, 0.2248, 0.2206, 0.2188],
       10: [0.3352, 0.3228, 0.3149, 0.3095, 0.3056, 0.3006, 0.2964, 0.2936, 0.2924]}
mx = 0; t0 = time.time()
print(" N   k  G87     DDX      diff    it conv")
for N in (5, 10):
    for k, a in zip(KS, APX[N]):
        d = ddx(np.full(k, 0.1), np.full(k, 0.1), [N] * (k - 1))
        df = d["E"] - a; mx = max(mx, abs(round(d["E"], 4) - a))
        print(f"{N:2d} {k:3d}  {a:.4f}  {d['E']:.5f} {df:+.5f} {d['it']:5d} {d['conv']}")
print(f"max |round4(DDX) - G87| = {mx:.4f}; tempo totale {time.time()-t0:.1f} s")
