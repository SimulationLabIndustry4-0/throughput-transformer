"""Riassunto della campagna v4 (training su K 2-40). Legge data/v4/v4.npz e results/v4/*/; confronta con v3b (training K 5-20).
Uso: python model/analisi_v4.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analisi_v3b as A  # noqa: E402

D = np.load("data/v4/v4.npz")
runs = A.load_runs(lambda n: True, res="results/v4")
COLS = [("M 240k", ["M_alibi_240k_s0", "M_alibi_240k_s1"]), ("M 60k", ["M_alibi_60k_s0"]),
        ("senza pos", ["M_none_240k_s0"]), ("senza attenz", ["deepsets_240k_s0"]), ("MLP riass", ["mlp_summary"])]
ROLES = ["val", A.POOLED_FAMILY, "test_family", "test_short", "test_iid", "test_long", "test_xlong", "test_xxlong", "test_xxlong_family",
         "grid_test", "test_perm", "test_bn"]
A.p("=" * 120)
A.p("v4: training su K 2-40 (1M linee). In distribuzione: test_short (2-4), test_iid (5-20), test_long (21-40), 20 rep.")
A.p("Estrapolazione: test_xlong (41-80), test_xxlong (81-100). M 240k = media 2 semi.")
A.p(A.FAMILY_NOTE)
A.table(D, runs, ROLES, COLS)
A.p("\nErrore per K")
A.by_k(D, runs, ["M_alibi_240k_s0", "M_alibi_60k_s0", "M_none_240k_s0", "deepsets_240k_s0"],
       ["test_short", "test_iid", "test_long", "test_xlong", "test_xxlong"])
A.p("\nCurve di training (val MAPE %)")
for n in ["M_alibi_240k_s0", "M_alibi_240k_s1", "M_none_240k_s0", "deepsets_240k_s0"]:
    if n in runs:
        h = runs[n][0]["history"]
        A.p(f"  {n:20s} " + " ".join(f"{x['step'] // 1000}k:{x['val_MAPE_%']:.3f}" for x in h[9::10])
            + f" | {runs[n][0]['train_time_s'] / 3600:.1f} h, {h[-1]['campioni_al_s']:,.0f} campioni/s")
A.p("\nCollo di bottiglia spostato da solo (test_bn)")
A.J["test_bn"] = A.perm("data/v4/v4.npz", runs, ["M_alibi_240k_s0", "M_none_240k_s0", "deepsets_240k_s0"], "test_bn")
os.makedirs("results/v4", exist_ok=True)
open("results/v4/riassunto.txt", "w").write("\n".join(A.OUT) + "\n")
json.dump(A.J, open("results/v4/riassunto.json", "w"), indent=1, default=float)
