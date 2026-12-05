"""Regressione: Surrogato.predict riproduce model/predici.py sulla griglia DDX casuale (results/guasti2) e la simulazione.
Uso: python caso_buffer/verifica_surrogato.py [n]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from surrogato import MODEL, Surrogato  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
rows = json.load(open("results/guasti2/casi.json"))[:n]
ref = [json.load(open(f"results/guasti2/pred_{MODEL}_M_alibi_360k_s{s}_bbs.json"))["pred"] for s in (0, 1)]
S = Surrogato()
d, e_sim = [], []
for r in rows:
    S.set_line(r["st"], bbs=True)
    p = S.predict(np.array([r["N"]]), per_seed=True)[0]
    d.append(np.abs(p - np.array([ref[0][str(r["cid"])], ref[1][str(r["cid"])]])) / p)
    e_sim.append(p.mean() / r["th_bbs"] - 1)
d = np.array(d)
print(f"device {S.dev} amp {S.amp}: scarto relativo da predici.py max {d.max():.2e} medio {d.mean():.2e} su {n} linee")
print(f"ensemble contro simulazione BBS: MAPE {100 * np.mean(np.abs(e_sim)):.3f}%  bias {100 * np.mean(e_sim):+.3f}%")
