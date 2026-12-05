"""Controllo della conversione della linea a camme (Sez. 6 del paper): con i cicli della fonte, tau_i = 1/c_i min,
guasti dipendenti dall'operazione con p e r per ciclo = tassi per minuto x tau_i, capacita' N_i pubblicate (41 -> 40),
linea max-plus BBS. Atteso ~0,586 pezzi/min (fonte: 0,595 calcolato, 0,55 misurato).
Uso: python caso_buffer/scenario/controllo_fonte.py > results/caso_buffer/scenario/controllo_fonte.txt"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "sim"))
sys.path.insert(0, HERE)
from camme import C_SRC, N_SRC, P_MIN, R_MIN  # noqa: E402
from guasti import bbs_departures, th_from_departures  # noqa: E402

tau = 1.0 / C_SRC
N = np.minimum(N_SRC, 40).astype(np.int64)
M, reps = 2_000_000, 5
ths = []
for s in range(reps):
    rng = np.random.default_rng([20261203, s])
    p, r = P_MIN * tau, R_MIN * tau
    T = np.column_stack([tau[i] * (1.0 + (rng.random(M) < p[i]) * rng.geometric(r[i], M)) for i in range(len(tau))])
    ths.append(th_from_departures(bbs_departures(T, N)))
ths = np.array(ths)
print(f"TH con i cicli della fonte: {ths.mean():.4f} pezzi/min (sd fra {reps} repliche {ths.std(ddof=1):.4f}); "
      f"fonte 0,595 calcolato, 0,55 misurato")
