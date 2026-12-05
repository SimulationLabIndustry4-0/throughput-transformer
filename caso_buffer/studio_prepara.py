"""Studio: istanze SINTETICHE (semi diversi dal pilota) e partenze delle ricerche (uniforme + 2 casuali).
Uscita: results/caso_buffer/studio/istanze.json."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from linee import SEED, bas_instance, random_allocs, transfer_instance, uniform_alloc  # noqa: E402

OUT = "results/caso_buffer/studio"
os.makedirs(OUT, exist_ok=True)
I = []
# linee transfer (DDX applicabile): k, r0, e0; budget medio per buffer 5 (stretto) e 15 (largo), N in [2, 40];
# la stessa linea (stesso seme) per i diversi budget
for j, (k, r0, e0) in enumerate([(15, 0.05, 0.90), (30, 0.03, 0.92), (45, 0.08, 0.93), (60, 0.02, 0.95)]):
    for nb in ((3, 5, 8, 15, 25) if k == 30 else (5, 15)):          # T30: curva TH-budget
        I.append(transfer_instance(f"T{k}-B{nb}", k, r0, e0, nb * (k - 1), (200 + j,)))
# linee BAS a distribuzioni miste (nessun metodo analitico rapido): budget medio per buffer 2 e 8, b in [0, 40]
for j, k in enumerate([10, 25, 40]):
    for nb in ((1, 2, 4, 8, 15) if k == 25 else (2, 8)):            # B25: curva TH-budget
        I.append(bas_instance(f"B{k}-B{nb}", k, nb * (k - 1), (300 + j,)))
for j, inst in enumerate(I):
    rng = np.random.default_rng([SEED, 40, j])
    inst["starts"] = [uniform_alloc(inst).tolist()] + random_allocs(inst, 2, rng).tolist()
json.dump(I, open(os.path.join(OUT, "istanze.json"), "w"))
for inst in I:
    print(inst["name"], inst["kind"], "k", inst["k"], "B", inst["B"], "scv max %.2f" % max(inst["st"]["scv"]),
          "t_rel min %.2f" % min(inst["st"]["t_rel"]))
