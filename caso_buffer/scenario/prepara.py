"""Scenario camme: 128 configurazioni (sottoinsiemi di macchine con riparazione piu' rapida) con i token statici.
Uscita: results/caso_buffer/scenario/istanze.json."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camme import ELIG, N_SRC, OPS, TARGETS, configs, instance  # noqa: E402

OUT = "results/caso_buffer/scenario"
os.makedirs(OUT, exist_ok=True)
I = [instance(c) for c in configs()]
json.dump(dict(instances=I, targets=TARGETS, elig=ELIG.tolist(), ops=OPS, N_src=np.minimum(N_SRC, 40).tolist()),
          open(os.path.join(OUT, "istanze.json"), "w"))
for inst in I[:3] + I[-1:]:
    e = 1 / (1 + np.array(inst["p"]) / np.array(inst["r"]))
    print(inst["name"], "u", inst["u"], "t_b %.4f" % inst["t_b"], "e min %.3f max %.3f" % (e.min(), e.max()),
          "scv max %.2f" % max(inst["st"]["scv"]), "r max %.3f" % max(inst["r"]))
print(len(I), "configurazioni")
