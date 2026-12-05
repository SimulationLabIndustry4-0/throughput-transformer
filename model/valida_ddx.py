"""Verifica della Proposizione 1: simulazione diretta a tempo discreto (sim/guasti.slotted) contro max-plus BBS con
T = 1 + Bernoulli(p) Geom(r) (sim/guasti.bbs_departures), e per k = 2 contro la catena di Markov esatta (baseline_ddx.two_machine).
Uso: python model/valida_ddx.py -> results/guasti/validazione_ddx.txt"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sim")]
import baseline_ddx as X  # noqa: E402
from guasti import bbs_departures, failure_times, slotted, th_from_departures  # noqa: E402

REPS, T = 5, 1_000_000
CASES = [  # (nome, r, p, N)
    ("k2 omogenea", [0.1, 0.1], [0.01, 0.01], [3]),
    ("k2 sbilanciata", [0.05, 0.2], [0.005, 0.03], [5]),
    ("k2 N=1", [0.1, 0.1], [0.02, 0.02], [1]),
    ("MIT 3 macchine", [0.2, 0.2, 0.2], [0.05, 0.25, 0.4], [5, 5]),
    ("k5 riparazioni lunghe", [0.02] * 5, [0.004] * 5, [4] * 4),
    ("k5 eterogenea", [0.05, 0.1, 0.2, 0.08, 0.15], [0.005, 0.02, 0.03, 0.01, 0.02], [2, 6, 3, 10]),
    ("k10 N=2", [0.1] * 10, [0.01] * 10, [2] * 9),
    ("k20 N=10", [0.05] * 20, [0.004] * 20, [10] * 19),
]


def ci(v):
    v = np.asarray(v)
    return v.mean(), 2.776 * v.std(ddof=1) / np.sqrt(len(v))


out = [f"Proposizione 1: TH (pezzi/ciclo) simulazione diretta contro max-plus BBS, {REPS} repliche x {T:,} cicli/pezzi, IC95",
       f"{'caso':24s} {'diretta':>16s} {'max-plus BBS':>16s} {'diff %':>8s} {'Markov k=2':>11s}"]
for name, r, p, N in CASES:
    r, p, N = np.array(r), np.array(p), np.array(N, np.int64)
    a = [slotted(p, r, N, T, 1000 + s) for s in range(REPS)]
    b = [th_from_departures(bbs_departures(failure_times(p, r, T, np.random.default_rng([7, s])), N)) for s in range(REPS)]
    (ma, ha), (mb, hb) = ci(a), ci(b)
    ex = f"{X.two_machine(r[0], p[0], r[1], p[1], int(N[0]))[0]:.5f}" if len(r) == 2 else "-"
    out.append(f"{name:24s} {ma:.5f}±{ha:.5f} {mb:.5f}±{hb:.5f} {100 * (mb / ma - 1):+8.3f} {ex:>11s}")
txt = "\n".join(out)
print(txt)
open(os.path.join(HERE, "..", "results", "guasti", "validazione_ddx.txt"), "w").write(txt + "\n")
