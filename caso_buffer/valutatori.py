"""Valutatori CPU per la ricerca locale (CPU): simulazione a numeri casuali comuni e DDX, in parallelo.

SimEval: ottimizzazione per approssimazione campionaria (SAA). Ogni worker genera UNA volta le stesse matrici dei tempi
(reps repliche x M pezzi, seme fisso) e valuta un blocco di allocazioni: tutte le allocazioni della ricerca vedono gli
stessi numeri casuali, quindi il confronto tra mosse non e' disturbato dal rumore fra repliche (ma la ricerca puo'
adattarsi al campione se M e' piccolo: e' il compromesso fedelta'/tempo che si misura).
DDXEval: DDX su ogni allocazione, con cache; conta i core*s e le non convergenze.
"""
from __future__ import annotations

import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "model")]
import baseline_ddx as X  # noqa: E402
from simula import sample_times, th_rb  # noqa: E402

_W = {}


def _init_sim(inst, M, seed, reps):
    _W["inst"] = inst
    _W["Tm"] = [sample_times(inst, M, seed, r) for r in range(reps)]


def _sim_chunk(allocs):
    t0 = time.perf_counter()
    v = np.mean([th_rb(_W["inst"], Tm, allocs) for Tm in _W["Tm"]], axis=0)
    return v, time.perf_counter() - t0


class SimEval:
    def __init__(self, inst, M, seed, reps=1, workers=46):
        self.workers = workers
        self.pool = Pool(workers, initializer=_init_sim, initargs=(inst, M, seed, reps))
        self.core_s = 0.0
        self.n = 0

    def __call__(self, A):
        A = np.asarray(A, np.int64)
        chunks = np.array_split(A, min(len(A), self.workers * 2))
        out = self.pool.map(_sim_chunk, chunks)
        self.core_s += sum(o[1] for o in out)
        self.n += len(A)
        return np.concatenate([o[0] for o in out])

    def close(self):
        self.pool.close()
        self.pool.join()


def _ddx_one(task):
    r, p, tb, a, solver = task
    t0 = time.perf_counter()
    d = X.ddx(r, p, a, solver=solver)
    return d["E"] * tb, bool(d["conv"]), time.perf_counter() - t0


class DDXEval:
    """solver: blocco a due macchine della DDX ("chiusa", default dal 04/12/2026, o "numerica", quella delle corse
    del paper fino al 04/12/2026)."""
    def __init__(self, inst, workers=46, solver="chiusa"):
        self.inst, self.cache, self.solver = inst, {}, solver
        X.ddx([.2, .2, .2], [.05, .1, .1], [5, 2], solver=solver)     # compila prima che il pool si divida
        self.pool = Pool(workers)
        self.core_s, self.n_nonconv = 0.0, 0

    def __call__(self, A):
        keys = [tuple(map(int, a)) for a in A]
        todo = list(dict.fromkeys(k for k in keys if k not in self.cache))
        i = self.inst
        for k, v in zip(todo, self.pool.map(_ddx_one, [(i["r"], i["p"], i["t_b"], list(k), self.solver) for k in todo],
                                            chunksize=4)):
            self.cache[k] = v
            self.core_s += v[2]
            self.n_nonconv += not v[1]
        return np.array([self.cache[k][0] for k in keys])

    def close(self):
        self.pool.close()
        self.pool.join()
