"""Buffer minimo per un TH obiettivo ("lean buffering") con la salita greedy classica, valutatore qualsiasi.

Si parte da N_i = lo per tutti i buffer; a ogni passo si valutano in un lotto le k-1 allocazioni con un posto in piu'
in un buffer (entro hi) e si applica la migliore. Il cammino e' una successione di allocazioni annidate, una per budget
B = sum N_i: il budget minimo per un obiettivo e' il primo passo in cui il valutatore lo raggiunge. Un cammino serve
tutti gli obiettivi. Si ferma quando il valutatore supera stop_at per `extra` passi o quando tutti i buffer sono a hi.
f(allocs (n, k-1)) -> TH in pezzi/ora.
"""
from __future__ import annotations

import time

import numpy as np


def greedy_path(f, k1, lo, hi, stop_at=np.inf, extra=0):
    a = np.full(k1, lo, int)
    v0 = float(f(a[None])[0])
    path, vals = [a.copy()], [v0]
    n_eval, over = 1, 0
    t0 = time.perf_counter()
    while True:
        J = np.flatnonzero(a < hi)
        if len(J) == 0:
            break
        X = np.repeat(a[None], len(J), 0)
        X[np.arange(len(J)), J] += 1
        v = np.asarray(f(X), float)
        n_eval += len(J)
        j = int(np.argmax(v))
        a = X[j]
        path.append(a.copy())
        vals.append(float(v[j]))
        if v[j] >= stop_at:
            over += 1
            if over > extra:
                break
    return dict(path=np.array(path).tolist(), vals=vals, n_eval=n_eval, t_s=time.perf_counter() - t0)


def first_reach(vals, target):
    """Indice del primo passo con valore >= target (None se mai)."""
    idx = np.flatnonzero(np.asarray(vals) >= target)
    return int(idx[0]) if len(idx) else None
