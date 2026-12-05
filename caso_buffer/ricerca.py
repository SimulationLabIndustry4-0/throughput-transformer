"""Ricerca locale a scambi per l'allocazione dei buffer (budget fisso), con un valutatore qualsiasi.

Mossa: spostare s unita' dal buffer i al buffer j (i != j), rispettando [lo, hi]. Salita piu' ripida: a ogni
iterazione si valutano TUTTE le mosse di passo s e si applica la migliore se migliora di piu' di tol; se nessuna
migliora si dimezza il passo (8, 4, 2, 1); ci si ferma quando nessuna mossa di passo 1 migliora.
Il valutatore f(allocs (n, K-1)) -> TH (n,) riceve tutte le mosse di un'iterazione in un solo lotto.
"""
from __future__ import annotations

import time

import numpy as np


def moves(a, s, lo, hi):
    n = len(a)
    I, J = np.where(~np.eye(n, dtype=bool))
    ok = (a[I] - s >= lo) & (a[J] + s <= hi)
    I, J = I[ok], J[ok]
    X = np.repeat(a[None], len(I), 0)
    X[np.arange(len(I)), I] -= s
    X[np.arange(len(I)), J] += s
    return X


def local_search(f, a0, lo, hi, steps=(8, 4, 2, 1), tol=0.0, max_it=5000, trace=None):
    a = np.asarray(a0, int).copy()
    fa = float(f(a[None])[0])
    n_eval, it = 1, 0
    t0 = time.perf_counter()
    for s in steps:
        while it < max_it:
            X = moves(a, s, lo, hi)
            if len(X) == 0:
                break
            v = np.asarray(f(X))
            n_eval += len(X)
            it += 1
            j = int(np.argmax(v))
            if v[j] > fa + tol:
                a, fa = X[j], float(v[j])
                if trace is not None:
                    trace.append((n_eval, time.perf_counter() - t0, fa))
            else:
                break
    return dict(alloc=a.tolist(), f=fa, n_eval=n_eval, it=it, t_s=time.perf_counter() - t0)


def neighbours(a, lo, hi, n, rng, s=1):
    """n vicini a uno scambio di passo s, estratti senza ripetizione."""
    X = moves(np.asarray(a, int), s, lo, hi)
    idx = rng.choice(len(X), size=min(n, len(X)), replace=False)
    return X[idx]
