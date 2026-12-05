"""Linee con macchine inaffidabili (modello di Buzacott/Gershwin a tempi deterministici, base della DDX).

- slotted(): simulatore diretto a tempo discreto, stessa dinamica delle dispense MIT 2.852 (guasti legati al
  funzionamento, fame/blocco valutati sui livelli del ciclo precedente).
- failure_times(): T_i = 1 + Bernoulli(p_i) * Geom(r_i) (Geom su {1, 2, ...}): il tempo che una macchina dedica a un pezzo.
- bbs_departures(): max-plus con blocco PRIMA della lavorazione e capacita' N_i (pezzi in B_i, contando quello che M_{i+1}
  sta lavorando): D_i(m) = max(D_{i-1}(m), D_i(m-1), D_{i+1}(m-N_i)) + T_i(m).
slotted() e bbs_departures(failure_times()) hanno lo stesso TH (verifica in model/valida_ddx.py).
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def slotted(p, r, N, T, seed):
    """TH (pezzi per ciclo) su T cicli, primo 10% scartato. N: capacita' dei k-1 buffer."""
    np.random.seed(seed)
    k = len(p)
    n = np.zeros(k + 1, np.int64)
    a = np.ones(k, np.int64)
    prod = 0
    for t in range(T):
        nn = n.copy()
        for i in range(k):
            can = (n[i] > 0 if i > 0 else True) and (n[i + 1] < N[i] if i < k - 1 else True)
            work = False
            if a[i] == 1:
                if can:
                    if np.random.random() < p[i]:
                        a[i] = 0
                    else:
                        work = True
            elif np.random.random() < r[i]:
                a[i] = 1
                work = can
            if work:
                if i > 0:
                    nn[i] -= 1
                if i < k - 1:
                    nn[i + 1] += 1
                elif t > T // 10:
                    prod += 1
        n = nn
    return prod / (T - T // 10 - 1)


def failure_times(p, r, M, rng):
    """(M, k) tempi per pezzo in cicli: 1 + Bernoulli(p) * Geom(r)."""
    cols = [1.0 + (rng.random(M) < pi) * rng.geometric(ri, M) for pi, ri in zip(p, r)]
    return np.column_stack(cols)


@njit(cache=True)
def bbs_departures(Tm, N):
    M, k = Tm.shape
    D = np.zeros((M, k))
    for m in range(M):
        for i in range(k):
            s = D[m, i - 1] if i > 0 else 0.0
            if m > 0 and D[m - 1, i] > s:
                s = D[m - 1, i]
            if i < k - 1 and m - N[i] >= 0 and D[m - N[i], i + 1] > s:
                s = D[m - N[i], i + 1]
            D[m, i] = s + Tm[m, i]
    return D


def th_from_departures(D, burn=0.1):
    M = D.shape[0]
    a = int(M * burn)
    return (M - 1 - a) / (D[-1, -1] - D[a, -1])
