"""Simulazione delle allocazioni con numeri casuali comuni (numba).

th_alloc(): una passata max-plus con memoria circolare, TH in pezzi per unita' di tempo sui pezzi dopo il warm-up
(primo 10%), con le stesse equazioni di sim/guasti.py bbs_departures (BBS) e sim/maxplus.py departures (BAS).
sample_times(): matrice (M, k) dei tempi di una replica; il flusso di numeri casuali dipende solo da (seme, replica,
stazione), quindi tutte le allocazioni di una replica vedono gli STESSI tempi.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "sim")]
from famiglie import sample  # noqa: E402


@njit(cache=True)
def th_alloc(Tm, cap, bbs, burn=0.1):
    """Tm (M, k) tempi; cap (k-1,) int64: N_i (bbs) o b_i (bas). TH = pezzi / tempo dopo il warm-up."""
    M, k = Tm.shape
    R = 2
    for i in range(k - 1):
        if cap[i] + 2 > R:
            R = cap[i] + 2
    ring = np.zeros((R, k))
    a = int(M * burn)
    t_a = 0.0
    last = 0.0
    for m in range(M):
        r = m % R
        rp = (m - 1) % R
        prev = 0.0
        for i in range(k):
            s = prev
            if m > 0 and ring[rp, i] > s:
                s = ring[rp, i]
            if bbs and i < k - 1:
                j = m - cap[i]
                if j >= 0 and ring[j % R, i + 1] > s:
                    s = ring[j % R, i + 1]
            d = s + Tm[m, i]
            if (not bbs) and i < k - 1:
                j = m - cap[i] - 1
                if j >= 0 and ring[j % R, i + 1] > d:
                    d = ring[j % R, i + 1]
            ring[r, i] = d
            prev = d
        if m == a:
            t_a = prev
        last = prev
    return (M - 1 - a) / (last - t_a)


@njit(cache=True)
def th_many(Tm, caps, bbs):
    out = np.empty(caps.shape[0])
    for j in range(caps.shape[0]):
        out[j] = th_alloc(Tm, caps[j], bbs)
    return out


def sample_times(inst, M, seed, rep):
    """Tempi di una replica. transfer: in cicli; bas: in minuti. Un figlio di SeedSequence per stazione."""
    ch = np.random.SeedSequence([seed, rep]).spawn(inst["k"])
    if inst["kind"] == "transfer":
        cols = []
        for pi, ri, c in zip(inst["p"], inst["r"], ch):
            g = np.random.default_rng(c)
            cols.append(1.0 + (g.random(M) < pi) * g.geometric(ri, M))
        return np.column_stack(cols)
    return np.column_stack([sample(s, M, np.random.default_rng(c)) for s, c in zip(inst["stations"], ch)])


def th_rb(inst, Tm, allocs):
    """TH / r_b per ciascuna allocazione (righe di allocs) sulla stessa matrice di tempi."""
    caps = np.ascontiguousarray(np.asarray(allocs, np.int64).reshape(-1, inst["k"] - 1))
    return th_many(Tm, caps, inst["kind"] == "transfer") * inst["t_b"]
