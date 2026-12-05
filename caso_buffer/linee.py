"""Istanze SINTETICHE del caso d'uso "allocazione dei buffer".

Due tipi di linea, entrambi dentro il range di training del modello finale:
- "transfer": linea di trasferimento con macchine inaffidabili (modello DDX/Gershwin), tempo base comune = 1 ciclo,
  T_i = 1 + Bernoulli(p_i) Geom(r_i); blocco prima della lavorazione (BBS), capacita' N_i dei buffer (pezzi in B_i
  contando quello in lavorazione a valle). Decisione: N_i in [2, 40], budget B = sum N_i. Il Transformer riceve N_i
  con il flag globale bbs = 1 (come in training, sim/gen_v3.py random_buffers5 e model/predici.py tokens(bbs=True));
  la DDX riceve gli stessi N_i.
- "bas": linea con una distribuzione diversa per stazione (famiglie di training, SCV <= 2,5 per le continue), blocco
  dopo la lavorazione (BAS), b_i = posti di attesa esclusa la macchina a valle, b_i in [0, 40], budget B = sum b_i.
  Nessun metodo analitico rapido (la decomposizione di Bierbooms costa ~80 s per linea).
Le istanze sono generate da un seme fisso dalla stessa distribuzione di sim/gen_v3.py (transfer_line, random_station).
Ogni istanza e' un dict JSON con i parametri e i token statici delle stazioni (q, t_rel, scv): i token dipendono
dall'allocazione solo nelle colonne dei buffer.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "sim")]
from famiglie import Q_LEVELS, TRAIN_FAMILIES, loguniform, quantile_features, random_station  # noqa: E402

SEED = 20261122
BOUNDS = {"transfer": (2, 40), "bas": (0, 40)}


def t_moments(p, r):
    m = 1 + p / r
    m2 = (1 - p) + p * (1 + 2 / r + (2 - r) / r ** 2)
    return m, (m2 - m * m) / (m * m)


def transfer_instance(name, k, r0, e0, B, key):
    rng = np.random.default_rng([SEED, 1, *key])
    r = np.clip(r0 * np.exp(rng.uniform(np.log(0.5), np.log(2.0), k)), 0.01, 0.5)
    e = np.clip(e0 + rng.uniform(-0.08, 0.05, k), 0.6, 0.99)
    p = r * (1 - e) / e
    m, scv = t_moments(p, r)
    tb = float(m.max())
    rq = np.random.default_rng([SEED, 2, *key])
    q = []
    for pi, ri, mi in zip(p, r, m):
        x = 1.0 + (rq.random(100_000) < pi) * rq.geometric(ri, 100_000)
        q.append(np.quantile(x / mi, Q_LEVELS).tolist())
    return dict(name=name, kind="transfer", k=k, B=int(B), lo=2, hi=40, r=r.tolist(), p=p.tolist(), t_b=tb,
                st=dict(q=q, t_rel=(m / tb).tolist(), scv=scv.tolist()), r0=r0, e0=e0, key=list(key))


def bas_instance(name, k, B, key, n_near=2):
    """Medie: collo di bottiglia unico (1,0), n_near stazioni vicine (0,9-0,97), le altre 0,6-0,9 di t_b."""
    rng = np.random.default_rng([SEED, 3, *key])
    t_b = float(rng.uniform(5, 50))
    rel = rng.uniform(0.6, 0.9, k)
    idx = rng.permutation(k)
    rel[idx[0]] = 1.0
    rel[idx[1:1 + n_near]] = rng.uniform(0.9, 0.97, n_near)
    pool = list(rng.choice(TRAIN_FAMILIES, size=4, replace=False))
    fams = [pool[int(rng.integers(len(pool)))] for _ in range(k)]
    stations = [random_station(rng, f, t_b * x) for f, x in zip(fams, rel)]
    rq = np.random.default_rng([SEED, 4, *key])
    q = [quantile_features(s, rq).tolist() for s in stations]
    means = np.array([s["mean"] for s in stations])
    return dict(name=name, kind="bas", k=k, B=int(B), lo=0, hi=40, stations=stations, t_b=float(means.max()),
                st=dict(q=q, t_rel=(means / means.max()).tolist(), scv=[s["scv"] for s in stations]), key=list(key))


def pilot_instances():
    return [
        transfer_instance("P-T25", 25, 0.05, 0.90, 10 * 24, (101,)),
        bas_instance("P-B20", 20, 5 * 19, (102,)),
        transfer_instance("P-T50", 50, 0.02, 0.92, 8 * 49, (103,)),
    ]


def uniform_alloc(inst):
    n, B = inst["k"] - 1, inst["B"]
    a = np.full(n, B // n)
    a[: B - a.sum()] += 1
    return a


def repair(a, inst, rng=None):
    """Porta un vettore reale/intero ai limiti [lo, hi] e alla somma B (resti piu' grandi, poi correzione)."""
    lo, hi, B = inst["lo"], inst["hi"], inst["B"]
    a = np.clip(np.asarray(a, float), lo, hi)
    x = np.floor(a).astype(int)
    rem = a - x
    d = B - x.sum()
    order = np.argsort(-rem)
    i = 0
    while d != 0:
        j = order[i % len(order)]
        if d > 0 and x[j] < hi:
            x[j] += 1
            d -= 1
        elif d < 0 and x[j] > lo:
            x[j] -= 1
            d += 1
        i += 1
    return x


def random_allocs(inst, n, rng):
    """Allocazioni casuali dello stesso budget: Dirichlet con concentrazione 0,3-100 (da molto sbilanciate a quasi
    uniformi), poi riparazione ai limiti."""
    k1, lo, B = inst["k"] - 1, inst["lo"], inst["B"]
    out = []
    for _ in range(n):
        c = loguniform(rng, 0.3, 100.0)
        w = rng.dirichlet(np.full(k1, c))
        out.append(repair(lo + w * (B - lo * k1), inst))
    return np.array(out)
