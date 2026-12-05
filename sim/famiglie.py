"""Famiglie di distribuzioni v2, parametrizzate per (media, SCV). Tempi in minuti.

Variabilita' espressa come SCV (= CV^2; per la gamma SCV = 1/alfa,
convenzione del paper Applied Sciences 2023), niente "near_det" uniforme (avrebbe fatto trapelare
l'uniforme, tenuta fuori dal training come test fuori distribuzione, CAIE 2025), con erlang e
deterministica esatta.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special

TRAIN_FAMILIES = ["gamma", "erlang", "exponential", "lognormal", "weibull", "deterministic",
                  "bimodal", "empirical"]
FAILURE_FAMILY = "failure"   # v5: macchina inaffidabile, T = c (1 + Bernoulli(p) Geom(r)) (modello DDX)
OOD_FAMILIES = ["uniform"]
N_QUANTILES = 16
Q_LEVELS = (np.arange(N_QUANTILES) + 0.5) / N_QUANTILES


def _weibull_shape_for_scv(scv):
    cv = math.sqrt(scv)

    def cv_of(k):
        g1 = special.gamma(1 + 1 / k)
        return math.sqrt(max(special.gamma(1 + 2 / k) / g1 ** 2 - 1, 0.0))
    lo, hi = 0.2, 80.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if cv_of(mid) > cv else (lo, mid)
    return math.sqrt(lo * hi)


def loguniform(rng, a, b):
    return float(math.exp(rng.uniform(math.log(a), math.log(b))))


def random_station(rng, fam, mean):
    """Parametri casuali per una stazione della famiglia `fam` con media `mean` (min)."""
    st = {"family": fam, "mean": float(mean)}
    if fam == "gamma":
        st["scv"] = 1 / loguniform(rng, 0.4, 50.0)        # alfa 0,4-50 (alta e bassa variabilita')
    elif fam == "erlang":
        st["k"] = int(rng.integers(2, 11))
        st["scv"] = 1 / st["k"]
    elif fam == "exponential":
        st["scv"] = 1.0
    elif fam == "lognormal":
        st["scv"] = loguniform(rng, 0.02, 2.5)
    elif fam == "weibull":
        st["scv"] = loguniform(rng, 0.02, 2.5)
        st["shape"] = _weibull_shape_for_scv(st["scv"])
    elif fam == "deterministic":
        st["scv"] = 0.0
    elif fam == "bimodal":
        w = float(rng.uniform(0.05, 0.5))
        ratio = float(rng.uniform(2.0, 6.0))
        scv_c = float(rng.uniform(0.01, 0.2))
        m1 = 1.0 / (1 - w + w * ratio)
        mu, ws = np.array([m1, m1 * ratio]), np.array([1 - w, w])
        st.update(w=w, ratio=ratio, scv_c=scv_c, scv=float(np.sum(ws * mu ** 2 * (1 + scv_c)) - 1.0))
    elif fam == "empirical":
        k = int(rng.integers(3, 9))
        vals = rng.gamma(2.0, 1.0, size=k)
        probs = rng.dirichlet(np.ones(k))
        vals = vals / np.sum(probs * vals)
        st.update(vals=vals.tolist(), probs=probs.tolist(), scv=float(np.sum(probs * vals ** 2) - 1.0))
    elif fam == "failure":
        while True:                                        # efficienza isolata r/(r+p) >= 0,6
            r = loguniform(rng, 0.01, 0.5)
            pf = loguniform(rng, 0.002, 0.2)
            if r / (r + pf) >= 0.6:
                break
        m = 1 + pf / r
        m2 = (1 - pf) + pf * (1 + 2 / r + (2 - r) / r ** 2)
        st.update(p=pf, r=r, scv=float(m2 / m ** 2 - 1))
    elif fam == "uniform":
        cv = float(rng.uniform(0.03, 0.55))                # range della CAIE 2025
        st["scv"] = cv ** 2
    else:
        raise ValueError(fam)
    return st


def sample(st, size, rng):
    """`size` tempi (>= 0) con media st['mean']."""
    fam, mu, scv = st["family"], st["mean"], st["scv"]
    if fam in ("gamma", "erlang"):
        a = 1 / scv
        x = rng.gamma(a, 1 / a, size)
    elif fam == "exponential":
        x = rng.exponential(1.0, size)
    elif fam == "lognormal":
        s2 = math.log1p(scv)
        x = rng.lognormal(-s2 / 2, math.sqrt(s2), size)
    elif fam == "weibull":
        k = st["shape"]
        x = rng.weibull(k, size) / special.gamma(1 + 1 / k)
    elif fam == "deterministic":
        x = np.ones(size)
    elif fam == "bimodal":
        w, ratio, scv_c = st["w"], st["ratio"], st["scv_c"]
        m1 = 1.0 / (1 - w + w * ratio)
        slow = rng.random(size) < w
        a = 1 / scv_c
        x = rng.gamma(a, 1 / a, size) * np.where(slow, m1 * ratio, m1)
    elif fam == "empirical":
        x = rng.choice(np.asarray(st["vals"]), size=size, p=np.asarray(st["probs"]))
    elif fam == "failure":
        pf, r = st["p"], st["r"]
        x = (1.0 + (rng.random(size) < pf) * rng.geometric(r, size)) / (1 + pf / r)
    elif fam == "uniform":
        h = math.sqrt(3 * scv)
        x = rng.uniform(1 - h, 1 + h, size)
    else:
        raise ValueError(fam)
    return x * mu


def quantile_features(st, rng, n=100_000):
    """Quantili della distribuzione divisi per la media, da campione indipendente."""
    if st["family"] == "deterministic":
        return np.ones(N_QUANTILES)
    return np.quantile(sample(st, n, rng) / st["mean"], Q_LEVELS)
