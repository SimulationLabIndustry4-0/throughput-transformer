"""Linee con macchine inaffidabili (modello DDX): verita' da simulazione, DDX, e token per il Transformer.

Per ogni caso (k macchine, r_i, p_i, capacita' N_i del modello di Buzacott/Gershwin):
- th_bbs: TH simulato della linea DDX vera (max-plus BBS, equivalente esatto del modello a tempo discreto, sim/guasti.py);
- th_bas: TH simulato con BAS e b_i = N_i - 2 sugli STESSI tempi (cio' che il Transformer, addestrato su BAS, rappresenta);
- th_ddx: algoritmo DDX (model/baseline_ddx.py);
- token v3 della linea (quantili di T/E[T], t_rel, SCV, buffer b = N-2, posizione) per model/predici.py.
TH normalizzato come nel progetto: TH / r_b, r_b = 1 / max_i E[T_i], E[T_i] = 1 + p_i / r_i.
Uso: python model/test_guasti.py --workers 46 --out results/guasti
"""
import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sim")]
import baseline_ddx as X  # noqa: E402
from famiglie import Q_LEVELS  # noqa: E402
from guasti import bbs_departures, failure_times, th_from_departures  # noqa: E402
from maxplus import UNLIMITED, departures  # noqa: E402

M_PARTS = 2_000_000
SEED = 20261119            # griglia a reticolo (v5); 20261120 per la griglia casuale (v6)
REPS = 3


def t_moments(p, r):
    m = 1 + p / r
    m2 = (1 - p) + p * (1 + 2 / r + (2 - r) / r ** 2)     # E[(1+G)^2] = 1 + 2/r + (2-r)/r^2
    return m, (m2 - m * m) / (m * m)


def cases():
    out = []
    for k, r0, e0, N0, het in itertools.product([3, 5, 10, 20, 40], [0.02, 0.05, 0.1, 0.2], [0.8, 0.9, 0.95],
                                                [2, 3, 5, 10, 20], [0, 1]):
        cid = len(out)
        rng = np.random.default_rng([20261119, 31, cid])
        if het:
            r = np.clip(r0 * np.exp(rng.uniform(np.log(0.5), np.log(2.0), k)), 0.005, 0.9)
            e = np.clip(e0 + rng.uniform(-0.05, 0.04, k), 0.6, 0.99)
            N = np.maximum(2, np.round(N0 * np.exp(rng.uniform(np.log(0.5), np.log(2.0), k - 1)))).astype(int)
        else:
            r, e, N = np.full(k, r0), np.full(k, e0), np.full(k - 1, N0)
        p = r * (1 - e) / e
        out.append(dict(cid=cid, k=k, r0=r0, e0=e0, N0=N0, het=het, r=r.tolist(), p=p.tolist(), N=N.tolist()))
    # esempio delle dispense MIT (3 macchine, r = 0,2, p1 = 0,05, N1 = N2 = 5): curve E(p3) per vari p2
    for p2, p3 in itertools.product([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65], np.round(np.arange(0.05, 0.71, 0.05), 2)):
        out.append(dict(cid=len(out), k=3, r0=0.2, e0=np.nan, N0=5, het=2, r=[0.2] * 3, p=[0.05, p2, float(p3)], N=[5, 5]))
    return out


# Casi di riferimento della letteratura (Adwan et al. 2026, Tab. 1-2: Tan 2003, Colledani et al. 2008, Gershwin 1987).
# ref = valore pubblicato (casi 4-6: TH esatto per ciclo di Gershwin; casi 1-3: altre unità, solo per la tabella).
BENCH = [
    dict(p=[0.067, 0.029, 0.039, 0.043, 0.09], r=[0.72, 0.23, 0.44, 0.102, 0.33], N=[4, 8, 7, 7], ref=505.52, ref_tipo="Tan esatto"),
    dict(p=[0.01, 0.012, 0.014, 0.016], r=[0.10, 0.12, 0.08, 0.14], N=[4, 4, 4], ref=282.34, ref_tipo="Tan esatto"),
    dict(p=[0.05, 0.037, 0.002, 0.12], r=[0.24, 0.066, 0.019, 0.78], N=[4, 5, 4], ref=394.81, ref_tipo="Tan esatto"),
    dict(p=[0.002] * 3, r=[0.05] * 3, N=[5, 5], ref=0.899, ref_tipo="Gershwin esatto"),
    dict(p=[0.01, 0.013, 0.007], r=[0.07, 0.10, 0.05], N=[10, 10], ref=0.754, ref_tipo="Gershwin esatto"),
    dict(p=[0.01] * 3, r=[0.09] * 3, N=[4, 15], ref=0.797, ref_tipo="Gershwin esatto"),
]


def cases_bench():
    return [dict(cid=i, k=len(c["p"]), r0=np.nan, e0=np.nan, N0=np.nan, het=3, r=c["r"], p=c["p"], N=c["N"],
                 ref=c["ref"], ref_tipo=c["ref_tipo"]) for i, c in enumerate(BENCH)]


def cases_random(n=500):
    """Griglia DDX indipendente (v6, 20/11): parametri continui e k fuori dal reticolo {3,5,10,20,40}, semi nuovi.
    k 3-80 (61-80 oltre il training v6), omogenee e eterogenee, r0 0,01-0,4, e0 0,75-0,97, N0 2-30."""
    out = []
    for cid in range(n):
        rng = np.random.default_rng([20261120, 41, cid])
        k = int(rng.integers(3, 81))
        r0 = float(np.exp(rng.uniform(np.log(0.01), np.log(0.4))))
        e0 = float(rng.uniform(0.75, 0.97))
        N0 = int(round(np.exp(rng.uniform(np.log(2), np.log(30)))))
        het = int(rng.random() < 0.5)
        if het:
            r = np.clip(r0 * np.exp(rng.uniform(np.log(0.5), np.log(2.0), k)), 0.005, 0.9)
            e = np.clip(e0 + rng.uniform(-0.05, 0.04, k), 0.6, 0.99)
            N = np.maximum(2, np.round(N0 * np.exp(rng.uniform(np.log(0.5), np.log(2.0), k - 1)))).astype(int)
        else:
            r, e, N = np.full(k, r0), np.full(k, e0), np.full(k - 1, N0)
        p = r * (1 - e) / e
        out.append(dict(cid=cid, k=k, r0=r0, e0=e0, N0=N0, het=het, r=r.tolist(), p=p.tolist(), N=N.tolist()))
    return out


def run(c):
    t0 = time.perf_counter()
    r, p, N = np.array(c["r"]), np.array(c["p"]), np.array(c["N"], np.int64)
    k = len(r)
    m, scv = t_moments(p, r)
    tb = m.max()
    bbs, bas = [], []
    for rep in range(REPS):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 32, c["cid"], rep]))
        Tm = failure_times(p, r, M_PARTS, rng)
        bbs.append(th_from_departures(bbs_departures(Tm, N)) * tb)
        bas.append(th_from_departures(departures(Tm, np.append(N - 2, UNLIMITED).astype(np.int64), 0)) * tb)
    t_sim = time.perf_counter() - t0
    t1 = time.perf_counter()
    d = X.ddx(r, p, N)
    t_ddx = time.perf_counter() - t1
    rq = np.random.default_rng([SEED, 33, c["cid"]])
    q = np.array([np.quantile(failure_times([pi], [ri], 100_000, rq)[:, 0] / mi, Q_LEVELS)
                  for pi, ri, mi in zip(p, r, m)])
    b = (N - 2).tolist()
    out = {kk: c[kk] for kk in ("cid", "k", "r0", "e0", "N0", "het", "ref", "ref_tipo") if kk in c}
    out.update(th_bbs=float(np.mean(bbs)), th_bbs_sd=float(np.std(bbs, ddof=1)), th_bas=float(np.mean(bas)),
               th_bas_sd=float(np.std(bas, ddof=1)), th_ddx=float(d["E"] * tb), ddx_it=d["it"], ddx_conv=d["conv"],
               ddx_clamps=d["clamps"], t_ddx_s=t_ddx, t_sim_s=t_sim, scv_max=float(scv.max()), b_max=int(max(b)),
               r=c["r"], p=c["p"], N=c["N"],
               st=dict(q=q.tolist(), t_rel=(m / tb).tolist(), scv=scv.tolist(), b=b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/guasti")
    ap.add_argument("--set", default="reticolo", choices=["reticolo", "casuale", "benchmark"])
    a = ap.parse_args()
    global SEED
    global REPS
    SEED = {"reticolo": 20261119, "casuale": 20261120, "benchmark": 20261121}[a.set]
    if a.set == "benchmark":
        REPS = 10
    cs = {"reticolo": cases, "casuale": cases_random, "benchmark": cases_bench}[a.set]()
    if a.limit:
        cs = cs[::max(1, len(cs) // a.limit)][:a.limit]
    failure_times([0.1], [0.1], 10, np.random.default_rng(0))
    bbs_departures(np.ones((10, 2)), np.array([2], np.int64))
    departures(np.ones((10, 2)), np.array([0, -1], np.int64), 0)
    t0 = time.time()
    with Pool(a.workers) as pool:
        rows = sorted(pool.imap_unordered(run, cs), key=lambda z: z["cid"])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "casi.json"), "w") as f:
        json.dump(rows, f)
    df = pd.DataFrame([{k: v for k, v in z.items() if k not in ("st", "r", "p", "N")} for z in rows])
    df["err_ddx_%"] = 100 * (df.th_ddx / df.th_bbs - 1)
    df["bias_bas_%"] = 100 * (df.th_bas / df.th_bbs - 1)
    df.to_csv(os.path.join(a.out, "casi.csv"), index=False)
    g = df[df.het < 2]
    print(f"{len(df)} casi in {time.time() - t0:.0f} s")
    print(f"DDX contro simulazione: |err| medio {g['err_ddx_%'].abs().mean():.2f}%  max {g['err_ddx_%'].abs().max():.2f}%  "
          f"(segno medio {g['err_ddx_%'].mean():+.2f}%)  non convergenti {int((~g.ddx_conv).sum())}  con clamp {int((g.ddx_clamps > 0).sum())}")
    print(f"BAS(N-2) contro BBS(N): medio {g['bias_bas_%'].mean():+.3f}%  min {g['bias_bas_%'].min():+.3f}%  "
          f"max {g['bias_bas_%'].max():+.3f}%")
    if a.set == "casuale":
        g = g.assign(k=pd.cut(g.k, [2, 5, 10, 20, 40, 60, 80]), r0=pd.cut(g.r0, [0, 0.02, 0.05, 0.1, 0.4]),
                     e0=pd.cut(g.e0, [0.7, 0.85, 0.9, 0.97]), N0=pd.cut(g.N0, [1, 3, 5, 10, 30]))
    for col in ("k", "r0", "e0", "N0", "het"):
        print(g.groupby(col, observed=True)[["err_ddx_%", "bias_bas_%"]].agg(lambda s: s.abs().mean()).round(3).to_string())
    f3 = df[df.het == 2]
    print(f"esempio dispense (3 macchine): |err| DDX medio {f3['err_ddx_%'].abs().mean():.2f}%  max {f3['err_ddx_%'].abs().max():.2f}%")
    print(f"rumore simulazione (sd/media) mediano: {100 * np.median(df.th_bbs_sd / df.th_bbs):.3f}%  "
          f"tempo DDX medio {df.t_ddx_s.mean():.2f} s (max {df.t_ddx_s.max():.1f})")


if __name__ == "__main__":
    main()
