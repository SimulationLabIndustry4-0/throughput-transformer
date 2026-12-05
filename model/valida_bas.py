"""Validazione della decomposizione (model/baseline_bas.py) sulla griglia di 800 casi di Bierbooms et al. (2010), sez. 7.

Griglia del paper: N in {4, 8, 16, 24, 32} stazioni, SCV in {0.5, 1, 2, 3, 5}, buffer uguali in {0, 1, 3, 5}, medie 1;
tre squilibri (stazioni 'pari': media 1 -> 1,2; SCV +0,5; buffer 'pari' +2) in tutte le 8 combinazioni = 800 casi.
Come nel paper, sia la decomposizione sia la simulazione usano Erlang_{k-1,k} / H2 con i due momenti dati.
Simulazione: sim/maxplus.py (BAS, warm-up 720 h, finestra 33.336 h, medie 10 min), 3 repliche.
Uscita: results/baseline_bas_validazione.csv e .txt (errore medio % sul TH per categoria, accanto ai valori del paper).
Uso: python model/valida_bas.py --workers 46
"""
import argparse
import itertools
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim"))
import baseline_bas as B  # noqa: E402
from maxplus import UNLIMITED, simulate  # noqa: E402

MEAN = 10.0
PAPER = {  # errore medio % sul TH (tabelle 1-4 del paper)
    "buffer": {"0": 1.41, "1": 3.99, "3": 3.32, "5": 2.23, "0,2": 1.56, "1,3": 3.36, "3,5": 2.71, "5,7": 1.88},
    "scv": {"0.5": 0.77, "1": 1.22, "2": 1.85, "3": 2.90, "5": 5.58, "0.5,1": 0.88, "1,1.5": 1.22, "2,2.5": 2.00,
            "3,3.5": 3.19, "5,5.5": 5.96},
    "media": {"1": 2.65, "1,1.2": 2.46},
    "N": {"4": 2.26, "8": 2.68, "16": 2.68, "24": 2.55, "32": 2.61},
    "tutti": 2.56}


def sample_ph(mean, scv, n, rng):
    if abs(scv - 1) < 1e-9:
        return rng.exponential(mean, n)
    if scv < 1:
        k = max(2, int(np.ceil(1 / scv - 1e-12)))
        p = (k * scv - np.sqrt(k * (1 + scv) - k * k * scv)) / (1 + scv)
        mu = (k - p) / mean
        shape = np.where(rng.random(n) < p, k - 1, k)
        return rng.gamma(shape, 1 / mu)
    p = 0.5 * (1 + np.sqrt((scv - 1) / (scv + 1)))
    m1, m2 = mean / (2 * p), mean / (2 * (1 - p))
    return np.where(rng.random(n) < p, rng.exponential(m1, n), rng.exponential(m2, n))


def cases():
    out = []
    for N, c, b, im, ic, ib in itertools.product([4, 8, 16, 24, 32], [0.5, 1, 2, 3, 5], [0, 1, 3, 5],
                                                 [0, 1], [0, 1], [0, 1]):
        means = [MEAN * (1.2 if (im and j % 2 == 1) else 1.0) for j in range(N)]
        scvs = [c + (0.5 if (ic and j % 2 == 1) else 0.0) for j in range(N)]
        buf = [b + (2 if (ib and j % 2 == 1) else 0) for j in range(N - 1)]
        out.append(dict(N=N, scv=c, b=b, im=im, ic=ic, ib=ib, means=means, scvs=scvs, buf=buf))
    return out


def run(case):
    t0 = time.perf_counter()
    means, scvs, buf = case["means"], case["scvs"], case["buf"]
    th_dec, it = B.tandem_th(means, scvs, buf, scv_min=0.05)
    t_dec = time.perf_counter() - t0
    bsim = np.array(buf + [UNLIMITED], np.int64)
    ths = []
    for rep in range(3):
        rng = np.random.default_rng(np.random.SeedSequence([20261119, rep, case["N"], int(10 * case["scv"]), case["b"],
                                                            case["im"], case["ic"], case["ib"]]))

        def fn(n, rng=rng):
            return np.column_stack([sample_ph(m, c, n, rng) for m, c in zip(means, scvs)])
        ths.append(simulate(fn, max(means), bsim, [0])[0][0] / 60.0)   # job/min
    th_sim = float(np.mean(ths))
    r = {k: case[k] for k in ("N", "scv", "b", "im", "ic", "ib")}
    r.update(th_sim=th_sim, th_sim_sd=float(np.std(ths, ddof=1)), th_dec=th_dec, iterazioni=it, t_dec_s=t_dec,
             err_pct=100 * abs(th_dec / th_sim - 1), t_s=time.perf_counter() - t0)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cs = cases()
    if a.limit:
        cs = cs[::len(cs) // a.limit][:a.limit]
    with Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(run, cs))
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/baseline_bas_validazione.csv", index=False)
    lines = [f"Decomposizione Bierbooms-Adan-van Vuuren (nostra implementazione) contro il nostro simulatore, {len(df)} casi",
             f"errore medio sul TH: {df.err_pct.mean():.2f}%  (paper: {PAPER['tutti']}%)  max {df.err_pct.max():.2f}%  "
             f"tempo medio decomposizione {df.t_dec_s.mean():.2f} s"]
    df["cat_buffer"] = [f"{b}" if not ib else f"{b},{b + 2}" for b, ib in zip(df.b, df.ib)]
    df["cat_scv"] = [f"{c:g}" if not ic else f"{c:g},{c + 0.5:g}" for c, ic in zip(df.scv, df.ic)]
    df["cat_media"] = np.where(df.im == 1, "1,1.2", "1")
    df["cat_N"] = df.N.astype(str)
    for cat, key in (("cat_buffer", "buffer"), ("cat_scv", "scv"), ("cat_media", "media"), ("cat_N", "N")):
        lines.append(f"\nper {key}:  categoria  nostro  paper")
        for k, g in df.groupby(cat):
            lines.append(f"   {k:8s} {g.err_pct.mean():6.2f}  {PAPER[key].get(k, float('nan')):6.2f}   (n={len(g)})")
    txt = "\n".join(lines)
    print(txt)
    open("results/baseline_bas_validazione.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
