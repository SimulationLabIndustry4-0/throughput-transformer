"""Decomposizione BAS con il secondo momento del tempo d'arrivo come nell'articolo AOR 2013 (baseline_bas.A2_AOR = True,
p^{nf,f} condizionata) sulle STESSE linee della corsa originale (indici di results/v4/baseline_bas.npz, ruoli
test_short, test_iid, test_long). Lavora a fette per parallelizzare su piu' nodi.
Uso:
  python model/bas_aor_dataset.py run --shard i --nshard n --workers 30   -> results/v4/bas_aor/shard_i.npz
  python model/bas_aor_dataset.py merge                                    -> results/v4/baseline_bas_aor.json/.npz
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_bas as B  # noqa: E402

ROLES = ("test_short", "test_iid", "test_long")
OUT = "results/v4/bas_aor"


def init():
    B.A2_AOR = True
    B.PNFF_COND = True


def one(args):
    i, t, scv, b = args
    t0 = time.perf_counter()
    try:
        th, it = B.tandem_th(t, scv, b)
        return i, th * t.max(), time.perf_counter() - t0, it
    except Exception as e:  # noqa: BLE001
        print("errore", i, e, flush=True)
        return i, np.nan, time.perf_counter() - t0, -1


def load():
    D = np.load("data/v4/v4.npz")
    old = np.load("results/v4/baseline_bas.npz")
    role = D["role"]
    idx = np.array([j for j in old["idx"].tolist() if role[j] in ROLES])
    return D, old, idx


def run(a):
    D, old, idx = load()
    ls, lk, li, tm = D["line_start"], D["line_K"], D["line_idx"], D["t_mean"]
    feat = list(D["feat_st"])
    tok = D["tok"]
    lk_i = np.array([lk[li[j]] for j in idx])
    order = idx[np.argsort(-lk_i, kind="stable")]           # linee lunghe prima, poi a giro sulle fette
    mine = order[a.shard::a.nshard]
    tasks = []
    for i in mine:
        s0, k = ls[li[i]], lk[li[i]]
        scv = np.expm1(tok[s0:s0 + k, feat.index("log1p_scv")].astype(np.float64))
        bd = np.rint(np.expm1(tok[s0:s0 + k - 1, feat.index("log1p_b_down")].astype(np.float64))).astype(int)
        assert not (tok[s0:s0 + k - 1, feat.index("unl_down")] > 0.5).any()
        tasks.append((int(i), tm[s0:s0 + k].astype(np.float64), scv, bd))
    with Pool(a.workers, initializer=init) as pool:
        out = pool.map(one, tasks, chunksize=1)
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/shard_{a.shard}.npz", idx=np.array([o[0] for o in out]), pred=np.array([o[1] for o in out]),
             t=np.array([o[2] for o in out]), it=np.array([o[3] for o in out]))


def merge(a):
    D, old, idx = load()
    y, role = D["y"], D["role"]
    parts = [np.load(f"{OUT}/shard_{s}.npz") for s in range(a.nshard)]
    pi = np.concatenate([p["idx"] for p in parts])
    pp = np.concatenate([p["pred"] for p in parts])
    pt = np.concatenate([p["t"] for p in parts])
    pit = np.concatenate([p["it"] for p in parts])
    assert sorted(pi.tolist()) == sorted(idx.tolist()), "linee diverse dalla corsa originale"
    oldp = dict(zip(old["idx"].tolist(), old["pred"].tolist()))
    res = {}
    for r in ROLES:
        m = role[pi] == r
        ok = m & np.isfinite(pp)
        ape = 100 * np.abs(pp[ok] / y[pi[ok]] - 1)
        ape_old = 100 * np.abs(np.array([oldp[j] for j in pi[m]]) / y[pi[m]] - 1)
        res[r] = {"n": int(ok.sum()), "falliti": int((m & ~np.isfinite(pp)).sum()), "MAPE_%": float(ape.mean()),
                  "p95_%": float(np.quantile(ape, .95)), "MAPE_codice_2010_%": float(ape_old.mean()),
                  "s_per_linea_medi": float(pt[m].mean()), "a_400_iterazioni": int((pit[m] >= 400).sum())}
        print(r, json.dumps(res[r]))
    json.dump(res, open("results/v4/baseline_bas_aor.json", "w"), indent=1)
    np.savez("results/v4/baseline_bas_aor.npz", idx=pi, pred=pp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "merge"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=8)
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else merge(a)
