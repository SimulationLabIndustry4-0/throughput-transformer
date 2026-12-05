"""Decomposizione BAS (model/baseline_bas.py) sulle righe 'bas' (W = 0, buffer finiti) dei set di test.
Uso: python model/baseline_bas_dataset.py data/v4/v4.npz results/v4/baseline_bas.json --workers 46
Al massimo --max-lines linee per ruolo (campione fisso, seme 0). Salva anche gli indici e le predizioni (.npz accanto al json).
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


def one(args):
    i, t, scv, b = args
    t0 = time.perf_counter()
    try:
        th, it = B.tandem_th(t, scv, b)
        return i, th * t.max(), time.perf_counter() - t0, it
    except Exception as e:  # noqa: BLE001
        print("errore", i, e, flush=True)
        return i, np.nan, time.perf_counter() - t0, -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-lines", type=int, default=1500)
    ap.add_argument("--roles", default="test_short,test_iid,test_long,test_bn,test_perm,test_family,val")
    a = ap.parse_args()
    D = np.load(a.npz)
    role, mode, y = D["role"], D["mode"], D["y"]
    ls, lk, li, tm = D["line_start"], D["line_K"], D["line_idx"], D["t_mean"]
    feat = list(D["feat_st"])
    tok = D["tok"]
    scv = np.expm1(tok[:, feat.index("log1p_scv")].astype(np.float64))
    bd = np.rint(np.expm1(tok[:, feat.index("log1p_b_down")].astype(np.float64))).astype(int)
    unl = tok[:, feat.index("unl_down")] > 0.5
    rng = np.random.default_rng(0)
    res, allidx, allpred = {}, [], []
    for r in a.roles.split(","):
        sel = np.flatnonzero((role == r) & (mode == "bas"))
        if len(sel) > a.max_lines:
            sel = np.sort(rng.choice(sel, a.max_lines, replace=False))
        tasks = []
        for i in sel:
            s0, k = ls[li[i]], lk[li[i]]
            assert not unl[s0:s0 + k - 1].any(), "buffer illimitato in una riga bas"
            tasks.append((int(i), tm[s0:s0 + k].astype(np.float64), scv[s0:s0 + k], bd[s0:s0 + k - 1]))
        t0 = time.time()
        with Pool(a.workers) as pool:
            out = pool.map(one, tasks, chunksize=1)
        idx = np.array([o[0] for o in out])
        pred = np.array([o[1] for o in out])
        ts = np.array([o[2] for o in out])
        ok = np.isfinite(pred)
        ape = 100 * np.abs(pred[ok] / y[idx[ok]] - 1)
        res[r] = {"n": int(ok.sum()), "falliti": int((~ok).sum()), "MAPE_%": float(ape.mean()),
                  "p95_%": float(np.quantile(ape, .95)), "s_per_linea_medi": float(ts.mean()),
                  "tempo_totale_s": time.time() - t0}
        print(r, json.dumps(res[r]), flush=True)
        allidx.append(idx)
        allpred.append(pred)
    json.dump(res, open(a.out, "w"), indent=1)
    np.savez(a.out.replace(".json", ".npz"), idx=np.concatenate(allidx), pred=np.concatenate(allpred))


if __name__ == "__main__":
    main()
