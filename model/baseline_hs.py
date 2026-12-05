"""Baseline analitica per CONWIP con tempi generali: MVA approssimata di Hopp & Spearman (Factory Physics).

Formule COPIATE dalla fonte (slide CONWIP di Hopp & Spearman, slide 19 "Mean-Value Analysis Formulas",
(c) Hopp & Spearman 1996, 2000):
    WIP_j(0) = 0, TH(0) = 0; per w = 1, 2, ...
    CT_j(w)  = t_e(j)^2 / 2 * [c_e^2(j) - 1] * TH(w-1) + [WIP_j(w-1) + 1] * t_e(j)
    CT(w)    = sum_j CT_j(w)
    TH(w)    = w / CT(w)
    WIP_j(w) = TH(w) * CT_j(w)
Con c_e^2 = 1 coincide con la MVA esatta esponenziale. Validazione: riproduce la tabella "Output of MVA" (slide 21).
Uso: python model/baseline_hs.py            -> validazione contro la slide
     python model/baseline_hs.py NPZ OUT.json -> MAPE % sulle righe CONWIP di ogni ruolo
"""
import json
import sys

import numpy as np


def hs_mva(te, ce2, W):
    """TH(w) per w = 1..W (stesse unita' di 1/te)."""
    te, ce2 = np.asarray(te, float), np.asarray(ce2, float)
    wip, th, out = np.zeros_like(te), 0.0, []
    for w in range(1, W + 1):
        ct = te ** 2 / 2 * (ce2 - 1) * th + (wip + 1) * te
        th = w / ct.sum()
        wip = th * ct
        out.append(th)
    return np.array(out)


def validate():
    te = [0.096, 0.096, 0.103, 0.097, 0.097]          # slide 20 (h)
    ce2 = [1.382, 1.382, 6.621, 2.517, 2.517]
    ref = [2.049, 2.928, 3.644, 4.185, 4.629, 5.000, 5.317, 5.592, 5.834, 6.049, 6.241, 6.414, 6.572, 6.715, 6.846]
    th = hs_mva(te, ce2, 15)
    err = np.abs(th / np.array(ref) - 1)
    print("w  TH slide  TH nostro")
    for w, (a, b) in enumerate(zip(ref, th), 1):
        print(f"{w:2d}  {a:7.3f}  {b:8.3f}")
    print(f"scarto relativo massimo {100 * err.max():.2f}% (input della slide arrotondati a 3 cifre)")
    return err.max()


def main(npz, out):
    D = np.load(npz)
    role, mode, y, W = D["role"], D["mode"], D["y"], D["W"]
    ls, lk, li, tm = D["line_start"], D["line_K"], D["line_idx"], D["t_mean"]
    scv = np.expm1(D["tok"][:, list(D["feat_st"]).index("log1p_scv")].astype(np.float64))
    res, rng = {}, np.random.default_rng(0)
    for r in np.unique(role):
        sel = np.flatnonzero((role == r) & (mode == "conwip"))
        if len(sel) == 0:
            continue
        if len(sel) > 30000:
            sel = np.sort(rng.choice(sel, 30000, replace=False))
        pred = np.empty(len(sel))
        for j, i in enumerate(sel):
            a, k = ls[li[i]], lk[li[i]]
            t = tm[a:a + k].astype(np.float64)
            pred[j] = hs_mva(t, scv[a:a + k], int(W[i]))[-1] * t.max()
        ape = 100 * np.abs(pred / y[sel] - 1)
        res[r] = {"n": int(len(sel)), "MAPE_%": float(ape.mean()), "p95_%": float(np.quantile(ape, .95))}
        print(f"{r:20s} n={len(sel):6d}  MVA Hopp-Spearman MAPE {ape.mean():7.3f}%  p95 {np.quantile(ape, .95):7.2f}%", flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        validate()
    else:
        main(sys.argv[1], sys.argv[2])
