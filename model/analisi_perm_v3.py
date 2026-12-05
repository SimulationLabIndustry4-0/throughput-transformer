"""Quanto conta l'ordine delle stazioni? Analisi appaiata sul set test_perm.

Per ogni linea base e W, confronta ciascuna permutazione p con l'ordine originale (p=0) replica per replica
(stessi numeri casuali): d_r = TH_p,r - TH_0,r, media e IC t 95%. Riporta per tipo di linea:
  - quota di confronti con IC che esclude 0 (sui controlli esponenziali CONWIP deve stare attorno al 5%:
    forma prodotto, l'ordine non conta; molto di piu' vorrebbe dire un errore nel simulatore);
  - |differenza| media e massima in % del TH;
  - se si passano predizioni (preds.npz di train_v3), quanto il modello riproduce le differenze vere.
Uso: python model/analisi_perm_v3.py data/v3/v3.npz [results/v3/RUN/preds.npz ...]
"""
import json
import sys

import numpy as np
from scipy import stats


def main(npz, pred_files, which="test_perm"):
    D = np.load(npz)
    role = D["role"]
    sel = np.flatnonzero(role == which)
    base, perm, W, ctrl, mode = D["base"][sel], D["perm"][sel], D["W"][sel], D["control"][sel], D["mode"][sel]
    reps, R, y = D["th_reps"][sel], D["reps"][sel], D["y"][sel]
    preds = {}
    for f in pred_files:
        P = np.load(f)
        idx = P[f"{which}_idx"]
        assert np.array_equal(idx, sel), f"{f}: indici {which} diversi"
        preds[f] = P[f"{which}_pred"]
    key0 = {(b, w): i for i, (b, w, p) in enumerate(zip(base, W, perm)) if p == 0}
    groups = {"controllo esp. CONWIP": (ctrl == 1), "CONWIP": (ctrl == 0) & (mode == "conwip"),
              "BAS": mode == "bas", "CONWIP+BAS": mode == "conwip_bas"}
    out = {}
    for name, gm in groups.items():
        sig, rel, rel_true, rel_pred, pidx = [], [], [], {f: [] for f in preds}, []
        for i in np.flatnonzero(gm & (perm > 0)):
            j = key0.get((base[i], W[i]))
            if j is None:
                continue
            n = int(R[i])
            d = reps[i, :n] - reps[j, :n]
            m, s = d.mean(), d.std(ddof=1)
            h = stats.t.ppf(.975, n - 1) * s / np.sqrt(n)
            sig.append(abs(m) > h)
            pidx.append(int(perm[i]))
            rel.append(100 * abs(m) / y[j])
            rel_true.append(100 * (y[i] - y[j]) / y[j])
            for f, p in preds.items():
                rel_pred[f].append(100 * (p[i] - p[j]) / p[j])
        if not sig:
            continue
        rel, rt, pidx = np.array(rel), np.array(rel_true), np.array(pidx)
        r = {"confronti": len(sig), "quota_IC_esclude_0": float(np.mean(sig)),
             "diff_media_%": float(rel.mean()), "diff_p95_%": float(np.quantile(rel, .95)), "diff_max_%": float(rel.max())}
        # differenza media CON SEGNO per indice di permutazione (in test_bn = posizione del collo di bottiglia)
        r["diff_con_segno_per_perm_%"] = {int(k): float(rt[pidx == k].mean()) for k in np.unique(pidx)}
        for f, rp in rel_pred.items():
            rp = np.array(rp)
            r[f"modello {f}"] = {"corr_differenze": float(np.corrcoef(rt, rp)[0, 1]) if rt.std() > 0 and rp.std() > 0 else None,
                                 "errore_medio_differenza_pp": float(np.abs(rp - rt).mean()),
                                 "diff_stimata_media_%": float(np.abs(rp).mean())}
        out[name] = r
        print(f"{name:22s} confronti {r['confronti']:5d} | IC esclude 0: {100 * r['quota_IC_esclude_0']:5.1f}% | "
              f"|diff| media {r['diff_media_%']:.3f}%  p95 {r['diff_p95_%']:.2f}%  max {r['diff_max_%']:.2f}%")
        print("    diff. con segno per permutazione: " + "  ".join(f"{k}:{v:+.3f}%" for k, v in r["diff_con_segno_per_perm_%"].items()))
        for f in preds:
            m_ = r[f"modello {f}"]
            print(f"    {f}: corr {m_['corr_differenze']}, errore sulla differenza {m_['errore_medio_differenza_pp']:.3f} pp, "
                  f"|diff| stimata {m_['diff_stimata_media_%']:.3f}%")
    return out


if __name__ == "__main__":
    res = main(sys.argv[1], sys.argv[2:])
    json.dump(res, open("results/v3/analisi_perm.json" if len(sys.argv) > 2 else "/dev/null", "w"), indent=1)
