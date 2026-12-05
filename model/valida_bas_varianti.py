"""Varianti della decomposizione BAS sulla griglia di 800 casi di Bierbooms et al. (AOR 2013, Tab. 2-5 = rapporto 2010).
Riusa il TH simulato di results/baseline_bas_validazione.csv (stessa griglia, stesso simulatore) e rifa' solo la
decomposizione con le opzioni scelte:
  --a2 scv|aor     secondo momento del tempo d'arrivo A: SCV della rappresentazione (rapporto 2010, codice attuale)
                   oppure E[A^2] dalla eq. (3) dell'articolo AOR con E[A] di Little
  --pnff cond|unc  p^{nf,f} condizionata (codice attuale) o incondizionata (formula del testo)
Uscita: results/revisione/bas_varianti/<a2>_<pnff>.csv e .txt (errore medio % sul TH per lunghezza e categoria,
accanto ai valori pubblicati).
Uso: python model/valida_bas_varianti.py --a2 aor --pnff cond --workers 46
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_bas as B  # noqa: E402
from valida_bas import MEAN, PAPER  # noqa: E402

OPT = {}


def init(a2, pnff):
    B.A2_AOR = a2 == "aor"
    B.PNFF_COND = pnff == "cond"


def run(r):
    N, c, b, im, ic, ib = int(r["N"]), r["scv"], int(r["b"]), int(r["im"]), int(r["ic"]), int(r["ib"])
    means = [MEAN * (1.2 if (im and j % 2 == 1) else 1.0) for j in range(N)]
    scvs = [c + (0.5 if (ic and j % 2 == 1) else 0.0) for j in range(N)]
    buf = [b + (2 if (ib and j % 2 == 1) else 0) for j in range(N - 1)]
    t0 = time.perf_counter()
    try:
        th, it = B.tandem_th(means, scvs, buf, scv_min=0.05)
    except Exception as e:  # noqa: BLE001
        print("errore", r, e, flush=True)
        th, it = np.nan, -1
    out = dict(r)
    out.update(th_var=th, it_var=it, t_var_s=time.perf_counter() - t0, err_var=100 * abs(th / r["th_sim"] - 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a2", choices=["scv", "aor"], required=True)
    ap.add_argument("--pnff", choices=["cond", "unc"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    base = pd.read_csv("results/baseline_bas_validazione.csv")
    rows = base[["N", "scv", "b", "im", "ic", "ib", "th_sim", "th_dec", "err_pct"]].to_dict("records")
    rows.sort(key=lambda r: -r["N"])                      # le linee lunghe prima
    if a.limit:
        rows = rows[::max(1, len(rows) // a.limit)][:a.limit]
    with Pool(a.workers, initializer=init, initargs=(a.a2, a.pnff)) as pool:
        out = list(pool.imap_unordered(run, rows))
    df = pd.DataFrame(out)
    d = "results/revisione/bas_varianti"
    os.makedirs(d, exist_ok=True)
    name = f"{a.a2}_{a.pnff}"
    df.to_csv(f"{d}/{name}.csv", index=False)
    df["cat_buffer"] = [f"{b}" if not ib else f"{b},{b + 2}" for b, ib in zip(df.b, df.ib)]
    df["cat_scv"] = [f"{c:g}" if not ic else f"{c:g},{c + 0.5:g}" for c, ic in zip(df.scv, df.ic)]
    df["cat_media"] = np.where(df.im == 1, "1,1.2", "1")
    df["cat_N"] = df.N.astype(str)
    lines = [f"Variante a2={a.a2} pnff={a.pnff}: {len(df)} casi, errore medio sul TH {df.err_var.mean():.2f}% "
             f"(codice attuale {df.err_pct.mean():.2f}%, pubblicato {PAPER['tutti']}%), max {df.err_var.max():.2f}%, "
             f"non riusciti {int(df.th_var.isna().sum())}, iterazioni max {int(df.it_var.max())}, "
             f"casi a 400 iterazioni {int((df.it_var >= 400).sum())}, tempo medio {df.t_var_s.mean():.1f} s"]
    for cat, key in (("cat_N", "N"), ("cat_buffer", "buffer"), ("cat_scv", "scv"), ("cat_media", "media")):
        lines.append(f"\nper {key}:  categoria  variante  attuale  pubblicato")
        for k, g in sorted(df.groupby(cat), key=lambda kv: (len(kv[0]), kv[0])):
            lines.append(f"   {k:8s} {g.err_var.mean():7.2f}  {g.err_pct.mean():7.2f}  {PAPER[key].get(k, float('nan')):7.2f}"
                         f"   (n={len(g)})")
    txt = "\n".join(lines)
    print(txt)
    open(f"{d}/{name}.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
