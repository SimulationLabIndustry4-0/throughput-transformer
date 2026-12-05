"""Numeri della Tab. 1 (colonna M) e delle frasi della Sez. 5.2 per il modello finale (v6c). Legge le uscite di scripts/evaluate.sh final.
Uso: python model/numeri_tab1.py  -> results/v6c/numeri_tab1.txt"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
L = []
SETS = [("2-4", ["test_short"]), ("5-20", ["test_iid"]), ("21-40", ["test_long"]), ("41-80", ["test_xlong"]),
        ("81-100", ["test_xxlong"]), ("famiglia esclusa 2-40", ["test_short_family", "test_iid_family", "test_long_family"]),
        ("griglia 2023", ["grid_test"]), ("misto BBS 2-40", ["test5"]), ("misto transfer 2-80", ["test6"]), ("test6c", ["test6c"])]
R = {}
VERS = []
for ver in ("v6c",):
    os.environ["TH_FINAL"] = ver
    import dati_comuni as dc; importlib.reload(dc)
    if all(f.exists() for f in dc.v6_sources()):
        VERS.append(ver)
for ver in VERS:
    os.environ["TH_FINAL"] = ver
    import dati_comuni as dc; importlib.reload(dc)
    for name, roles in SETS:
        d = dc.v6_rows(roles)
        R[(ver, name)] = d
        L.append(f"{ver:4s} {name:24s} n {len(d):6d} floor {d.floor.mean():.3f}  M {(d.ape_s0.mean() + d.ape_s1.mean()) / 2:.3f}"
                 f"  (semi {d.ape_s0.mean():.3f}/{d.ape_s1.mean():.3f})  segno {100 * np.mean([(d.pred_s0 / d.y - 1).mean(), (d.pred_s1 / d.y - 1).mean()]):+.3f}"
                 f"  ens {100 * np.abs((d.pred_s0 + d.pred_s1) / 2 / d.y - 1).mean():.3f}")
    L.append("")
for ver in VERS:
    d = R[(ver, "5-20")]
    L.append(f"{ver}: 5-20, quantile 95% di |errore| (per seme, media) {np.mean([np.percentile(d.ape_s0, 95), np.percentile(d.ape_s1, 95)]):.3f}%")
    mx, sh = [], []
    for name, _ in SETS:
        if (ver, name) not in R: continue
        d = R[(ver, name)]
        p = np.concatenate([d.pred_s0, d.pred_s1])
        sh.append((np.mean(d.pred_s0 > 1) * 100, np.mean(d.pred_s1 > 1) * 100, name)); mx.append(p.max())
    L.append(f"{ver}: quota di previsioni > 1 per insieme e seme, massimo {max(max(a, b) for a, b, _ in sh):.2f}% ; previsione massima {max(mx):.5f}")
    # per regime e K sui generali 2-40
    g = pd.concat([R[(ver, n)] for n in ("2-4", "5-20", "21-40")])
    g["Kc"] = pd.cut(g.K, [1, 4, 10, 20, 30, 40])
    t = g.groupby(["mode", "Kc"], observed=True).agg(n=("y", "size"), m0=("ape_s0", "mean"), m1=("ape_s1", "mean"), fl=("floor", "mean"))
    t["M"] = (t.m0 + t.m1) / 2; t["rap"] = t.M / t.fl
    L.append(f"{ver}: generali per regime e K\n" + t[["n", "M", "fl", "rap"]].round(3).to_string())
    for n in ("2-4", "5-20", "21-40"):
        d = R[(ver, n)]; L.append(f"  {n}: rapporto M/floor {((d.ape_s0.mean() + d.ape_s1.mean()) / 2) / d.floor.mean():.2f}")
    for n in ("misto BBS 2-40", "misto transfer 2-80"):
        d = R[(ver, n)]; L.append(f"  {n}: rapporto M/floor {((d.ape_s0.mean() + d.ape_s1.mean()) / 2) / d.floor.mean():.2f}")
    L.append("")
txt = "\n".join(L); os.makedirs("results/v6c", exist_ok=True); open("results/v6c/numeri_tab1.txt", "w").write(txt + "\n"); print(txt)
