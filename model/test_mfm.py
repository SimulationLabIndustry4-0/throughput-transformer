"""Decomposizione a modi multipli (MFM, model/baseline_mfm.py) sulle linee gia' simulate: griglia a reticolo
(results/guasti), griglia casuale indipendente (results/guasti2), benchmark di letteratura (results/benchmark_lett).
Legge <cartella>/casi.json (verita' th_bbs, DDX, parametri), scrive <cartella>/mfm.jsonl (una riga per linea, scritta
appena pronta: il job si puo' riprendere) e <cartella>/riassunto_mfm.txt (MFM contro DDX e il Transformer, stessa normalizzazione TH/r_b).
Transformer: predizioni pred_<TH_FINAL>_*.json (variabile d'ambiente TH_FINAL, default v6c = modello finale).
Uso: python model/test_mfm.py results/guasti2 --workers 46
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import baseline_mfm as M  # noqa: E402


def run(c):
    t0 = time.perf_counter()
    r, p = np.array(c["r"]), np.array(c["p"])
    try:
        d = M.mfm(r, p, c["N"])
        err = ""
    except Exception as e:                      # noqa: BLE001  (la riga resta, con l'errore)
        d, err = dict(E=float("nan"), it=0, conv=False, clamps=0, max_states=0), repr(e)
    tb = float(np.max(1 + p / r))
    return dict(cid=c["cid"], k=c["k"], th_mfm=d["E"] * tb, mfm_it=d["it"], mfm_conv=bool(d["conv"]),
                mfm_clamps=d["clamps"], mfm_states=d["max_states"], t_mfm_s=time.perf_counter() - t0, err=err)


def summary(R):
    import pandas as pd
    cs = pd.DataFrame([{k: v for k, v in z.items() if k not in ("st", "r", "p", "N")} for z in json.load(open(f"{R}/casi.json"))])
    mf = pd.read_json(f"{R}/mfm.jsonl", lines=True).drop_duplicates("cid", keep="last")
    df = cs.merge(mf.drop(columns=["k"]), on="cid")
    fin = os.environ.get("TH_FINAL", "v6c")
    for f in sorted(glob.glob(f"{R}/pred_{fin}_*.json")):
        df[os.path.basename(f)[5:-5]] = df.cid.astype(str).map(json.load(open(f))["pred"])
    v6 = [c for c in df.columns if c.startswith(fin + "_")]
    if v6:
        df["transformer"] = df[v6].mean(axis=1)
    e = lambda s, c: 100 * np.mean(np.abs(s[c] / s.th_bbs - 1))  # noqa: E731
    b = lambda s, c: 100 * np.mean(s[c] / s.th_bbs - 1)          # noqa: E731
    cols = ["th_ddx", "th_mfm"] + (["transformer"] if v6 else [])
    out = [f"MFM (decomposizione a modi di guasto multipli, Tolio-Matta 1998, Tolio-Matta-Gershwin 2002) contro DDX e Transformer ({fin}) su {R}: {len(df)} linee di {len(cs)}; "
           f"non convergenti {int((~df.mfm_conv).sum())}, errori {int((df.err != '').sum())}",
           f"tempo MFM: medio {df.t_mfm_s.mean():.1f} s, mediano {df.t_mfm_s.median():.1f}, max {df.t_mfm_s.max():.0f}; "
           f"DDX medio {df.t_ddx_s.mean():.2f} s", "MAPE % (bias %) contro la simulazione BBS"]
    g = df[df.het < 2]
    if len(g):
        kc = pd.cut(g.k, [2, 5, 10, 20, 40, 60, 80], labels=["3-5", "6-10", "11-20", "21-40", "41-60", "61-80"])
        for name, s in [("tutte", g)] + [(f"het={h}", s) for h, s in g.groupby("het")] + \
                [(f"k {k}", s) for k, s in g.groupby(kc, observed=True)] + \
                [(f"k {k} het={h}", s) for (k, h), s in g.groupby([kc, g.het], observed=True)]:
            out.append(f"  {name:16s} n={len(s):3d}  " + "  ".join(f"{c[3:] if c.startswith('th_') else c} {e(s, c):.3f} ({b(s, c):+.2f})"
                                                              for c in cols)
                       + f"  MFM meglio di DDX {int((abs(s.th_mfm / s.th_bbs - 1) < abs(s.th_ddx / s.th_bbs - 1) - 1e-5).sum())}/{len(s)} (pari: {int((abs(s.th_mfm - s.th_ddx) <= 1e-5 * s.th_bbs).sum())})")
    f3 = df[df.het >= 2]
    for _, z in f3.iterrows():
        if z.het == 3:
            out.append(f"  benchmark {int(z.cid)} (k {int(z.k)}): sim {z.th_bbs:.4f}  DDX {100 * (z.th_ddx / z.th_bbs - 1):+.2f}%  "
                       f"MFM {100 * (z.th_mfm / z.th_bbs - 1):+.2f}%" + (f"  Transformer {100 * (z.transformer / z.th_bbs - 1):+.2f}%" if v6 else ""))
    if (f3.het == 2).any():
        s = f3[f3.het == 2]
        out.append(f"  esempio MIT (r uguali, {len(s)} punti): " + "  ".join(f"{c} {e(s, c):.3f}" for c in cols))
    txt = "\n".join(out)
    print(txt)
    open(f"{R}/riassunto_mfm.txt", "w").write(txt + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--solo-riassunto", action="store_true")
    a = ap.parse_args()
    if not a.solo_riassunto:
        cs = json.load(open(f"{a.dir}/casi.json"))
        out = f"{a.dir}/mfm.jsonl"
        done = set()
        if os.path.exists(out):
            done = {json.loads(x)["cid"] for x in open(out) if x.strip()}
        cs = [c for c in cs if c["cid"] not in done]
        if a.limit:
            cs = cs[::max(1, len(cs) // a.limit)][:a.limit]      # campione uniforme (prove)
        cs.sort(key=lambda c: -c["k"] * c["k"] * (np.mean(c["N"]) + 1))     # prima le linee piu' costose
        t0 = time.time()
        with Pool(a.workers) as pool, open(out, "a") as f:
            for i, z in enumerate(pool.imap_unordered(run, cs)):
                f.write(json.dumps(z) + "\n")
                f.flush()
                if i % 20 == 0:
                    print(f"{i + 1}/{len(cs)} linee, {time.time() - t0:.0f} s", flush=True)
    summary(a.dir)


if __name__ == "__main__":
    main()
