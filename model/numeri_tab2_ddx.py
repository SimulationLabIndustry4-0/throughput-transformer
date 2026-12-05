"""Righe DDX della Tab. 2 e frasi della Sez. 5.4 (Transformer: media dei MAPE dei due semi) per il modello finale (v6c),
piu' i casi pubblicati 4-6 (Adwan).
Legge le uscite di scripts/evaluate.sh grids. Uso: python model/numeri_tab2_ddx.py -> results/v6c/numeri_tab2_ddx.txt"""
import json
import os
import numpy as np, pandas as pd
L = []
def carica(g, ver):
    d = pd.read_csv(f"results/{g}/casi.csv")
    for s in (0, 1):
        P = json.load(open(f"results/{g}/pred_{ver}_M_alibi_360k_s{s}_bbs.json"))["pred"]
        d[f"p{s}"] = d.cid.astype(str).map(P).astype(float)
    d["a0"], d["a1"] = [100 * np.abs(d[f"p{s}"] / d.th_bbs - 1) for s in (0, 1)]
    d["M"] = (d.a0 + d.a1) / 2
    d["ens"] = 100 * np.abs((d.p0 + d.p1) / 2 / d.th_bbs - 1)
    d["segno"] = 100 * ((d.p0 + d.p1) / 2 / d.th_bbs - 1)
    d["ddx"] = 100 * np.abs(d.th_ddx / d.th_bbs - 1)
    try:
        mf = pd.read_json(f"results/{g}/mfm.jsonl", lines=True).drop_duplicates("cid", keep="last")
        d = d.merge(mf[["cid", "th_mfm"]], on="cid", how="left"); d["mfm"] = 100 * np.abs(d.th_mfm / d.th_bbs - 1)
    except Exception:
        d["mfm"] = np.nan
    return d
for ver in ("v6c",):
    if not os.path.exists(f"results/guasti2/pred_{ver}_M_alibi_360k_s0_bbs.json"):
        continue
    L.append(f"===== {ver}")
    d = carica("guasti", ver); lat = d[d.het < 2]; tre = d[d.het == 2]
    L.append("reticolo per k:  " + "  ".join(f"k{k} {g.M.mean():.3f}" for k, g in lat.groupby("k")))
    L.append(f"reticolo spread (het 1, n {int((lat.het == 1).sum())}) {lat[lat.het == 1].M.mean():.3f}   tutte {lat.M.mean():.3f}   segno medio ens {lat.segno.mean():+.3f}")
    L.append(f"griglia a tre macchine (n {len(tre)}) {tre.M.mean():.3f}  DDX {tre.ddx.mean():.3f}")
    d = carica("guasti2", ver)
    d["kc"] = pd.cut(d.k, [2, 5, 10, 20, 40, 60, 80], labels=["3-5", "6-10", "11-20", "21-40", "41-60", "61-80"])
    L.append("casuale per K:  " + "  ".join(f"{k} {g.M.mean():.3f} (n {len(g)})" for k, g in d.groupby("kc", observed=True)))
    L.append(f"casuale spread (n {int((d.het == 1).sum())}) {d[d.het == 1].M.mean():.3f}  tutte {d.M.mean():.3f} (semi {d.a0.mean():.3f}/{d.a1.mean():.3f}, ens {d.ens.mean():.3f}, segno {d.segno.mean():+.3f})")
    L.append(f"  DDX {d.ddx.mean():.2f}  MFM {d.mfm.mean():.2f}  rapporto MFM/Transformer {d.mfm.mean() / d.M.mean():.1f}  ens meglio di DDX su {100 * np.mean(d.ens < d.ddx):.1f}% delle linee")
    n0 = d[d.N0 <= 3]
    L.append(f"  N0 2-3 (n {len(n0)}): Transformer {n0.M.mean():.3f}  DDX {n0.ddx.mean():.2f}")
    L.append(f"  per N0: " + "  ".join(f"{a}-{b}: {d[(d.N0 >= a) & (d.N0 < b)].M.mean():.3f}" for a, b in [(2, 3), (3, 5), (5, 10), (10, 31)]))
    C = json.load(open("results/benchmark_lett/casi.json"))
    P = [json.load(open(f"results/benchmark_lett/pred_{ver}_M_alibi_360k_s{s}_bbs.json"))["pred"] for s in (0, 1)]
    errs = []
    for i, c in enumerate(C):
        if i < 3: continue
        tb = 1 + max(np.array(c["p"]) / np.array(c["r"]))
        ex = [0.899285, 0.753900, 0.793689][i - 3] * tb   # catena esatta (results/revisione), non i valori pubblicati
        pr = np.mean([P[s][str(c["cid"])] if str(c["cid"]) in P[s] else P[s][str(i)] for s in (0, 1)])
        errs.append(100 * (pr / ex - 1))
    L.append(f"  casi pubblicati 4-6, ensemble contro la catena esatta (DDX: " + " ".join(f"{100 * (c['th_ddx'] / ([0.899285, 0.753900, 0.793689][i - 3] * (1 + max(np.array(c['p']) / np.array(c['r'])))) - 1):+.3f}" for i, c in enumerate(C) if i >= 3) + "): " + " ".join(f"{e:+.3f}%" for e in errs) + f"  max |.| {max(abs(e) for e in errs):.3f}%")
txt = "\n".join(L); os.makedirs("results/v6c", exist_ok=True); open("results/v6c/numeri_tab2_ddx.txt", "w").write(txt + "\n"); print(txt)
