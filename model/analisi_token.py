"""Ablazione del token: Transformer M con token senza quantili (moments) e con 8 quantili
su 16 (q8) contro M con il token completo, dati v4, 240k passi, 2 semi. Stesso formato di results/v4/ablazione_gnn.txt.
Uso: python model/analisi_token.py > results/v4/ablazione_token.txt
"""
import json
import os

import numpy as np

from analisi_v3b import FAMILY_NOTE, POOLED_FAMILY, role_mape

R = "results/v4"
runs = {"M token completo (2 semi)": ["M_alibi_240k_s0", "M_alibi_240k_s1"],
        "M q8: 8 quantili (2 semi)": ["tok_q8_240k_s0", "tok_q8_240k_s1"],
        "M moments: 0 quantili (2 semi)": ["tok_moments_240k_s0", "tok_moments_240k_s1"],
        "senza posizione": ["M_none_240k_s0"], "senza attenzione": ["deepsets_240k_s0"], "MLP riassuntiva": ["mlp_summary"]}
sets = ["test_short", "test_iid", "test_long", "test_xlong", "test_xxlong", POOLED_FAMILY, "test_family", "grid_test"]
KSETS = ["test_short", "test_iid", "test_long", "test_xlong", "test_xxlong"]
BANDS = [(2, 5), (5, 11), (11, 21), (21, 31), (31, 41), (41, 61), (61, 81), (81, 91), (91, 101)]
NEURALI = list(runs)[:3]


def ok(r):
    return os.path.exists(f"{R}/{r}/metrics.json")


def get(r, s, g):
    x = json.load(open(f"{R}/{r}/metrics.json"))
    return role_mape(x, s, g)


def fmt(v):
    return f"{sum(v) / len(v):7.3f}" if v else "      -"


print(FAMILY_NOTE)
print("MAPE % (media dei semi). Colonne: " + ", ".join(sets))
for g in ["tutti", "conwip", "bas", "conwip_bas"]:
    print(f"\n[{g}]")
    for k, rs in runs.items():
        rs = [r for r in rs if ok(r)]
        vals = []
        for s in sets:
            v = [get(r, s, g) for r in rs]
            vals.append(fmt([x for x in v if x is not None]))
        print(f"{k:32s}" + " ".join(vals))

print("\nPer seme, MAPE % test_iid / test_xxlong / test_family (5 repliche, tutti):")
for k in NEURALI:
    for r in runs[k]:
        if ok(r):
            print(f"  {r:22s} {get(r, 'test_iid', 'tutti'):7.3f} {get(r, 'test_xxlong', 'tutti'):7.3f} {get(r, 'test_family', 'tutti'):7.3f}")

D = np.load("data/v4/v4.npz")
y, K, mode = D["y"], D["K"], D["mode"]
print("\nErrore per fasce di K (MAPE %, media dei semi; insiemi test_short..test_xxlong uniti; training su K 2-40)")
for g in ["tutti", "conwip", "bas", "conwip_bas"]:
    print(f"\n[{g}]  " + " ".join(f"{f'{lo}-{hi - 1}':>7s}" for lo, hi in BANDS))
    for k in NEURALI:
        acc = {b: [] for b in BANDS}
        for r in runs[k]:
            if not os.path.exists(f"{R}/{r}/preds.npz"):
                continue
            P = np.load(f"{R}/{r}/preds.npz")
            idx = np.concatenate([P[f"{s}_idx"] for s in KSETS if f"{s}_pred" in P])
            pr = np.concatenate([P[f"{s}_pred"] for s in KSETS if f"{s}_pred" in P])
            ape = 100 * np.abs(pr / y[idx] - 1)
            for lo, hi in BANDS:
                sel = (K[idx] >= lo) & (K[idx] < hi) & ((mode[idx] == g) if g != "tutti" else True)
                if sel.sum():
                    acc[(lo, hi)].append(ape[sel].mean())
        print(f"{k:32s}" + " ".join(fmt(acc[b]) for b in BANDS))

# dove contano i quantili: errore per SCV massimo della linea e per famiglie (feature riassuntive SUM)
print("\nErrore per variabilita' della linea (test_iid + test_long, tutti i modi; MAPE %, media dei semi)")
fs = list(D["feat_sum"])
SUM = D["SUM"]
scv_max = SUM[:, fs.index("scv_max")]
BIN = [(0, 0.1), (0.1, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 1e9)]
print(f"{'':32s}" + " ".join(f"{f'scv {lo}-{hi}' if hi < 1e8 else f'scv>{lo}':>11s}" for lo, hi in BIN))
for k in NEURALI:
    acc = {b: [] for b in BIN}
    for r in runs[k]:
        if not os.path.exists(f"{R}/{r}/preds.npz"):
            continue
        P = np.load(f"{R}/{r}/preds.npz")
        idx = np.concatenate([P[f"{s}_idx"] for s in ("test_iid", "test_long")])
        pr = np.concatenate([P[f"{s}_pred"] for s in ("test_iid", "test_long")])
        ape = 100 * np.abs(pr / y[idx] - 1)
        for lo, hi in BIN:
            sel = (scv_max[idx] >= lo) & (scv_max[idx] < hi)
            if sel.sum():
                acc[(lo, hi)].append(ape[sel].mean())
    print(f"{k:32s}" + " ".join(f"{fmt(acc[b]):>11s}" for b in BIN))

print("\nParametri e tempo di training (seme 0 e 1):")
for k in NEURALI:
    for r in runs[k]:
        if ok(r):
            m = json.load(open(f"{R}/{r}/metrics.json"))
            h = m["history"]
            print(f"  {r:22s} parametri {m['n_params']:>10,}  colonne token {len(m.get('token_feat', [])) or 25:2d}  "
                  f"tempo h {m['train_time_s'] / 3600:5.2f}  {h[-1]['campioni_al_s']:>8,.0f} campioni/s  GPU {m['gpu_mem_max_GB']:.1f} GB")
