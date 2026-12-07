"""Ablazione a grafo: GNN sulla catena senza/con nodo virtuale contro Transformer M, BiLSTM e altre ablazioni,
dati v4, 240k passi. Stesso formato di results/v4/ablazione_lstm.txt + errore per fasce di K (da preds.npz e v4.npz).
Uso: python model/analisi_gnn.py > results/v4/ablazione_gnn.txt
"""
import json
import os

import numpy as np

from analisi_v3b import FAMILY_NOTE, POOLED_FAMILY, role_mape

R = "results/v4"
runs = {"Transformer (2 semi)": ["M_alibi_240k_s0", "M_alibi_240k_s1"], "BiLSTM (2 semi)": ["lstm_240k_s0", "lstm_240k_s1"],
        "GNN catena (2 semi)": ["gnn_240k_s0", "gnn_240k_s1"], "GNN + nodo virt. (2 semi)": ["gnn_vn_240k_s0", "gnn_vn_240k_s1"],
        "senza posizione": ["M_none_240k_s0"], "senza attenzione": ["deepsets_240k_s0"], "MLP riassuntiva": ["mlp_summary"]}
sets = ["test_short", "test_iid", "test_long", "test_xlong", "test_xxlong", POOLED_FAMILY, "test_family", "grid_test"]
KSETS = ["test_short", "test_iid", "test_long", "test_xlong", "test_xxlong"]
BANDS = [(2, 5), (5, 11), (11, 21), (21, 31), (31, 41), (41, 61), (61, 81), (81, 91), (91, 101)]
NEURALI = list(runs)[:4]


def ok(r):
    return os.path.exists(f"{R}/{r}/metrics.json")


def get(r, s, g):
    m = json.load(open(f"{R}/{r}/metrics.json"))
    return role_mape(m, s, g)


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
        print(f"{k:26s}" + " ".join(vals))

print("\nPer seme, test_iid / test_xxlong (tutti):")
for k in NEURALI:
    for r in runs[k]:
        if ok(r):
            print(f"  {r:18s} {get(r, 'test_iid', 'tutti'):7.3f} {get(r, 'test_xxlong', 'tutti'):7.3f}")

print("\nErrore per fasce di K (MAPE %, media dei semi; insiemi test_short..test_xxlong uniti; training su K 2-40)")
D = np.load("data/v4/v4.npz")
y, K, mode = D["y"], D["K"], D["mode"]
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
        print(f"{k:26s}" + " ".join(fmt(acc[b]) for b in BANDS))

print("\nParametri e tempo di training (seme 0):")
for r in ["M_alibi_240k_s0", "lstm_240k_s0", "gnn_240k_s0", "gnn_vn_240k_s0"]:
    if ok(r):
        m = json.load(open(f"{R}/{r}/metrics.json"))
        h = m["history"]
        print(f"  {r:18s} parametri {m['n_params']:>10,}  tempo h {m['train_time_s'] / 3600:5.2f}  "
              f"{h[-1]['campioni_al_s']:>8,.0f} campioni/s  GPU {m['gpu_mem_max_GB']:.1f} GB")
