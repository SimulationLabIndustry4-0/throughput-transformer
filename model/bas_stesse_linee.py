"""MAPE del modello finale (due semi; TH_VER, default v6c) sulle STESSE linee BAS su cui gira la decomposizione
(results/v4/baseline_bas.npz: indici nei campioni di data/v4/v4.npz, al piu' 1.000 linee per ruolo, seme 0).
Mappa v4 -> v6c per (ruolo, modo, line_id, W) e controlla che le etichette coincidano.
Uso: python model/bas_stesse_linee.py > results/revisione/bas_stesse_linee.txt"""
import json
import os
import sys
import numpy as np

VER = os.environ.get("TH_VER", "v6c")   # v6c (modello finale) o v6 (controllo sui primi tre gruppi)

BASE = sys.argv[1] if len(sys.argv) > 1 else "results/v4/baseline_bas"   # o results/v4/baseline_bas_aor

KEYS = ("role", "mode", "line_id", "W", "y", "K")
v4 = np.load("data/v4/v4.npz", allow_pickle=True)
v6 = np.load(f"data/{VER}/{VER}.npz", allow_pickle=True)
A = {k: v4[k] for k in KEYS}
B = {k: v6[k] for k in KEYS}
bas = np.load(BASE + ".npz")
dec = dict(zip(bas["idx"].tolist(), bas["pred"].tolist()))
RUNS = {"v6c": ["v6c_s0_eval", "v6c_s1_eval"]}.get(VER, ["M_alibi_360k_s0", "M_alibi_360k_s1"])   # scripts/evaluate.sh final
P = [np.load(f"results/{VER}/{r}/preds.npz") for r in RUNS]
orig = json.load(open(BASE + ".json"))
print("ruolo        n_dec  n_tutte  dec_MAPE  M_s0_stesse  M_s1_stesse  M_media_stesse  M_media_tutte  diff_y_max")
for r in ("test_short", "test_iid", "test_long"):
    i4 = np.array(sorted(j for j in dec if A["role"][j] == r))
    sel6 = np.flatnonzero((B["role"] == r) & (B["mode"] == "bas"))
    key6 = {(B["line_id"][j], int(B["W"][j])): j for j in sel6}
    i6 = np.array([key6[(A["line_id"][j], int(A["W"][j]))] for j in i4])
    dy = float(np.max(np.abs(A["y"][i4] - B["y"][i6])))
    assert (A["K"][i4] == B["K"][i6]).all()
    ape_dec = 100 * np.abs(np.array([dec[j] for j in i4]) / A["y"][i4] - 1)
    m_stesse, m_tutte = [], []
    for p in P:
        pos = {j: t for t, j in enumerate(p[f"{r}_idx"])}
        pr = p[f"{r}_pred"]
        m_stesse.append(100 * np.mean(np.abs(pr[[pos[j] for j in i6]] / B["y"][i6] - 1)))
        m_tutte.append(100 * np.mean(np.abs(pr[[pos[j] for j in sel6]] / B["y"][sel6] - 1)))
    print(f"{r:12s} {len(i4):5d} {len(sel6):8d} {ape_dec.mean():9.3f} {m_stesse[0]:12.4f} {m_stesse[1]:12.4f}"
          f" {np.mean(m_stesse):15.4f} {np.mean(m_tutte):14.4f} {dy:11.2e}")
    assert abs(ape_dec.mean() - orig[r]["MAPE_%"]) < 1e-6
