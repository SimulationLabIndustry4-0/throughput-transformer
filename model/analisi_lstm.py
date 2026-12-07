"""Ablazione ricorrente: LSTM bidirezionale contro Transformer e altre ablazioni, dati v4, 240k passi."""
import json, os
from analisi_v3b import FAMILY_NOTE, POOLED_FAMILY, role_mape

runs = {"Transformer (2 semi)": ["M_alibi_240k_s0", "M_alibi_240k_s1"], "BiLSTM (2 semi)": ["lstm_240k_s0", "lstm_240k_s1"],
        "senza posizione": ["M_none_240k_s0"], "senza attenzione": ["deepsets_240k_s0"], "MLP riassuntiva": ["mlp_summary"]}
sets = ["test_short", "test_iid", "test_long", "test_xlong", "test_xxlong", POOLED_FAMILY, "test_family", "grid_test"]
def get(r, s, g):
    m = json.load(open(f"results/v4/{r}/metrics.json"))
    return role_mape(m, s, g)
print(FAMILY_NOTE)
print("MAPE % (media dei semi). Colonne: " + ", ".join(sets))
for g in ["tutti", "conwip", "bas", "conwip_bas"]:
    print(f"\n[{g}]")
    for k, rs in runs.items():
        rs = [r for r in rs if os.path.exists(f"results/v4/{r}/metrics.json")]
        vals = []
        for s in sets:
            v = [get(r, s, g) for r in rs]; v = [x for x in v if x is not None]
            vals.append(f"{sum(v)/len(v):7.3f}" if v else "      -")
        print(f"{k:22s}" + " ".join(vals))
for r in ["M_alibi_240k_s0", "lstm_240k_s0"]:
    m = json.load(open(f"results/v4/{r}/metrics.json")); print(r, "parametri", m["n_params"], "tempo h %.2f" % (m["train_time_s"] / 3600))
