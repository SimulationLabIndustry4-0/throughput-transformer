"""Metadati piccoli delle righe di test di un .npz (per le analisi): idx, ruolo, K, modo, W, y, ci_rel, line_id,
transfer, base, perm, control, W0. Righe: ruoli test* e grid_test (stessa selezione e colonne di results/v6c/righe_test.csv.gz).
Uso: python model/estrai_righe.py data/v6c/v6c.npz results/v6c/righe_test.csv.gz"""
import sys
import numpy as np
import pandas as pd
D = np.load(sys.argv[1], allow_pickle=True)
COLS = ["role", "K", "mode", "W", "y", "ci_rel", "line_id", "transfer", "base", "perm", "control", "W0"]
role = D["role"].astype(str)
sel = np.flatnonzero(np.char.startswith(role, "test") | (role == "grid_test"))
d = {"idx": sel}
for c in COLS:
    a = D[c]
    if c == "transfer" and len(a) != len(role):      # transfer salvato per linea: si riporta ai campioni
        a = a[D["line_idx"]] if len(D["line_idx"]) == len(role) else np.zeros(len(role), int)
    d[c] = a[sel]
d = pd.DataFrame(d)
d.to_csv(sys.argv[2], index=False)
print(len(d), "righe, ruoli", sorted(d.role.unique()))
