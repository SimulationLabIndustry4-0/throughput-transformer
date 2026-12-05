"""Quante linee e quanti campioni ci sono nel training del modello finale (righe con ruolo train o grid_train di v6c.npz,
come in model/train_v3.py). Una linea = una coppia (split, line_id) = un valore di line_idx; una linea CONWIP generata
compare con due o tre livelli di card (piu' campioni).
Uso: python model/conta_train.py [data/v6c/v6c.npz] -> results/v6c/conta_train.txt"""
import sys

import numpy as np

f = sys.argv[1] if len(sys.argv) > 1 else "data/v6c/v6c.npz"
Z = np.load(f)
role, li = Z["role"], Z["line_idx"]
L = []
for nome, m in [("train + grid_train (paper)", (role == "train") | (role == "grid_train")),
                ("solo train", role == "train"), ("solo grid_train", role == "grid_train"), ("val", role == "val")]:
    L.append(f"{nome:28s} campioni {int(m.sum()):9d}  linee {len(np.unique(li[m])):9d}")
txt = "\n".join([f"{f}"] + L)
open("results/v6c/conta_train.txt", "w").write(txt + "\n")
print(txt)
