"""Pavimento del rumore sulle linee dei set di test generali con la famiglia esclusa (riga 'held-out family' di Tab. 1).
Uso: python model/floor_family.py (legge data/v4/v4.npz)."""
import json
import numpy as np

D = np.load("data/v4/v4.npz")
role, y, R, n = D["role"], D["y"], D["th_reps"], D["reps"]
roles = sorted(set(role.tolist()))
print("ruoli:", roles)
out = {}
fam = ["test_short_family", "test_iid_family", "test_long_family"]  # K 2-40, 20 rep (non test_family a 5 rep)
tot = np.zeros(len(role), bool)
for r in fam + ["test_short", "test_iid", "test_long"]:
    s = role == r
    if not s.any():
        continue
    se = np.nanstd(R[s], axis=1, ddof=1) / np.sqrt(n[s])
    out[r] = dict(n=int(s.sum()), reps=int(n[s].max()), floor_pct=float(100 * np.mean(np.sqrt(2 / np.pi) * se / y[s])))
    if r in fam:
        tot |= s
se = np.nanstd(R[tot], axis=1, ddof=1) / np.sqrt(n[tot])
out["family_all"] = dict(n=int(tot.sum()), floor_pct=float(100 * np.mean(np.sqrt(2 / np.pi) * se / y[tot])))
print(json.dumps(out, indent=1))
json.dump(out, open("results/revisione/floor_family.json", "w"), indent=1)
