"""Test locale (CPU) dell'ablazione del token di train_v3.py (--token full|moments|q8): dati sintetici con la stessa
struttura di v4.npz, poche iterazioni, controllo delle colonne tenute, della dimensione d'ingresso, del salvataggio e
della rivalutazione con --eval-only. Uso: python model/test_token.py"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_v3 import token_columns  # noqa: E402

FEAT_ST = [f"log1p_q{k:02d}" for k in range(16)] + [
    "t_rel", "log1p_scv", "log1p_b_up", "unl_up", "log1p_b_down", "unl_down", "rel_pos", "is_first", "is_last"]
# 1) colonne
assert token_columns(FEAT_ST, "full") == list(range(25))
mo = [FEAT_ST[i] for i in token_columns(FEAT_ST, "moments")]
assert mo == FEAT_ST[16:] and "t_rel" in mo and "log1p_scv" in mo, mo
q8 = [FEAT_ST[i] for i in token_columns(FEAT_ST, "q8")]
assert q8 == [f"log1p_q{k:02d}" for k in range(1, 16, 2)] + FEAT_ST[16:], q8
print("colonne ok: full 25, moments", len(mo), "q8", len(q8))

# 2) dati sintetici e mini training
rng = np.random.default_rng(0)
n_lines = 300
K = rng.integers(2, 12, n_lines)
line_start = np.concatenate([[0], np.cumsum(K)[:-1]])
tok = rng.normal(size=(K.sum(), 25)).astype(np.float32)
# il target dipende SOLO dai quantili: moments deve perdere informazione, full no
yl = 0.5 + 0.1 * np.tanh(np.array([tok[s:s + k, :16].mean() for s, k in zip(line_start, K)]))
roles = np.where(np.arange(n_lines) < 200, "train", np.where(np.arange(n_lines) < 250, "val", "test_iid"))
D = dict(y=yl.astype(np.float32), role=roles, mode=np.array(["conwip"] * n_lines), W=np.ones(n_lines),
         line_id=np.arange(n_lines), ci_rel=np.full(n_lines, 1e-3), tok=tok, feat_st=np.array(FEAT_ST),
         line_start=line_start, line_K=K, line_idx=np.arange(n_lines), G=rng.normal(size=(n_lines, 8)).astype(np.float32))
tmp = tempfile.mkdtemp()
np.savez(os.path.join(tmp, "d.npz"), **D)
for t in ("full", "moments", "q8"):
    out = os.path.join(tmp, t)
    cmd = [sys.executable, os.path.join(HERE, "train_v3.py"), "--data", os.path.join(tmp, "d.npz"), "--out", out,
           "--steps", "60", "--eval-every", "30", "--bs", "64", "--d", "32", "--heads", "4", "--layers", "2", "--token", t]
    subprocess.run(cmd, check=True, capture_output=True)
    m = json.load(open(os.path.join(out, "metrics.json")))
    ck = torch.load(os.path.join(out, "model.pt"), map_location="cpu")
    nin = ck["state"]["inp.weight"].shape[1] if "inp.weight" in ck["state"] else None
    w_in = [v.shape for k, v in ck["state"].items() if v.ndim == 2][0]
    assert len(m["token_feat"]) == {"full": 25, "moments": 9, "q8": 17}[t]
    assert ck["args"]["token"] == t and len(ck["norm"]["tok_cols"]) == len(m["token_feat"])
    # rivalutazione: deve ricostruire le stesse colonne dal checkpoint
    out2 = out + "_eval"
    subprocess.run(cmd[:5] + [out2, "--eval-only", os.path.join(out, "model.pt")], check=True, capture_output=True)
    m2 = json.load(open(os.path.join(out2, "metrics.json")))
    assert m2["token_feat"] == m["token_feat"]
    # --eval-only normalizza con media e deviazione salvate nel checkpoint (float32): scarti relativi ~1e-8
    assert abs(m2["test_iid"]["tutti"]["MAPE_%"] / m["test_iid"]["tutti"]["MAPE_%"] - 1) < 1e-6
    print(f"{t:8s} colonne {len(m['token_feat']):2d}  primo peso 2D {tuple(w_in)}  parametri {m['n_params']:,}  "
          f"test_iid {m['test_iid']['tutti']['MAPE_%']:.3f}%  (eval-only uguale entro 1e-6)")
print("tutti i test superati")
