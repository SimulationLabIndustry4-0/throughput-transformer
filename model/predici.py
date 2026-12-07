"""Predizioni di un checkpoint (model.pt di train_v3) su linee descritte in JSON, con la normalizzazione del checkpoint.

Ingresso: results/guasti/casi.json (campo "st": q, t_rel, scv, b per stazione; modo BAS, W = 0).
Uscita: <out>/pred_<nome>.json con {cid: TH/r_b predetto} e il tempo di inferenza.
Uso: python model/predici.py results/v4/M_alibi_240k_s0/model.pt results/guasti/casi.json [nome]
Il nome dell'uscita si ricava dalle due cartelle del checkpoint (results/v6c/M_alibi_360k_s0 -> v6c_M_alibi_360k_s0);
per i pesi pubblicati in models/ va dato esplicito: python model/predici.py models/seed0.pt CASI.json v6c_M_alibi_360k_s0
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_v3 import LineTransformer  # noqa: E402


def tokens(st, n_gl=7, bbs=False):
    """Token v3 (stesso ordine di FEAT_ST in collect_v3) e feature globali (FEAT_GL) per una linea senza CONWIP.
    Linee DDX: BBS con capacita' N per i modelli addestrati anche in BBS, altrimenti BAS con b = N - 2.
    Le altre linee BAS forniscono direttamente i posti di attesa b."""
    q = np.log1p(np.asarray(st["q"]))
    K = len(st["t_rel"])
    if st.get("N") is None:
        buffers = st["b"]
    else:
        capacity = np.asarray(st["N"], float)
        buffers = capacity if bbs else capacity - 2
    b = np.append(buffers, -1.0)          # buffer a valle; ultima stazione mai bloccata
    bu = np.concatenate([[-1.0], b[:-1]])
    pos = np.arange(K)
    tok = np.column_stack([q, st["t_rel"], np.log1p(st["scv"]), np.log1p(np.clip(bu, 0, None)), bu < 0,
                           np.log1p(np.clip(b, 0, None)), b < 0, pos / max(K - 1, 1), pos == 0, pos == K - 1])
    W0 = float(np.sum(st["t_rel"]))
    g = [0.0, 0.0, 0.0, 0.0, np.log(K), W0 / K, 1.0] + ([float(bbs)] if n_gl == 8 else [])
    g = np.array(g)
    return tok.astype(np.float32), g.astype(np.float32)


def from_npz(npz, role="test_iid", n=300):
    """Ricostruisce linee BAS (W = 0) di un .npz v4 nel formato JSON, per verificare tokens() e la normalizzazione."""
    D = np.load(npz)
    sel = np.flatnonzero((D["role"] == role) & (D["mode"] == "bas"))[:n]
    rows = []
    for i in sel:
        li = D["line_idx"][i]
        t = D["tok"][D["line_start"][li]:D["line_start"][li] + D["line_K"][li]]
        b = np.where(t[:-1, 21] > 0.5, -1, np.round(np.expm1(t[:-1, 20]))).tolist()
        rows.append(dict(cid=int(i), y=float(D["y"][i]), tok=t,
                         st=dict(q=np.expm1(t[:, :16]).tolist(), t_rel=t[:, 16].tolist(), scv=np.expm1(t[:, 17]).tolist(), b=b)))
    return rows


def main():
    ck_path, data = sys.argv[1], sys.argv[2]
    if data.endswith(".npz"):                        # verifica: token ricostruiti identici e MAPE sul set v4
        rows = from_npz(data)
        err = max(float(np.abs(tokens(r["st"])[0] - r["tok"]).max()) for r in rows)
        print(f"verifica token: scarto massimo {err:.2e} su {len(rows)} linee")
        for r in rows:
            r.pop("tok")
        data = os.path.join(os.path.dirname(ck_path), "verifica_predici.json")
        json.dump(rows, open(data, "w"))
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    A, nm = ck["args"], ck["norm"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu, sd, gmu, gsd = (np.asarray(nm[k], np.float32) for k in ("tok_mu", "tok_sd", "g_mu", "g_sd"))
    model = LineTransformer(len(mu), len(gmu), A["pos"], A["d"], A["heads"], A["layers"], 0.0,
                            attn=A["model"] != "deepsets").to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    rows = json.load(open(data))
    trained_bbs = len(gmu) == 8 and gsd[7] > 1e-3
    for r in rows:
        if "N" in r:
            r["st"]["N"] = r["N"]
    use_bbs = [trained_bbs and r["st"].get("N") is not None for r in rows]
    toks, gs = zip(*(tokens(r["st"], len(gmu), flag) for r, flag in zip(rows, use_bbs)))
    if A["pos"] == "none":
        for t in toks:
            t[:, -3:] = 0.0
    out = {}
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(rows), 256):
            sl = list(range(s, min(s + 256, len(rows))))
            L = max(len(toks[i]) for i in sl)
            xs = np.zeros((len(sl), L, len(mu)), np.float32)
            ms = np.zeros((len(sl), L), bool)
            for j, i in enumerate(sl):
                xs[j, :len(toks[i])] = (toks[i] - mu) / sd
                ms[j, :len(toks[i])] = True
            xg = (np.stack([gs[i] for i in sl]) - gmu) / gsd
            pr = model(torch.as_tensor(xs, device=dev), torch.as_tensor(ms, device=dev),
                       torch.as_tensor(xg, device=dev)).float().cpu().numpy()
            out.update({rows[i]["cid"]: float(v) for i, v in zip(sl, pr)})
    if dev == "cuda":
        torch.cuda.synchronize()
    el = time.time() - t0
    run_dir = os.path.dirname(os.path.abspath(ck_path))
    name = os.path.basename(os.path.dirname(run_dir)) + "_" + os.path.basename(run_dir)
    if len(sys.argv) > 3:                            # nome esplicito (es. v6c_M_alibi_360k_s0 per models/seed0.pt)
        name = sys.argv[3]
    if all(use_bbs):
        name += "_bbs"
    f = os.path.join(os.path.dirname(data), f"pred_{name}.json")
    json.dump({"pred": out, "t_s": el, "n": len(rows), "device": dev}, open(f, "w"))
    if "y" in rows[0]:
        print("verifica MAPE %", 100 * np.mean([abs(out[r["cid"]] / r["y"] - 1) for r in rows]))
    print(f"{name}: {len(rows)} linee in {el:.2f} s ({1e3 * el / len(rows):.2f} ms/linea) -> {f}")


if __name__ == "__main__":
    main()
