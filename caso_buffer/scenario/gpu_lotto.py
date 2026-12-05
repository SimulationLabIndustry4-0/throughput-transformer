"""Scenario camme, parte GPU in LOTTO: i 128 cammini greedy avanzano insieme e a ogni passo tutte le mosse di tutte le
configurazioni attive (fino a 128 x 9 righe) vanno alla GPU in un solo lotto. Stessi token, stesso modello e stessa salita
di gpu.py (che procede una configurazione alla volta, lotti da 9 righe, e misura quindi soprattutto la latenza).
Uscita: results/caso_buffer/scenario/gpu_<TH_MODEL>_lotto.json (default gpu_v6c_lotto.json), con il confronto dei
cammini con gpu_<TH_MODEL>.json (parita'). PyTorch, GPU."""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from surrogato import MODEL, Surrogato, forward  # noqa: E402

OUT = "results/caso_buffer/scenario"
TAU = 1.0


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    D = json.load(open(os.path.join(OUT, "istanze.json")))
    I = D["instances"]
    S = Surrogato(amp=False)
    dev = S.dev
    toks, gs = [], []
    for inst in I:                                # token statici per configurazione, come Surrogato.set_line
        S.set_line(inst["st"], True)
        toks.append(S.tok)
        gs.append(S.g)
    TOK = torch.stack(toks)                       # C x K x 25
    GL = torch.stack(gs)                          # C x 8
    scale = torch.tensor([60.0 / TAU / x["t_b"] for x in I], device=dev)
    C, K = TOK.shape[0], TOK.shape[1]

    @torch.no_grad()
    def predict(cfg, A, batch=8192):
        cfg = torch.as_tensor(cfg, device=dev)
        A = torch.as_tensor(A, dtype=torch.float32, device=dev)
        out = []
        for s in range(0, len(cfg), batch):
            c, a = cfg[s:s + batch], A[s:s + batch]
            x = TOK[c].clone()
            la = torch.log1p(a)
            x[:, :-1, 20] = la
            x[:, 1:, 18] = la
            ms = torch.ones(len(c), K, dtype=torch.bool, device=dev)
            ps = []
            for m, (mu, sd, gmu, gsd) in zip(S.models, S.norms):
                ps.append(forward(m, (x - mu) / sd, ms, (GL[c] - gmu) / gsd, S.amp).float())
            out.append(torch.stack(ps, 1).mean(1) * scale[c])
        return torch.cat(out).cpu().numpy()

    predict(np.zeros(64, int), np.full((64, K - 1), 10))          # riscaldamento
    sync()
    t0 = time.perf_counter()
    a = np.full((C, K - 1), 2, int)
    v0 = predict(np.arange(C), a)
    paths = [[a[c].tolist()] for c in range(C)]
    vals = [[float(v0[c])] for c in range(C)]
    n_eval, steps, rows_max = C, 0, 0
    active = np.ones(C, bool)
    while active.any():
        cfg, X, own = [], [], []
        for c in np.flatnonzero(active):
            J = np.flatnonzero(a[c] < 40)
            if len(J) == 0:
                active[c] = False
                continue
            Y = np.repeat(a[c][None], len(J), 0)
            Y[np.arange(len(J)), J] += 1
            X.append(Y)
            cfg += [c] * len(J)
        if not X:
            break
        X = np.vstack(X)
        cfg = np.array(cfg)
        v = predict(cfg, X)
        n_eval += len(X)
        rows_max = max(rows_max, len(X))
        steps += 1
        for c in np.unique(cfg):
            k = np.flatnonzero(cfg == c)
            j = k[int(np.argmax(v[k]))]
            a[c] = X[j]
            paths[c].append(X[j].tolist())
            vals[c].append(float(v[j]))
    sync()
    t = time.perf_counter() - t0
    # parita' con i cammini calcolati una configurazione alla volta
    G = {r["name"]: r for r in json.load(open(os.path.join(OUT, f"gpu_{MODEL}.json")))["runs"]}
    same, dmax = 0, 0.0
    for c, inst in enumerate(I):
        g = G[inst["name"]]
        same += g["path"] == paths[c]
        n = min(len(g["vals"]), len(vals[c]))
        dmax = max(dmax, float(np.max(np.abs(np.array(g["vals"][:n]) - np.array(vals[c][:n])) / np.array(g["vals"][:n]))))
    res = dict(t_total_s=t, n_eval=n_eval, steps=steps, rows_max=rows_max, same_paths=same, n_conf=C,
               max_rel_diff_vals=dmax, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               runs=[dict(name=inst["name"], path=paths[c], vals=vals[c]) for c, inst in enumerate(I)])
    json.dump(res, open(os.path.join(OUT, f"gpu_{MODEL}_lotto.json"), "w"))
    print("scritto", os.path.join(OUT, f"gpu_{MODEL}_lotto.json"))
    print(f"lotto: {C} configurazioni, {steps} passi, {n_eval} valutazioni, al piu' {rows_max} righe per lotto, {t:.1f} s; "
          f"cammini identici a gpu.py {same}/{C}, scarto relativo massimo delle stime {dmax:.1e}")


if __name__ == "__main__":
    main()
