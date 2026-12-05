"""Transformer (modello finale) come valutatore in batch delle allocazioni di buffer (PyTorch).

I token di stazione (quantili, t_rel, SCV, posizione) si calcolano una volta per linea; per ogni allocazione cambiano
solo le quattro colonne dei buffer (a monte / a valle). Stesse feature e normalizzazione di model/predici.py tokens():
per le linee transfer (BBS) i buffer sono le capacita' N_i e il flag globale bbs = 1; per le linee BAS i posti b_i.
Ensemble = media delle predizioni dei due checkpoint (semi 0 e 1). amp=True riproduce l'inferenza del training (fp16 sulla
GPU); amp=False calcola tutto in fp32.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "model")]
from train_v3 import LineTransformer  # noqa: E402

# Modello selezionabile con la variabile d'ambiente TH_MODEL (default v6c, il modello finale). Pesi: il checkpoint
# addestrato results/<TH_MODEL>/M_alibi_360k_s{0,1}/model.pt se esiste (scripts/train.sh), altrimenti, per il modello
# finale, i pesi pubblicati models/seed{0,1}.pt (= results/v6c/M_alibi_360k_s{0,1}/model.pt).
# Gli script dei casi d'uso usano MODEL nei nomi dei file di uscita: gpu_<MODEL>.json sempre, il suffisso _<MODEL>
# (finale_<MODEL>.json, riassunto_<MODEL>.txt, ...) solo per un modello diverso da quello finale.
MODEL = os.environ.get("TH_MODEL", "v6c")
CKPTS = [f"results/{MODEL}/M_alibi_360k_s{s}/model.pt" for s in (0, 1)]
if MODEL == "v6c" and not all(os.path.exists(p) for p in CKPTS):
    CKPTS = ["models/seed0.pt", "models/seed1.pt"]
print(f"surrogato: modello {MODEL}, checkpoint {CKPTS}", file=sys.stderr, flush=True)


def forward(model, xs, ms, xg, amp):
    """Copia di LineTransformer.forward con l'autocast fp16 attivabile."""
    B, L, _ = xs.shape
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp and xs.is_cuda):
        g = model.ginp(xg)[:, None]
        st = model.inp(xs)
        z = torch.cat([g, st], 1)
        mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=xs.device), ms], 1)
        bias = torch.zeros(1, model.slopes.numel(), L + 1, L + 1, device=xs.device)
        if model.pos == "alibi":
            p = torch.arange(L, device=xs.device)
            bias[:, :, 1:, 1:] = -model.slopes[None, :, None, None] * (p[None] - p[:, None]).abs().float()
        bias = bias.expand(B, -1, -1, -1).masked_fill(~mask[:, None, None, :], float("-inf"))
        for blk in model.blocks:
            z = blk(z, bias)
    z = model.ln(z.float())
    mf = ms[..., None].float()
    mean = (z[:, 1:] * mf).sum(1) / mf.sum(1)
    return 1.05 * torch.sigmoid(model.head(torch.cat([z[:, 0], mean], -1)).squeeze(-1))


class Surrogato:
    def __init__(self, root=".", ckpts=CKPTS, device=None, amp=True):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.amp = amp
        self.models, self.norms = [], []
        for c in ckpts:
            ck = torch.load(os.path.join(root, c), map_location="cpu", weights_only=True)
            A, nm = ck["args"], ck["norm"]
            mu, sd, gmu, gsd = (torch.tensor(np.asarray(nm[k], np.float32), device=self.dev)
                                for k in ("tok_mu", "tok_sd", "g_mu", "g_sd"))
            m = LineTransformer(len(mu), len(gmu), A["pos"], A["d"], A["heads"], A["layers"], 0.0,
                                attn=A["model"] != "deepsets").to(self.dev)
            m.load_state_dict(ck["state"])
            m.eval()
            assert len(gmu) == 8 and A["pos"] == "alibi"
            self.models.append(m)
            self.norms.append((mu, sd, gmu, gsd))
        self.inst = None

    def set_line(self, st, bbs):
        """st: dict q (k x 16), t_rel, scv. Prepara i token statici."""
        q = np.log1p(np.asarray(st["q"], float))
        K = len(st["t_rel"])
        pos = np.arange(K)
        tok = np.zeros((K, 25), np.float32)
        tok[:, :16] = q
        tok[:, 16] = st["t_rel"]
        tok[:, 17] = np.log1p(st["scv"])
        tok[:, 22] = pos / max(K - 1, 1)
        tok[:, 23] = pos == 0
        tok[:, 24] = pos == K - 1
        tok[0, 19] = 1.0             # nessun buffer a monte della prima
        tok[-1, 21] = 1.0            # nessun buffer a valle dell'ultima
        g = np.array([0, 0, 0, 0, np.log(K), float(np.sum(st["t_rel"])) / K, 1.0, float(bbs)], np.float32)
        self.K = K
        self.tok = torch.tensor(tok, device=self.dev)
        self.g = torch.tensor(g, device=self.dev)

    @torch.no_grad()
    def predict(self, allocs, batch=4096, per_seed=False):
        """allocs (n, K-1) interi -> TH/r_b predetto (media dei semi), numpy."""
        A = torch.as_tensor(np.asarray(allocs), dtype=torch.float32, device=self.dev).reshape(-1, self.K - 1)
        outs = []
        for s in range(0, A.shape[0], batch):
            a = A[s:s + batch]
            n = a.shape[0]
            x = self.tok.expand(n, -1, -1).clone()
            la = torch.log1p(a)
            x[:, :-1, 20] = la           # a valle della stazione i: buffer i
            x[:, 1:, 18] = la            # a monte della stazione i+1: buffer i
            ms = torch.ones(n, self.K, dtype=torch.bool, device=self.dev)
            ps = []
            for m, (mu, sd, gmu, gsd) in zip(self.models, self.norms):
                xg = ((self.g - gmu) / gsd).expand(n, -1)
                ps.append(forward(m, (x - mu) / sd, ms, xg, self.amp).float())
            outs.append(torch.stack(ps, 1))
        P = torch.cat(outs).cpu().numpy()
        return P if per_seed else P.mean(1)
