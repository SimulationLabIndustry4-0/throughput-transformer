"""Training v3 (campagna grande): Transformer e baseline apprese, target TH/r_b.

Modelli:
  transformer --pos alibi|none   token globale + token stazione; dimensioni --d --layers --heads
  mlp_summary                    baseline appresa equa: MLP 3x256 sulle feature riassuntive della linea (FEAT_SUM),
                                 stessi dati e stesso budget del Transformer
  deepsets                       ABLAZIONE senza attenzione: stessi token e stessi blocchi del Transformer ma senza
                                 self-attention (solo MLP per stazione, condizionato dal token globale) + media:
                                 le stazioni non si "vedono" fra loro. Misura quanto vale l'attenzione.
  lstm                           ABLAZIONE ricorrente: LSTM bidirezionale sugli stessi token (LineRNN)
  gnn, gnn_vn                    ABLAZIONE a grafo: catena con archi monte/valle distinti, senza o con nodo virtuale (LineGNN)
Token (--token, ablazione del token): full = 16 quantili + resto; moments = senza i 16 quantili (restano
media relativa t_rel, SCV, buffer, posizione); q8 = 8 quantili su 16, uno si' e uno no (q01, q03, ..., q15: livelli
3/32 ... 31/32, tiene la coda destra). Le colonne vengono TOLTE (dimensione d'ingresso coerente), non azzerate.
  mlp_paper                      MLP di Applied Sciences 2023: (W, SCV, W0) -> 12 elu -> 12 sigmoid -> tanh, MSE,
                                 addestrata solo su grid_train
Scala: --train-lines N usa le linee di train con line_id < N (sottoinsiemi annidati); --steps fissa il numero di passi
di ottimizzazione (stesso budget per ogni N). Precisione mista fp16 sull'encoder, testa e loss in fp32.
Uscite: metrics.json (per ruolo e modo), preds.npz (predizioni + W, K, modo, SCV, W0 per le analisi).
Uso: python model/train_v3.py --data data/v3/v3.npz --out results/v3_xxx [opzioni]
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EVAL_ROLES = ["val", "grid_test", "test_family", "test_long", "test_long_family", "test_perm",
              # v3b: test puliti a 20 repliche e set dedicati (presenti solo nei .npz v3b)
              "test_iid", "test_iid_family", "test_short", "test_short_family", "test_xlong", "test_xlong_family",
              "test_bn", "test_xxlong", "test_xxlong_family",
              "test5", "test5_family",                        # v5
              "test6", "test6_family",                        # v6
              "test6c"]                                       # quarto gruppo (corner_line)


class Block(nn.Module):
    def __init__(self, d, h, ff, drop, attn=True):
        super().__init__()
        self.h, self.attn = h, attn
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, bias):
        B, L, d = x.shape
        if not self.attn:
            return x + self.drop(self.ff(self.ln2(x)))
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.ff(self.ln2(x)))


class LineTransformer(nn.Module):
    def __init__(self, n_st, n_gl, pos, d, h, layers, drop, attn=True):
        super().__init__()
        self.pos, self.attn = pos, attn
        self.inp = nn.Sequential(nn.Linear(n_st, d), nn.GELU(), nn.Linear(d, d))
        self.ginp = nn.Sequential(nn.Linear(n_gl, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, h, 2 * d, drop, attn) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.register_buffer("slopes", torch.tensor([2.0 ** (-8 * (i + 1) / h) for i in range(h)]))

    def forward(self, xs, ms, xg):
        B, L, _ = xs.shape
        with torch.autocast("cuda", dtype=torch.float16, enabled=xs.is_cuda):
            g = self.ginp(xg)[:, None]
            st = self.inp(xs)
            if not self.attn:                                    # deepsets: il contesto globale entra in ogni stazione
                st = st + g
            z = torch.cat([g, st], 1)
            mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=xs.device), ms], 1)
            bias = torch.zeros(1, self.slopes.numel(), L + 1, L + 1, device=xs.device)
            if self.pos == "alibi":
                p = torch.arange(L, device=xs.device)
                bias[:, :, 1:, 1:] = -self.slopes[None, :, None, None] * (p[None] - p[:, None]).abs().float()
            bias = bias.expand(B, -1, -1, -1).masked_fill(~mask[:, None, None, :], float("-inf"))
            for blk in self.blocks:
                z = blk(z, bias)
        z = self.ln(z.float())                                   # testa in fp32
        mf = ms[..., None].float()
        mean = (z[:, 1:] * mf).sum(1) / mf.sum(1)
        return 1.05 * torch.sigmoid(self.head(torch.cat([z[:, 0], mean], -1)).squeeze(-1))


class LineRNN(nn.Module):
    """ABLAZIONE ricorrente: stessi token, la linea letta come sequenza da una LSTM bidirezionale (come Kim et al. 2024,
    Südbeck et al. 2024). Il token globale entra in ogni stazione e nella testa; la testa legge globale + media delle uscite."""

    def __init__(self, n_st, n_gl, d, layers, drop):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_st, d), nn.GELU(), nn.Linear(d, d))
        self.ginp = nn.Sequential(nn.Linear(n_gl, d), nn.GELU(), nn.Linear(d, d))
        self.rnn = nn.LSTM(d, d, num_layers=layers, batch_first=True, bidirectional=True,
                           dropout=drop if layers > 1 else 0.0)
        self.out = nn.Linear(2 * d, d)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, xs, ms, xg):
        k = ms.sum(1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=xs.is_cuda):
            g = self.ginp(xg)
            st = self.inp(xs) + g[:, None]
            pk = nn.utils.rnn.pack_padded_sequence(st, k.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = self.rnn(pk)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=xs.shape[1])
            h = self.out(h)
        h = self.ln(h.float())
        mf = ms[..., None].float()
        mean = (h * mf).sum(1) / mf.sum(1)
        return 1.05 * torch.sigmoid(self.head(torch.cat([g.float(), mean], -1)).squeeze(-1))


class GNNLayer(nn.Module):
    """Strato di message passing sulla catena, GIN-like con pesi distinti per monte e valle, pre-norma e residui:
         h = LN(x) (0 sul padding);  m_i = proj(GELU(W [h_i, h_{i-1}, h_{i+1} (, LN(vn))]))   vicini assenti = 0
         x_i <- x_i + m_i;  x_i <- x_i + FF(LN(x_i))
    Con il nodo virtuale: vn <- vn + MLP([LN(vn), media mascherata_i h_i])."""

    def __init__(self, d, ff, drop, vnode=False, vn_hidden=128):
        super().__init__()
        self.vnode = vnode
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.msg = nn.Linear((4 if vnode else 3) * d, d)           # [se stesso, monte, valle (, nodo virtuale)]
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(drop), nn.Linear(ff, d))
        self.drop = nn.Dropout(drop)
        if vnode:
            self.lnv = nn.LayerNorm(d)
            self.vmlp = nn.Sequential(nn.Linear(2 * d, vn_hidden), nn.GELU(), nn.Linear(vn_hidden, d))

    def forward(self, x, mf, vn=None):
        h = self.ln1(x) * mf                                     # padding a zero PRIMA degli shift
        up = F.pad(h[:, :-1], (0, 0, 1, 0))                      # h_{i-1}: la prima stazione non ha monte
        dn = F.pad(h[:, 1:], (0, 0, 0, 1))                       # h_{i+1}: l'ultima stazione reale riceve 0 dal padding
        parts = [h, up, dn]
        if self.vnode:
            hv = self.lnv(vn)
            parts.append(hv[:, None].expand_as(h))
        x = x + self.drop(self.proj(F.gelu(self.msg(torch.cat(parts, -1)))))
        x = (x + self.drop(self.ff(self.ln2(x)))) * mf
        if self.vnode:
            mean = h.sum(1) / mf.sum(1)
            vn = vn + self.drop(self.vmlp(torch.cat([hv, mean], -1)))
        return x, vn


class LineGNN(nn.Module):
    """ABLAZIONE a grafo: la linea come catena, ogni stazione un nodo con archi verso la vicina a monte (i-1) e a
    valle (i+1), direzioni distinte (pesi separati). Stessi token, stessi strati di M (--layers 6, --d 256), stessa testa
    (globale + media mascherata delle stazioni, 1,05·sigmoid). Message passing in PyTorch puro con shift e padding.
      vnode=False (gnn):    il token globale entra in ogni stazione e nella testa, come LineRNN; ogni stazione vede solo
                            ±layers vicine (campo recettivo limitato per costruzione).
      vnode=True  (gnn_vn): nodo virtuale globale inizializzato dal token globale, collegato a tutte le stazioni
                            (manda LN(vn) a ogni stazione, riceve la media mascherata); la testa legge vn al posto di g."""

    def __init__(self, n_st, n_gl, d, layers, drop, vnode=False):
        super().__init__()
        self.vnode = vnode
        self.inp = nn.Sequential(nn.Linear(n_st, d), nn.GELU(), nn.Linear(d, d))
        self.ginp = nn.Sequential(nn.Linear(n_gl, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList([GNNLayer(d, 2 * d, drop, vnode, d // 2) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, xs, ms, xg):
        dt = xs.dtype                                            # fp32 (training); residui di stazioni e vn in fp32
        mf = ms[..., None].to(dt)
        with torch.autocast("cuda", dtype=torch.float16, enabled=xs.is_cuda):
            g = self.ginp(xg)
            x = self.inp(xs)
            if not self.vnode:
                x = x + g[:, None]
            x = x * mf
            vn = g.to(dt) if self.vnode else None
            for lay in self.layers:
                x, vn = lay(x, mf, vn)
        z = self.ln(x.to(dt))                                    # testa in fp32
        mean = (z * mf).sum(1) / mf.sum(1)
        glob = self.ln(vn.to(dt)) if self.vnode else g.to(dt)
        return 1.05 * torch.sigmoid(self.head(torch.cat([glob, mean], -1)).squeeze(-1))


class MLP(nn.Module):
    def __init__(self, n_in, mu, sd, hidden=(256, 256, 256), paper=False):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.paper = paper
        if paper:
            self.net = nn.Sequential(nn.Linear(n_in, 12), nn.ELU(), nn.Linear(12, 12), nn.Sigmoid(), nn.Linear(12, 1), nn.Tanh())
        else:
            layers, d = [], n_in
            for h in hidden:
                layers += [nn.Linear(d, h), nn.GELU()]
                d = h
            self.net = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, x):
        o = self.net((x - self.mu) / self.sd).squeeze(-1)
        return o if self.paper else 1.05 * torch.sigmoid(o)


def token_columns(feat, token):
    """Indici delle colonne del token stazione da tenere (in ordine)."""
    qcols = [i for i, f in enumerate(feat) if f.startswith("log1p_q")]
    other = [i for i, f in enumerate(feat) if not f.startswith("log1p_q")]
    assert len(qcols) == 16, feat
    if token == "full":
        return list(range(len(feat)))
    if token == "moments":
        return other
    if token == "q8":
        return qcols[1::2] + other
    raise ValueError(token)


def metrics(pred, y):
    pred, y = pred.astype(np.float64), y.astype(np.float64)
    ape = np.abs(pred / y - 1)
    return {"n": int(len(y)), "MAPE_%": float(100 * ape.mean()), "mediana_APE_%": float(100 * np.median(ape)),
            "p95_APE_%": float(100 * np.quantile(ape, .95)), "max_APE_%": float(100 * ape.max()),
            "MSE": float(np.mean((pred - y) ** 2))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="transformer", choices=["transformer", "deepsets", "lstm", "gnn", "gnn_vn", "mlp_summary", "mlp_paper"])
    ap.add_argument("--eval-only", default=None, help="model.pt da valutare senza addestrare (stessi dati di train)")
    ap.add_argument("--pos", default="alibi", choices=["alibi", "none"])
    ap.add_argument("--train-lines", type=int, default=10 ** 9)
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--token", default="full", choices=["full", "moments", "q8"])
    a = ap.parse_args()
    if a.eval_only:                                          # architettura dal checkpoint, dati da --data
        ck_args = torch.load(a.eval_only, map_location="cpu")["args"]
        for k_ in ("model", "pos", "train_lines", "d", "heads", "layers", "drop", "seed", "token"):
            setattr(a, k_, ck_args.get(k_, getattr(a, k_)))
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "",
          "CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"), vars(a), flush=True)
    t_load = time.time()
    D = np.load(a.data)
    y, role, mode, W, line_id = D["y"], D["role"], D["mode"], D["W"], D["line_id"]
    transfer = D["transfer"] if "transfer" in D.files else np.zeros(len(y), np.int8)   # v6: 1 eterogenea, 2 omogenea
    print(f"dati caricati in {time.time() - t_load:.0f} s: {len(y)} campioni", flush=True)
    sets = {k: role == k for k in EVAL_ROLES}
    if a.model == "mlp_paper":
        tr = role == "grid_train"
    else:
        tr = ((role == "train") & (line_id < a.train_lines)) | (role == "grid_train")
    idx = np.flatnonzero(tr)
    res = {"args": vars(a), "n_train_samples": int(len(idx)),
           "n_train_lines": int(len(np.unique(line_id[tr & (role == "train")]))),
           "label_noise_ci_rel_median_%": float(100 * np.median(D["ci_rel"][role == "train"]))}
    Yt = torch.as_tensor(y, device=dev)

    if a.model in ("mlp_summary", "mlp_paper"):
        X = (np.column_stack([W, D["scv_mean"], D["W0"]]) if a.model == "mlp_paper" else D["SUM"]).astype(np.float32)
        Xt = torch.as_tensor(X, device=dev)
        model = MLP(X.shape[1], Xt[tr].mean(0), Xt[tr].std(0) + 1e-6, paper=a.model == "mlp_paper").to(dev)

        def fwd(b):
            return model(Xt[b])
    else:
        feat = list(D["feat_st"])
        keep = token_columns(feat, a.token)
        tok = D["tok"][:, keep].copy()
        feat = [feat[i] for i in keep]
        res["token_feat"] = feat
        print(f"token {a.token}: {len(feat)} colonne {feat}", flush=True)
        if a.pos == "none":
            for f in ("rel_pos", "is_first", "is_last"):
                tok[:, feat.index(f)] = 0.0
        ls, lk, li = D["line_start"], D["line_K"], D["line_idx"]
        tr_lines = np.unique(li[tr])
        tmask = np.zeros(len(tok), bool)
        for s_, k_ in zip(ls[tr_lines], lk[tr_lines]):
            tmask[s_:s_ + k_] = True
        mu, sd = tok[tmask].mean(0), tok[tmask].std(0) + 1e-6
        G = D["G"]
        gmu, gsd = G[tr].mean(0), G[tr].std(0) + 1e-6
        if a.eval_only:                                      # normalizzazione del modello valutato, non dei dati nuovi
            nm = torch.load(a.eval_only, map_location="cpu")["norm"]
            if nm is not None:
                mu, sd = np.asarray(nm["tok_mu"], np.float64), np.asarray(nm["tok_sd"], np.float64)
                gmu, gsd = np.asarray(nm["g_mu"], np.float64), np.asarray(nm["g_sd"], np.float64)
        TOK = torch.as_tensor(((tok - mu) / sd).astype(np.float32), device=dev)
        TOK = torch.cat([TOK, torch.zeros(1, TOK.shape[1], device=dev)])   # riga di padding
        PAD = TOK.shape[0] - 1
        Gt = torch.as_tensor(((G - gmu) / gsd).astype(np.float32), device=dev)
        LS, LK, LI = (torch.as_tensor(z, device=dev) for z in (ls, lk, li))
        if a.model == "lstm":
            model = LineRNN(tok.shape[1], G.shape[1], a.d, a.layers, a.drop).to(dev)
        elif a.model in ("gnn", "gnn_vn"):
            model = LineGNN(tok.shape[1], G.shape[1], a.d, a.layers, a.drop, vnode=a.model == "gnn_vn").to(dev)
        else:
            model = LineTransformer(tok.shape[1], G.shape[1], a.pos, a.d, a.heads, a.layers, a.drop,
                                    attn=a.model != "deepsets").to(dev)
        norm = {"tok_mu": mu.tolist(), "tok_sd": sd.tolist(), "g_mu": gmu.tolist(), "g_sd": gsd.tolist(), "tok_cols": keep}

        def fwd(b):
            bt = torch.as_tensor(b, device=dev)
            lidx = LI[bt]
            k = LK[lidx]
            L = int(k.max())
            ar = torch.arange(L, device=dev)
            ms = ar[None] < k[:, None]
            gi = torch.where(ms, LS[lidx][:, None] + ar[None], torch.full_like(ms, PAD, dtype=torch.long))
            return model(TOK[gi], ms, Gt[bt])
    n_par = sum(p.numel() for p in model.parameters())
    res["n_params"] = n_par
    print(f"modello {a.model} parametri {n_par:,} | campioni train {len(idx):,} linee {res['n_train_lines']:,}", flush=True)

    @torch.no_grad()
    def predict(sel):
        model.eval()
        ii = np.flatnonzero(sel)
        out = [fwd(ii[s:s + 4096]).float().cpu().numpy() for s in range(0, len(ii), 4096)]
        model.train()
        return np.concatenate(out) if out else np.zeros(0)

    if a.model == "mlp_paper":
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        sched = None
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.03)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda" and a.model in ("transformer", "deepsets", "lstm", "gnn", "gnn_vn")))
    va = sets["val"] if a.model != "mlp_paper" else role == "grid_test"
    va_sub = np.flatnonzero(va)
    if len(va_sub) > 30_000:
        va_sub = np.sort(rng.choice(va_sub, 30_000, replace=False))
    vsel = np.zeros(len(y), bool)
    vsel[va_sub] = True
    t0, best, best_state, hist = time.time(), 1e9, None, []
    perm, pp, run_loss, seen, seen_tot = rng.permutation(idx), 0, 0.0, 0, 0
    t_win, n_win = time.time(), 0
    if a.eval_only:
        best_state = torch.load(a.eval_only, map_location=dev)["state"]
        a.steps = 0
    for step in range(1, a.steps + 1):
        if pp + a.bs > len(perm):
            perm, pp = rng.permutation(idx), 0
        b = perm[pp:pp + a.bs]
        pp += a.bs
        pred = fwd(b)
        loss = F.mse_loss(pred, Yt[b]) if a.model == "mlp_paper" else (pred / Yt[b] - 1).abs().mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if sched:
            sched.step()
        run_loss += loss.item() * len(b)
        seen += len(b)
        seen_tot += len(b)
        n_win += len(b)
        if step % a.eval_every == 0 or step == a.steps:
            if dev == "cuda":
                torch.cuda.synchronize()
            sps = n_win / (time.time() - t_win)
            vm = 100 * np.mean(np.abs(predict(vsel) / y[vsel] - 1))
            hist.append({"step": step, "epoche": seen_tot / len(idx), "train_loss": run_loss / seen, "val_MAPE_%": float(vm),
                         "campioni_al_s": sps, "t": time.time() - t0})
            if vm < best:
                best, best_state = vm, {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"step {step:6d} ep {seen_tot / len(idx):6.2f} loss {run_loss / seen:.5f} val {vm:6.3f}% "
                  f"{sps:8.0f} campioni/s {time.time() - t0:6.0f}s", flush=True)
            run_loss, seen = 0.0, 0
            t_win, n_win = time.time(), 0
    model.load_state_dict(best_state)
    res.update(train_time_s=time.time() - t0, history=hist,
               gpu_mem_max_GB=float(torch.cuda.max_memory_allocated() / 2 ** 30) if dev == "cuda" else 0.0)
    if not a.eval_only:
        torch.save({"state": best_state, "args": vars(a), "norm": norm if a.model in ("transformer", "deepsets", "lstm", "gnn", "gnn_vn") else None},
                   os.path.join(a.out, "model.pt"))
    preds = {}
    for k, sel in sets.items():
        if sel.sum() == 0:
            continue
        p = predict(sel)
        preds[k] = p
        r = {"tutti": metrics(p, y[sel])}
        for md in ("conwip", "bas", "conwip_bas", "bbs"):
            s2 = mode[sel] == md
            if s2.sum():
                r[md] = metrics(p[s2], y[sel][s2])
        for nm, s2 in (("transfer", transfer[sel] > 0), ("transfer_bbs", (transfer[sel] > 0) & (mode[sel] == "bbs"))):
            if s2.sum():
                r[nm] = metrics(p[s2], y[sel][s2])
        res[k] = r
        print(k, json.dumps({m: round(v["MAPE_%"], 3) for m, v in r.items()}), flush=True)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    np.savez_compressed(os.path.join(a.out, "preds.npz"),
                        **{f"{k}_pred": v for k, v in preds.items()},
                        **{f"{k}_idx": np.flatnonzero(s) for k, s in sets.items()})


if __name__ == "__main__":
    main()
