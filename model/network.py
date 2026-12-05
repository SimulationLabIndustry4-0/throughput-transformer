"""Transformer of the paper (LineTransformer) and its attention block, as in model/train_v3.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F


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

