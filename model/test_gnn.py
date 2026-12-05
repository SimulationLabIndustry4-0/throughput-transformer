"""Test locale (CPU) delle ablazioni a grafo di train_v3.py: forward, backward, mascheramento, invarianza al padding,
direzione distinguibile, conteggio dei parametri contro M. Uso: python model/test_gnn.py"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_v3 import LineGNN, LineRNN, LineTransformer  # noqa: E402

torch.manual_seed(0)
NS, NG, d, L = 25, 8, 256, 6
npar = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
print(f"M (Transformer d 256, 6 strati) {npar(LineTransformer(NS, NG, 'alibi', d, 8, L, 0.0)):,}")
print(f"BiLSTM (d 256, 2 strati)        {npar(LineRNN(NS, NG, d, 2, 0.0)):,}")
for vn in (False, True):
    m = LineGNN(NS, NG, d, L, 0.0, vnode=vn).double()
    nome = "gnn_vn" if vn else "gnn"
    print(f"\n{nome}: parametri {npar(m):,}")
    K = torch.tensor([2, 5, 13, 40])
    B, Lmax = len(K), int(K.max())
    ms = torch.arange(Lmax)[None] < K[:, None]
    xs = torch.randn(B, Lmax, NS, dtype=torch.double)
    xs = torch.where(ms[..., None], xs, torch.zeros_like(xs))
    xg = torch.randn(B, NG, dtype=torch.double)
    y = m(xs, ms, xg)
    # 1) invarianza al padding: ogni linea da sola (L = K) e nel batch con padding a 100 riempito di spazzatura
    Lbig = 100
    xs2 = torch.randn(B, Lbig, NS, dtype=torch.double) * 50
    xs2[:, :Lmax] = torch.where(ms[..., None], xs, xs2[:, :Lmax])
    ms2 = torch.arange(Lbig)[None] < K[:, None]
    xs2 = xs2.requires_grad_(True)
    y2 = m(xs2, ms2, xg)
    sol = torch.cat([m(xs[i:i + 1, :K[i]], ms[i:i + 1, :K[i]], xg[i:i + 1]) for i in range(B)])
    print(f"  invarianza al padding: max |diff| batch/spazzatura {float((y - y2).abs().max()):.2e}, batch/da sola {float((y - sol).abs().max()):.2e}")
    assert torch.allclose(y, y2, atol=1e-10) and torch.allclose(y, sol, atol=1e-10)
    # 2) gradiente rispetto agli ingressi di padding esattamente zero
    y2.sum().backward()
    gpad = xs2.grad[~ms2].abs().max()
    greal = xs2.grad[ms2].abs().max()
    print(f"  gradiente sul padding {float(gpad):.1e} (sulle stazioni reali {float(greal):.1e})")
    assert gpad == 0 and greal > 0
    # 3) direzione distinguibile: la linea rovesciata da' un'uscita diversa
    i = 2
    xr = xs[i:i + 1, :K[i]].flip(1)
    yr = m(xr, ms[i:i + 1, :K[i]], xg[i:i + 1])
    print(f"  linea rovesciata: {float(sol[i]):.6f} contro {float(yr[0]):.6f}")
    assert abs(float(sol[i] - yr[0])) > 1e-6
    # 4) campo recettivo: senza nodo virtuale la stazione 0 non influenza lo stato della stazione > 6 (verifica sulla testa
    #    impossibile per la media); con il nodo virtuale si'. Misurato sul gradiente dello stato finale della stazione 30.
    xs3 = xs[3:4].clone().requires_grad_(True)
    mf = ms[3:4, :, None].double()
    x = m.inp(xs3) + (0 if vn else m.ginp(xg[3:4])[:, None])
    x = x * mf
    v = m.ginp(xg[3:4]) if vn else None
    for lay in m.layers:
        x, v = lay(x, mf, v)
    gr = torch.autograd.grad(x[0, 30].sum(), xs3)[0][0].abs().sum(-1)
    print(f"  dipendenza dello stato della stazione 30 dalle stazioni 0..40: non nulla in {[int(j) for j in torch.nonzero(gr > 0).flatten()][:3]}...{[int(j) for j in torch.nonzero(gr > 0).flatten()][-3:]} (n={int((gr > 0).sum())})")
    assert (int((gr > 0).sum()) == 13) if not vn else (int((gr > 0).sum()) == 40)

# 5) pochi passi di ottimizzazione su un compito sintetico, batch piccolo: la loss deve scendere
for vn in (False, True):
    torch.manual_seed(1)
    m = LineGNN(NS, NG, 64, L, 0.0, vnode=vn)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    Kb = torch.randint(2, 21, (32,))
    ms = torch.arange(20)[None] < Kb[:, None]
    xs = torch.randn(32, 20, NS) * ms[..., None]
    xg = torch.randn(32, NG)
    tgt = 0.3 + 0.6 * torch.sigmoid((xs[..., 0] * ms).max(1).values - 1)    # TH sintetico in (0,1): dipende dal massimo
    l0 = None
    for it in range(150):
        loss = (m(xs, ms, xg) / tgt - 1).abs().mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        l0 = l0 if l0 is not None else float(loss)
    print(f"{'gnn_vn' if vn else 'gnn'} d 64: loss {l0:.4f} -> {float(loss):.4f} in 150 passi")
    assert float(loss) < 0.5 * l0
print("\nTUTTI I TEST SUPERATI")
