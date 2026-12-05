"""Export of the two seeds of the final model to one ONNX graph (raw tokens in, normalisation inside, both predictions out).
Usage: python tools/export_onnx.py models/seed0.pt models/seed1.pt docs/model/transformer.onnx"""
import sys, os
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model'))
from network import LineTransformer  # noqa


class Ensemble(nn.Module):
    def __init__(self, paths):
        super().__init__()
        self.models = nn.ModuleList()
        mus, sds, gmus, gsds = [], [], [], []
        for p in paths:
            ck = torch.load(p, map_location='cpu', weights_only=True)
            A, nm = ck['args'], ck['norm']
            m = LineTransformer(len(nm['tok_mu']), len(nm['g_mu']), A['pos'], A['d'], A['heads'], A['layers'], 0.0, attn=True)
            m.load_state_dict(ck['state']); m.eval()
            self.models.append(m)
            mus.append(nm['tok_mu']); sds.append(nm['tok_sd']); gmus.append(nm['g_mu']); gsds.append(nm['g_sd'])
        f = lambda v: torch.tensor(np.asarray(v, np.float32))
        self.register_buffer('mu', torch.stack([f(x) for x in mus])); self.register_buffer('sd', torch.stack([f(x) for x in sds]))
        self.register_buffer('gmu', torch.stack([f(x) for x in gmus])); self.register_buffer('gsd', torch.stack([f(x) for x in gsds]))

    def forward(self, tokens, mask, glob):
        out = [m((tokens - self.mu[k]) / self.sd[k], mask, (glob - self.gmu[k]) / self.gsd[k]) for k, m in enumerate(self.models)]
        return torch.stack(out, 0)


if __name__ == '__main__':
    e = Ensemble(sys.argv[1:3]).eval()
    B, L = 2, 7
    x = (torch.randn(B, L, 25), torch.ones(B, L, dtype=torch.bool), torch.randn(B, 8))
    torch.onnx.export(e, x, sys.argv[3], input_names=['tokens', 'mask', 'glob'], output_names=['pred'],
                      dynamic_axes={'tokens': {0: 'B', 1: 'L'}, 'mask': {0: 'B', 1: 'L'}, 'glob': {0: 'B'}, 'pred': {1: 'B'}},
                      opset_version=17, dynamo=False)
    print('scritto', sys.argv[3], os.path.getsize(sys.argv[3]) / 1e6, 'MB')
