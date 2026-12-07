"""Warm-up sensitivity (Section 5.1.3), with 20 paired replications and a 33,336 h measurement window.

Pool line IDs 0–2,999 of test5 and 0–3,999 of test6. For each line let t_b be the
largest station mean in minutes, C the station count plus the sum of buffer entries
in [0, 1,000,000), and r_min the smallest station repair probability (use 1 for
stations without repairs). Rank by C*t_b/60 + 10*t_b/(60*r_min), largest first,
breaking ties by descending split name and line ID. Select the first 150 mixed
lines and sample 150 more without replacement from the rest (seed 20261204).
Also select the top 60 of the first 2,000 test_long lines by the same score.

diff = TH(720 h)/TH(7,200 h) − 1. The original mean diff of −0.168% for the
slow mixed lines means that their longer-warm-up labels were higher on average.
Signed error = prediction/label − 1. Report percentages, averaging model errors
over the two seeds on the ordinary test roles. The label comparison includes all
selected lines and all their card levels, including the held-out family.

Run python3 model/check_warmup.py run, then python3 model/check_warmup.py merge
after scripts/evaluate.sh final. For parallel runs, use --nshard N with --shard i
for i = 0, ..., N-1 and pass the same --nshard N to merge. Outputs are under
results/warmup/ (shard JSON, righe.csv and riassunto.txt).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'sim'))
OUT = ROOT / 'results' / 'warmup'
N_LINES = {'test5': 3000, 'test6': 4000, 'test_long': 2000}
REPS = 20


def lentezza(split, lid):
    import gen_v3 as g
    L = g.make_line(split, lid)
    st = L['stations']
    t_b = max(s['mean'] for s in st)
    buf = np.asarray(L['buf'])
    cap = buf[(buf >= 0) & (buf < 10 ** 6)].sum() + len(st)
    rmin = min([s.get('r', 1.0) for s in st])
    return float(cap * t_b / 60.0 + (t_b / rmin / 60.0) * 10)


def scegli():
    rng = np.random.default_rng(20261204)
    linee = []
    for split in ('test5', 'test6'):
        sc = []
        for lid in range(N_LINES[split]):
            sc.append((lentezza(split, lid), split, lid))
        linee += sc
    linee.sort(reverse=True)
    lente = [(s, l, 'misti_lente') for _, s, l in linee[:150]]
    resto = linee[150:]
    caso = [resto[i] for i in rng.choice(len(resto), 150, replace=False)]
    caso = [(s, l, 'misti_caso') for _, s, l in caso]
    gen = sorted(((lentezza('test_long', l), 'test_long', l) for l in range(N_LINES['test_long'])), reverse=True)[:60]
    gen = [(s, l, 'generali_lente') for _, s, l in gen]
    return lente + caso + gen


def simula(task):
    split, lid, gruppo = task
    import gen_v3 as g
    from maxplus import simulate, WINDOW_MIN
    from famiglie import sample
    L = g.make_line(split, lid)
    st, sid, buf, Ws = L['stations'], L['sid'], L['buf'], L['Ws']
    t_b = max(s['mean'] for s in st)
    res = {}
    for warm_h in (720, 7200):
        th = []
        for rep in range(REPS):
            seq = np.random.SeedSequence([g.BASE_SEED, rep] + L['seed_key'])
            ch = seq.spawn(max(sid) + 1)
            f = lambda N, ch=ch: np.column_stack([sample(s, N, np.random.default_rng(ch[k])) for s, k in zip(st, sid)])
            w = warm_h * 60.0
            o = simulate(f, t_b, buf, Ws, warm=w, end=w + WINDOW_MIN, bbs=L['mode'] == 'bbs')
            th.append([x[0] * t_b / 60.0 for x in o])
        res[warm_h] = np.array(th).tolist()
    return dict(split=split, line_id=lid, gruppo=gruppo, K=len(st), mode=L['mode'], Ws=Ws, th720=res[720], th7200=res[7200])


def run(a):
    from multiprocessing import Pool
    tasks = scegli()[a.shard::a.nshard]
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as p:
        out = p.map(simula, tasks, chunksize=1)
    with (OUT / f'shard_{a.shard}.json').open('w') as f:
        json.dump(out, f)
    print('fatto', len(out))


def merge(a):
    import pandas as pd

    rows = []
    for i in range(a.nshard):
        with (OUT / f'shard_{i}.json').open() as f:
            rows.extend(json.load(f))
    counts = Counter(x['gruppo'] for x in rows)
    ids = {(x['split'], x['line_id']) for x in rows}
    if counts != {'misti_lente': 150, 'misti_caso': 150, 'generali_lente': 60} or len(ids) != len(rows):
        raise ValueError(f"Incomplete or overlapping warm-up shards: {counts}, {len(ids)} distinct lines")

    eval_dir = ROOT / 'results' / 'v6c'
    meta = pd.read_csv(eval_dir / 'righe_test.csv.gz')
    meta['split'] = meta['role'].str.replace(r'_family$', '', regex=True)
    labels = meta[meta['split'].isin(N_LINES)].set_index(['split', 'line_id', 'W'], verify_integrity=True)
    pred_s = {}
    for seed in (0, 1):
        with np.load(eval_dir / f'v6c_s{seed}_eval' / 'preds.npz') as predictions:
            pred_s[seed] = {int(idx): float(p) for role in N_LINES
                            for idx, p in zip(predictions[role + '_idx'], predictions[role + '_pred'], strict=True)}
    righe = []
    for x in rows:
        a7, b7 = np.array(x['th720']), np.array(x['th7200'])
        for j, W in enumerate(x['Ws']):
            ma, mb = a7[:, j].mean(), b7[:, j].mean()
            d = a7[:, j] - b7[:, j]
            se_d = d.std(ddof=1) / np.sqrt(len(d))           # appaiato per replica (stessi semi)
            lab = labels.loc[(x['split'], x['line_id'], W)]
            y = lab['y']
            if lab['role'] == x['split']:
                ps = np.array([pred_s[s][lab['idx']] for s in (0, 1)])
                err_pub, err_new = 100 * (ps / y - 1), 100 * (ps / mb - 1)
            else:                                           # il confronto del modello usa i ruoli ordinari
                err_pub = err_new = np.full(2, np.nan)
            righe.append(dict(gruppo=x['gruppo'], split=x['split'], line_id=x['line_id'], K=x['K'], mode=x['mode'], W=W,
                              y_pub=y, th720=ma, th7200=mb, diff=100 * (ma / mb - 1), se=100 * se_d / mb,
                              ape_pub=np.abs(err_pub).mean(), ape_new=np.abs(err_new).mean(),
                              signed_pub=err_pub.mean(), signed_new=err_new.mean()))
    d = pd.DataFrame(righe)
    d.to_csv(OUT / 'righe.csv', index=False)
    L = []
    L.append('Riscaldamento 720 h contro 7.200 h (stessa finestra 33.336 h, 20 repliche, stessi semi delle etichette)')
    L.append(f"controllo: |th720 - etichetta pubblicata| max {np.nanmax(np.abs(d.th720 / d.y_pub - 1)) * 100:.2e}%")
    for gname, g in d.groupby('gruppo'):
        z = g['diff'] / g['se']
        L.append(f"{gname:15s} campioni {len(g):4d}  diff media {g['diff'].mean():+.3f}% (se della media {g['diff'].std(ddof=1) / np.sqrt(len(g)):.3f})"
                 f"  |diff| media {g['diff'].abs().mean():.3f}%  |z|>2: {(z.abs() > 2).mean() * 100:.1f}% (atteso ~5)"
                 f"  MAPE M contro etichette 720 h {g.ape_pub.mean():.3f}%  contro 7.200 h {g.ape_new.mean():.3f}%"
                 f"  errore con segno a 720 h {g.signed_pub.mean():+.3f}%  a 7.200 h {g.signed_new.mean():+.3f}%")
    L.append('Per regime (misti):')
    for (gname, mode), g in d[d.gruppo != 'generali_lente'].groupby(['gruppo', 'mode']):
        L.append(f"  {gname:12s} {mode:11s} n {len(g):4d} diff media {g['diff'].mean():+.3f}%  se {g['diff'].std(ddof=1) / np.sqrt(len(g)):.3f}")
    txt = '\n'.join(L)
    (OUT / 'riassunto.txt').write_text(txt + '\n', encoding='utf-8')
    print(txt)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'merge'])
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.nshard < 1 or not 0 <= a.shard < a.nshard or a.workers < 1:
        ap.error("require nshard and workers >= 1 and 0 <= shard < nshard")
    if a.cmd == 'run':
        run(a)
    else:
        merge(a)
