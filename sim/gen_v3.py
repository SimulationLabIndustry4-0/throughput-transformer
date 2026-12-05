"""Generatore del dataset v3 (campagna grande per la pubblicazione). Rispetto a v2:
- grid: ogni (alfa, K) ha numeri casuali PROPRI (SeedSequence([20261118, rep, 0, line_id])), cosi' le
  configurazioni di test della griglia non condividono rumore con quelle di training; 20 repliche;
- W proporzionale al WIP critico: W = max(1, round(r * W0)) con r log-uniforme in [0,1; 3], uguale per ogni K
  (in v2 W era 1-30 a ogni K: le linee lunghe stavano tutte a basso W/W0); la griglia resta W 1-30;
- famiglie: ogni linea usa un SOTTOINSIEME casuale (1-4) di tutte le famiglie, uniforme compresa (peso ridotto):
  la famiglia esclusa dal training si sceglie dopo, filtrando le linee (collect);
- train K 5-20; test_long K 21-40; test_perm con un quarto di linee di controllo tutte esponenziali CONWIP
  (forma prodotto: l'ordine NON deve contare); repliche configurabili (test: 20).

Split:
  grid       griglia Applied Sciences 2023: CONWIP bilanciato, gamma alfa 0,5-3 passo 0,1, K 5-15, W 1-30, media 10 min
  train      linee sbilanciate K 5-20 (validazione e test di famiglia si ricavano in collect)
  test_long  K 21-40
  test_perm  linee base K 5-12 x 6 permutazioni; i tempi seguono la stazione (numeri casuali comuni)

Semi: SeedSequence([20261118, rep, codice_split, line_id]) e un figlio per STAZIONE (identita').
Misure: warm-up 720 h, finestra 33.336 h; TH in job/h, target TH/r_b; IC 95% t sulle repliche.
Uso: python sim/gen_v3.py --split train --start 0 --count 10000 --reps 5 --workers 46 --out data/v3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from famiglie import FAILURE_FAMILY, N_QUANTILES, OOD_FAMILIES, TRAIN_FAMILIES, loguniform, quantile_features, random_station, sample  # noqa: E402
from maxplus import END_MIN, UNLIMITED, WARM_MIN, run_line, simulate  # noqa: E402

BASE_SEED = 20261118
SPLIT_CODE = {"grid": 0, "train": 1, "test_long": 2, "test_perm": 4, "debug": 9,
              # campagna v3b (19/11): test puliti a 20 repliche e set dedicati
              "test_iid": 5, "test_short": 6, "test_xlong": 7, "test_bn": 8,
              # campagna v4 (19/11): training su K 2-40 e test fino a 100 stazioni
              "train4": 10, "test_xxlong": 11,
              # campagna v5 (19/11): blocco prima della lavorazione (BBS), macchine con guasti (DDX), buffer fino a 40
              "train5": 12, "test5": 13,
              # campagna v6 (20/11): linee transfer tipo DDX (tempo base comune), K fino a 60 (test fino a 80)
              "train6": 14, "test6": 15,
              # quarto gruppo del modello finale: linee transfer BBS con buffer piccolissimi, riparazioni lunghe,
              # efficienze alte e diverse (corner_line)
              "train6c": 16, "test6c": 17}
K_RANGE = {"test_long": (21, 40), "test_iid": (5, 20), "test_short": (2, 4), "test_xlong": (41, 80), "train": (5, 20),
           "train4": (2, 40), "test_xxlong": (81, 100),
           "train5": (2, 40), "test5": (2, 40), "train6": (2, 60), "test6": (2, 80),
           "train6c": (2, 60), "test6c": (2, 60)}
ALL_FAMILIES = TRAIN_FAMILIES + OOD_FAMILIES
FAM_W = np.array([0.5 if f in OOD_FAMILIES else 1.0 for f in ALL_FAMILIES]); FAM_W = FAM_W / FAM_W.sum()
GRID_ALPHAS = [round(0.5 + 0.1 * i, 1) for i in range(26)]
GRID_K = list(range(5, 16))
ARGS = None


# ------------------------------------------------------------------ costruzione delle linee
def random_means(rng, K):
    t_b = float(rng.uniform(5, 50))
    if rng.random() < 0.25:
        return np.full(K, t_b)
    r = rng.uniform(0.4, 1.0, K)
    r[int(rng.integers(K))] = 1.0            # collo di bottiglia in posizione casuale
    return t_b * r


def random_buffers(rng, K, mode):
    if mode == "conwip":
        return np.full(K, UNLIMITED, np.int64)
    if rng.random() < 0.3:
        b = np.full(K, int(rng.integers(0, 11)), np.int64)
    else:
        b = rng.integers(0, 11, K).astype(np.int64)
    b[-1] = UNLIMITED                        # a valle dell'ultima: mai bloccata
    return b


def random_buffers5(rng, K, mode):
    """v5: BAS b in 0-40, BBS capacita' N in 1-40 (70% piccoli, 30% grandi)."""
    if mode == "conwip":
        return np.full(K, UNLIMITED, np.int64)
    lo = 1 if mode == "bbs" else 0

    def draw(n):
        small = rng.integers(lo, 11, n)
        big = rng.integers(11, 41, n)
        return np.where(rng.random(n) < 0.7, small, big)
    b = np.full(K, int(draw(1)[0]), np.int64) if rng.random() < 0.3 else draw(K).astype(np.int64)
    b[-1] = UNLIMITED
    return b


def transfer_line(rng, K, seed_key):
    """v6: linea transfer tipo DDX/Gershwin. Tutte le macchine hanno lo STESSO tempo base c (deterministico) e guasti
    ODF: T_i = c (1 + Bernoulli(p_i) Geom(r_i)), media c (1 + p_i / r_i). Omogenea (35%: stessi r, e, N) o eterogenea
    (r_i e e_i intorno a r0, e0 come nella griglia DDX). c piccolo (2-8 min) = piu' pezzi nella finestra, meno rumore."""
    u = rng.random()
    mode = "bbs" if u < 0.55 else "bas" if u < 0.8 else "conwip" if u < 0.9 else "conwip_bas"
    c = loguniform(rng, 2.0, 8.0)
    r0, e0 = loguniform(rng, 0.01, 0.5), float(rng.uniform(0.6, 0.98))
    homog = rng.random() < 0.35
    if homog:
        r, e = np.full(K, r0), np.full(K, e0)
    else:
        r = np.clip(r0 * np.exp(rng.uniform(np.log(0.5), np.log(2.0), K)), 0.01, 0.5)
        e = np.clip(e0 + rng.uniform(-0.08, 0.05, K), 0.6, 0.99)
    p = r * (1 - e) / e
    st = []
    for ri, pi in zip(r, p):
        m = 1 + pi / ri
        m2 = (1 - pi) + pi * (1 + 2 / ri + (2 - ri) / ri ** 2)
        st.append(dict(family=FAILURE_FAMILY, mean=float(c * m), p=float(pi), r=float(ri), scv=float(m2 / m ** 2 - 1)))
    buf = random_buffers5(rng, K, mode)
    if homog and mode != "conwip":
        buf[:-1] = buf[0]
    means = np.array([s_["mean"] for s_ in st])
    return dict(mode=mode, stations=st, sid=list(range(K)), buf=buf, transfer=1 + int(homog),
                Ws=random_Ws(rng, mode, float(means.sum() / means.max())), seed_key=seed_key)


def corner_line(rng, K, seed_key):
    """Quarto gruppo (train6c, test6c): linea transfer BBS a tempo base comune con macchine diverse, buffer di 1-4 posti,
    riparazioni lunghe (r0 0,01-0,06) ed efficienze alte (e0 0,88-0,97). Stesse leggi di transfer_line, angolo ristretto."""
    c = loguniform(rng, 2.0, 8.0)
    r0, e0 = loguniform(rng, 0.01, 0.06), float(rng.uniform(0.88, 0.97))
    r = np.clip(r0 * np.exp(rng.uniform(np.log(0.5), np.log(2.0), K)), 0.01, 0.5)
    e = np.clip(e0 + rng.uniform(-0.08, 0.05, K), 0.6, 0.99)
    p = r * (1 - e) / e
    st = []
    for ri, pi in zip(r, p):
        m = 1 + pi / ri
        m2 = (1 - pi) + pi * (1 + 2 / ri + (2 - ri) / ri ** 2)
        st.append(dict(family=FAILURE_FAMILY, mean=float(c * m), p=float(pi), r=float(ri), scv=float(m2 / m ** 2 - 1)))
    if rng.random() < 0.5:
        buf = np.full(K, int(rng.integers(1, 4)), np.int64)
    else:
        buf = rng.integers(1, 5, K).astype(np.int64)
    buf[-1] = UNLIMITED
    return dict(mode="bbs", stations=st, sid=list(range(K)), buf=buf, transfer=1, Ws=[0], seed_key=seed_key)


def random_Ws(rng, mode, W0):
    if mode in ("bas", "bbs"):
        return [0]
    n = 3 if mode == "conwip" else 2
    Ws = set()
    for _ in range(200):                     # linee molto corte: pochi valori distinti possibili
        r = float(np.exp(rng.uniform(np.log(0.1), np.log(3.0))))
        Ws.add(max(1, int(round(r * W0))))
        if len(Ws) == n:
            break
    return sorted(Ws)


def random_families(rng, K, pool=None):
    """Sottoinsieme di 1-4 famiglie per la linea, poi una famiglia per stazione dal sottoinsieme."""
    if pool is None:
        n = int(rng.integers(1, 5))
        pool = list(rng.choice(ALL_FAMILIES, size=n, replace=False, p=FAM_W))
    return [pool[int(rng.integers(len(pool)))] for _ in range(K)]


def make_line(split, line_id):
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 999, SPLIT_CODE[split], line_id]))
    if split == "grid":
        a = GRID_ALPHAS[line_id // len(GRID_K)]
        K = GRID_K[line_id % len(GRID_K)]
        st = [{"family": "gamma", "mean": 10.0, "scv": 1 / a} for _ in range(K)]
        return dict(mode="conwip", stations=st, sid=list(range(K)), buf=np.full(K, UNLIMITED, np.int64),
                    Ws=list(range(1, 31)), seed_key=[SPLIT_CODE[split], line_id], alpha=a)
    if split == "test_perm":
        base, perm_idx = divmod(line_id, 6)
        rngb = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 999, SPLIT_CODE[split], base]))
        K = int(rngb.integers(5, 13))
        kind = base % 4                       # 0 controllo esponenziale CONWIP, 1 conwip, 2 bas, 3 conwip_bas
        mode = ["conwip", "conwip", "bas", "conwip_bas"][kind]
        means = random_means(rngb, K)
        fams = ["exponential"] * K if kind == 0 else random_families(rngb, K, pool=TRAIN_FAMILIES)
        st = [random_station(rngb, f, m) for f, m in zip(fams, means)]
        buf = random_buffers(rngb, K, mode)
        Ws = random_Ws(rngb, mode, sum(means) / max(means))
        perms = [list(range(K)), list(range(K))[::-1]] + [list(rngb.permutation(K)) for _ in range(4)]
        order = perms[perm_idx]
        # i buffer restano legati alle POSIZIONI (la struttura della linea), le stazioni si spostano
        return dict(mode=mode, stations=[st[i] for i in order], sid=[int(i) for i in order], buf=buf, Ws=Ws,
                    seed_key=[SPLIT_CODE[split], base], perm=perm_idx, base=base, control=int(kind == 0))
    if split == "test_bn":
        # solo il collo di bottiglia si sposta (6 posizioni dalla prima all'ultima); le altre stazioni restano
        # nello stesso ordine relativo; buffer legati alle posizioni. Verifica alla lettera del claim del paper.
        base, perm_idx = divmod(line_id, 6)
        rngb = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 999, SPLIT_CODE[split], base]))
        K = int(rngb.integers(6, 13))
        kind = base % 4
        mode = ["conwip", "conwip", "bas", "conwip_bas"][kind]
        means = random_means(rngb, K)
        if np.all(means == means[0]):        # serve un collo di bottiglia unico
            means = means * rngb.uniform(0.4, 1.0, K)
            means[0] = means.max() / 0.9
        fams = ["exponential"] * K if kind == 0 else random_families(rngb, K, pool=TRAIN_FAMILIES)
        st = [random_station(rngb, f, m) for f, m in zip(fams, means)]
        buf = random_buffers(rngb, K, mode)
        Ws = random_Ws(rngb, mode, sum(means) / max(means))
        ib = int(np.argmax(means))
        others = [i for i in range(K) if i != ib]
        pos = int(np.round(np.linspace(0, K - 1, 6)[perm_idx]))
        order = others[:pos] + [ib] + others[pos:]
        return dict(mode=mode, stations=[st[i] for i in order], sid=[int(i) for i in order], buf=buf, Ws=Ws,
                    seed_key=[SPLIT_CODE[split], base], perm=perm_idx, base=base, control=int(kind == 0))
    kmin, kmax = K_RANGE[split]
    K = int(rng.integers(kmin, kmax + 1))
    if split in ("train6c", "test6c"):
        return corner_line(rng, K, [SPLIT_CODE[split], line_id])
    if split in ("train6", "test6") and rng.random() < 0.4:
        return transfer_line(rng, K, [SPLIT_CODE[split], line_id])
    if split in ("train5", "test5", "train6", "test6"):
        u = rng.random()
        mode = "bbs" if u < 0.45 else "bas" if u < 0.75 else "conwip" if u < 0.9 else "conwip_bas"
        means = random_means(rng, K)
        if rng.random() < 0.3:
            fams = [FAILURE_FAMILY] * K           # linea tipo DDX (tempo base deterministico + guasti)
        else:
            pool = list(rng.choice(ALL_FAMILIES, size=int(rng.integers(1, 4)), replace=False, p=FAM_W)) + [FAILURE_FAMILY]
            fams = random_families(rng, K, pool=pool)
        st = [random_station(rng, f, m) for f, m in zip(fams, means)]
        return dict(mode=mode, stations=st, sid=list(range(K)), buf=random_buffers5(rng, K, mode),
                    Ws=random_Ws(rng, mode, float(means.sum() / means.max())), seed_key=[SPLIT_CODE[split], line_id])
    u = rng.random()
    mode = "conwip" if u < 0.4 else "bas" if u < 0.7 else "conwip_bas"
    means = random_means(rng, K)
    fams = random_families(rng, K)
    st = [random_station(rng, f, m) for f, m in zip(fams, means)]
    return dict(mode=mode, stations=st, sid=list(range(K)), buf=random_buffers(rng, K, mode),
                Ws=random_Ws(rng, mode, float(means.sum() / means.max())), seed_key=[SPLIT_CODE[split], line_id])


# ------------------------------------------------------------------ simulazione
def run_one(task):
    split, line_id = task
    t0 = time.perf_counter()
    L = make_line(split, line_id)
    st, sid, buf, Ws = L["stations"], L["sid"], L["buf"], L["Ws"]
    K = len(st)
    t_b = max(s["mean"] for s in st)
    reps = ARGS.reps
    res = np.zeros((reps, len(Ws), 3))
    for rep in range(reps):
        seq = np.random.SeedSequence([BASE_SEED, rep] + L["seed_key"])
        children = seq.spawn(max(sid) + 1)

        def sample_fn(N, children=children):
            return np.column_stack([sample(s, N, np.random.default_rng(children[k])) for s, k in zip(st, sid)])
        out = simulate(sample_fn, t_b, buf, Ws, bbs=L["mode"] == "bbs")
        res[rep] = np.array([o[:3] for o in out])
    tq = stats.t.ppf(.975, reps - 1)
    rows = []
    for j, W in enumerate(Ws):
        th = res[:, j, 0] * t_b / 60.0           # TH / r_b
        m, sd = th.mean(), th.std(ddof=1)
        ct, wip = res[:, j, 1].mean(), res[:, j, 2].mean()
        little = float(np.max(np.abs(res[:, j, 2] - res[:, j, 0] * res[:, j, 1] / 60)))
        rows.append(dict(split=split, line_id=line_id, sample_id=f"{split}:{line_id}:{W}", mode=L["mode"], K=K, W=W,
                         t_b=t_b, W0=float(sum(s["mean"] for s in st) / t_b),
                         scv_mean=float(np.mean([s["scv"] for s in st])),
                         th_rb=m, th_sd=sd, ci_half=tq * sd / np.sqrt(reps), ci_rel=tq * sd / np.sqrt(reps) / m,
                         th_reps=th.tolist(), th_job_h=float(res[:, j, 0].mean()), ct_min=ct, wip=wip,
                         little_err=little, alpha=L.get("alpha", np.nan), perm=L.get("perm", -1),
                         base=L.get("base", -1), control=L.get("control", 0), reps=reps,
                         transfer=L.get("transfer", 0),
                         any_finite_buf=bool((buf[:-1] >= 0).any())))
    srows = []
    for i, s in enumerate(st):
        # seme legato all'IDENTITA' della stazione: nelle permutazioni le feature restano identiche
        rq = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 777, SPLIT_CODE[split]] + L["seed_key"][1:]
                                                          + [sid[i]]))
        q = quantile_features(s, rq)
        r = dict(split=split, line_id=line_id, pos=i, sid=sid[i], K=K, family=s["family"], mean=s["mean"],
                 t_rel=s["mean"] / t_b, scv=s["scv"],
                 b_up=int(buf[i - 1]) if i > 0 else UNLIMITED, b_down=int(buf[i]) if i < K - 1 else UNLIMITED,
                 params=json.dumps({k: v for k, v in s.items() if k not in ("family", "mean", "scv")}))
        r.update({f"q{k:02d}": float(q[k]) for k in range(N_QUANTILES)})
        srows.append(r)
    return rows, srows, time.perf_counter() - t0


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=list(SPLIT_CODE))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="data/v2")
    ARGS = ap.parse_args()
    if ARGS.split == "grid":
        ARGS.count = min(ARGS.count, len(GRID_ALPHAS) * len(GRID_K) - ARGS.start)
    # compila numba nel processo padre prima del fork
    run_line(np.ones((10, 2)), np.array([UNLIMITED, UNLIMITED], np.int64), 1, 0.0, 5.0)
    outdir = os.path.join(ARGS.out, ARGS.split)
    tag = f"{ARGS.start:07d}"
    if os.path.exists(os.path.join(outdir, f"stations_{tag}.parquet")):
        print(f"split={ARGS.split} start={ARGS.start}: gia' presente, salto", flush=True)
        return
    tasks = [(ARGS.split, i) for i in range(ARGS.start, ARGS.start + ARGS.count)]
    t0 = time.time()
    rows, srows, tl = [], [], []
    if ARGS.workers > 1:
        with Pool(ARGS.workers) as pool:
            it = pool.imap_unordered(run_one, tasks, chunksize=1)
            for k, (r, s, t) in enumerate(it):
                rows += r
                srows += s
                tl.append(t)
                if (k + 1) % max(1, len(tasks) // 10) == 0:
                    print(f"  {k + 1}/{len(tasks)} linee, {time.time() - t0:.0f} s", flush=True)
    else:
        for task in tasks:
            r, s, t = run_one(task)
            rows += r
            srows += s
            tl.append(t)
    os.makedirs(outdir, exist_ok=True)
    for name, data in (("samples", rows), ("stations", srows)):   # stations per ultimo: segna il chunk completo
        f = os.path.join(outdir, f"{name}_{tag}.parquet")
        pd.DataFrame(data).to_parquet(f + ".tmp", engine="pyarrow")
        os.replace(f + ".tmp", f)
    el = time.time() - t0
    D = pd.DataFrame(rows)
    print(f"split={ARGS.split} linee={len(tasks)} campioni={len(rows)} tempo={el:.1f}s "
          f"core*s per linea={np.mean(tl):.2f} (max {np.max(tl):.1f}) workers={ARGS.workers} "
          f"ci_rel mediana={100 * D.ci_rel.median():.3f}% p90={100 * D.ci_rel.quantile(.9):.3f}% "
          f"Little max={D.little_err.max():.4f}", flush=True)


if __name__ == "__main__":
    main()
