"""Scenario camme, parte CPU. Modalita':

  pilota  simula punti del cammino del Transformer di ogni configurazione (un punto ogni --every passi), R repliche x M pezzi a
          numeri casuali comuni dentro la configurazione; DDX e MFM su 5 punti per configurazione (errore e tempo).
          -> pilota.json
  saa     cammino greedy guidato dalla simulazione (un campione di M pezzi, numeri casuali comuni fra le mosse),
          una configurazione per worker, configurazioni --part i/n.  -> saa_M<M>_<i>.json
  ana     cammino greedy guidato da DDX o MFM (--method), una configurazione per worker. -> <method>_<i>.json
          (--solver chiusa|numerica: blocco a due macchine; --out-dir, --out-name per non sovrascrivere le corse
          storiche, fatte con il blocco numerico)

Semi: pilota 20261128, SAA 20261129 (verifica 20261130 e valutazione finale 20261131 in finale.py).
TH sempre in pezzi/ora (tau = 1 min). Tempi: core*s = somma dei tempi dei worker; parete del job.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "model")]
from camme import TAU, TARGETS  # noqa: E402
from greedy import greedy_path  # noqa: E402
from simula import sample_times, th_alloc, th_many  # noqa: E402

OUT = "results/caso_buffer/scenario"
# modello del Transformer per il pilota (variabile d'ambiente TH_MODEL, default v6c = modello finale): cammini da
# gpu_<MODEL>.json, uscite pilota.json / pilota_ana.json per il modello finale, pilota_<MODEL>.json / pilota_ana_<MODEL>.json
# per gli altri
MODEL = os.environ.get("TH_MODEL", "v6c")
SUF = "" if MODEL == "v6c" else f"_{MODEL}"
SEED_PIL, SEED_SAA = 20261128, 20261129
H = 60.0 / TAU


def load():
    return json.load(open(os.path.join(OUT, "istanze.json")))


def th_h(inst, Tm, A):
    """TH in pezzi/ora per le allocazioni A sulla matrice dei tempi Tm (cicli)."""
    caps = np.ascontiguousarray(np.asarray(A, np.int64).reshape(-1, inst["k"] - 1))
    return th_many(Tm, caps, True) * H


# ---------------------------------------------------------------- pilota
def _pil_sim(task):
    inst, A, M, rep = task
    t0 = time.perf_counter()
    v = th_h(inst, sample_times(inst, M, SEED_PIL, rep), A)
    return inst["name"], rep, v, time.perf_counter() - t0


def _pil_ana(task):
    import baseline_ddx as X
    import baseline_mfm as F
    inst, a = task
    t0 = time.perf_counter()
    d = X.ddx(inst["r"], inst["p"], a)
    t1 = time.perf_counter()
    m = F.mfm(inst["r"], inst["p"], a)
    t2 = time.perf_counter()
    return inst["name"], list(a), d["E"] * H, bool(d["conv"]), t1 - t0, m["E"] * H, bool(m["conv"]), t2 - t1


def pilota(a):
    D = load()
    G = {r["name"]: r for r in json.load(open(os.path.join(OUT, f"gpu_{MODEL}.json")))["runs"]}
    tasks, pts, ana = [], {}, []
    for inst in D["instances"]:
        g = G[inst["name"]]
        n = len(g["path"])
        idx = sorted(set(list(range(0, n, a.every)) + [n - 1]))
        pts[inst["name"]] = idx
        A = np.array(g["path"])[idx]
        tasks += [(inst, A, a.M, rep) for rep in range(a.reps)]
        for j in sorted(set(np.linspace(0, n - 1, 5).astype(int))):
            ana.append((inst, g["path"][j]))
    t0 = time.time()
    sim = {k: np.zeros((a.reps, len(v))) for k, v in pts.items()}
    core = 0.0
    with Pool(a.workers) as pool:
        for nm, rep, v, t in pool.imap_unordered(_pil_sim, tasks, chunksize=1):
            sim[nm][rep] = v
            core += t
        wall_sim = time.time() - t0
        print(f"pilota: simulazione {wall_sim:.0f} s, {core:.0f} core*s", flush=True)
        t0 = time.time()
        A_out = list(pool.imap_unordered(_pil_ana, ana, chunksize=1))
    wall_ana = time.time() - t0
    json.dump(dict(points=pts, sim={k: v.tolist() for k, v in sim.items()}, M=a.M, reps=a.reps, seed=SEED_PIL,
                   wall_sim_s=wall_sim, core_sim_s=core, wall_ana_s=wall_ana,
                   ana=[dict(name=x[0], alloc=x[1], ddx=x[2], ddx_conv=x[3], ddx_s=x[4], mfm=x[5], mfm_conv=x[6],
                             mfm_s=x[7]) for x in A_out]),
              open(os.path.join(OUT, f"pilota{SUF}.json"), "w"))
    print(f"pilota: DDX/MFM su {len(ana)} punti, {wall_ana:.0f} s", flush=True)


def pilota_ana(a):
    """DDX e MFM su TUTTI i punti simulati del pilota (stesse allocazioni). -> pilota_ana.json"""
    D = load()
    insts = {x["name"]: x for x in D["instances"]}
    G = {r["name"]: r for r in json.load(open(os.path.join(OUT, f"gpu_{MODEL}.json")))["runs"]}
    P = json.load(open(os.path.join(OUT, f"pilota{SUF}.json")))
    tasks = [(insts[nm], G[nm]["path"][i]) for nm, idx in P["points"].items() for i in idx]
    t0 = time.time()
    with Pool(a.workers) as pool:
        out = list(pool.imap(_pil_ana, tasks, chunksize=4))
    json.dump(dict(points=P["points"], wall_s=time.time() - t0,
                   ana=[dict(name=x[0], alloc=x[1], ddx=x[2], ddx_conv=x[3], ddx_s=x[4], mfm=x[5], mfm_conv=x[6],
                             mfm_s=x[7]) for x in out]),
              open(os.path.join(OUT, f"pilota_ana{SUF}.json"), "w"))
    print(f"pilota_ana: {len(out)} punti, {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- ricerche greedy (una configurazione per worker)
def _saa_one(task):
    inst, M, extra, srep = task
    t0 = time.perf_counter()
    Tm = sample_times(inst, M, SEED_SAA, srep).astype(np.float32 if M > 3_000_000 else np.float64)
    t_gen = time.perf_counter() - t0
    g = greedy_path(lambda X: th_h(inst, Tm, X), inst["k"] - 1, inst["lo"], inst["hi"], max(TARGETS), extra)
    g.update(name=inst["name"], core_s=time.perf_counter() - t0, gen_s=t_gen)
    return g


def _ana_one(task):
    import baseline_ddx as X
    import baseline_mfm as F
    inst, method, extra, solver = task
    fn = X.ddx if method == "ddx" else F.mfm
    stats = dict(nonconv=0)

    def f(A):
        out = []
        for a in A:
            d = fn(inst["r"], inst["p"], [int(x) for x in a], solver=solver)
            stats["nonconv"] += not d["conv"]
            out.append(d["E"] * H)
        return np.array(out)
    t0 = time.perf_counter()
    g = greedy_path(f, inst["k"] - 1, inst["lo"], inst["hi"], max(TARGETS), extra)
    g.update(name=inst["name"], core_s=time.perf_counter() - t0, nonconv=stats["nonconv"])
    return g


def search(a):
    D = load()
    i, n = map(int, a.part.split("/"))
    insts = D["instances"][i::n]
    if a.mode == "saa":
        th_alloc(np.ones((10, 3), np.float32), np.array([2, 2], np.int64), True)
        # campione SAA: replica a.srep del seme SAA (0 = campione principale; 1, 2, ... = campioni indipendenti)
        tag = f"saa_M{a.M // 1000}k_{i}" if a.srep == 0 else f"saa_M{a.M // 1000}r{a.srep}k_{i}"
        tasks, fn = [(x, a.M, a.extra, a.srep) for x in insts], _saa_one
    else:
        tasks, fn, tag = [(x, a.method, a.extra, a.solver) for x in insts], _ana_one, f"{a.method}_{i}"
    if a.out_name:                                  # nome del file di uscita (senza .json), per non sovrascrivere
        tag = a.out_name.format(method=a.method, i=i)
    out_dir = a.out_dir or OUT
    os.makedirs(out_dir, exist_ok=True)
    # le configurazioni piu' costose (meno miglioramenti: cammini piu' lunghi) per prime
    tasks.sort(key=lambda t: t[0]["u"])
    t0 = time.time()
    res = []
    with Pool(min(a.workers, len(tasks))) as pool:
        for g in pool.imap_unordered(fn, tasks, chunksize=1):
            res.append(g)
            print(tag, g["name"], f"passi {len(g['path']) - 1} valutazioni {g['n_eval']} {g['core_s']:.0f} core*s "
                  f"TH finale {g['vals'][-1]:.2f}", flush=True)
            json.dump(dict(runs=res, wall_s=time.time() - t0, cfg=vars(a)), open(os.path.join(out_dir, tag + ".json"), "w"))
    print(tag, f"parete {time.time() - t0:.0f} s, {sum(g['core_s'] for g in res):.0f} core*s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pilota", "pilota_ana", "saa", "ana"])
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--M", type=int, default=2_000_000)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--srep", type=int, default=0, help="saa: indice del campione (replica del seme SAA)")
    ap.add_argument("--method", default="mfm", choices=["ddx", "mfm"])
    ap.add_argument("--extra", type=int, default=12, help="passi oltre l'obiettivo piu' alto")
    ap.add_argument("--solver", default="chiusa", choices=["chiusa", "numerica"],
                    help="ana: blocco a due macchine di DDX/MFM (forma chiusa, dal 04/12/2026, o catena numerica)")
    ap.add_argument("--out-dir", default=None, help="cartella delle uscite di saa/ana (default results/caso_buffer/scenario)")
    ap.add_argument("--out-name", default=None, help="nome del file di saa/ana senza .json; {method} e {i} sostituiti")
    a = ap.parse_args()
    th_alloc(np.ones((10, 3)), np.array([2, 2], np.int64), True)
    if a.mode == "ana":                             # compila i blocchi (numba) prima che il pool si divida
        import baseline_ddx as X
        import baseline_mfm as F
        X.ddx([.2, .2, .2], [.05, .1, .1], [5, 2], solver=a.solver)
        F.mfm([.2, .3, .2], [.05, .1, .1], [5, 4], solver=a.solver)
    if a.mode.startswith("pilota"):
        print(f"{a.mode}: modello {MODEL}, cammini gpu_{MODEL}.json, uscita pilota{SUF}.json", flush=True)
    if a.mode == "pilota":
        pilota(a)
    elif a.mode == "pilota_ana":
        pilota_ana(a)
    else:
        search(a)


if __name__ == "__main__":
    main()
