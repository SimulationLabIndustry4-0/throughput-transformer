"""Studio, parte CPU per UNA istanza (46 worker): verifica della shortlist del surrogato con
simulazione, ricerca locale con simulazione SAA a piu' fedelta', ricerca con la DDX (linee transfer), valutazione
finale indipendente di tutte le soluzioni con numeri casuali comuni.
Semi: shortlist 20261124, SAA 20261125 + partenza (la rifinitura b2 usa 20261125, come la SAA dall'uniforme), valutazione
finale 20261126; pilota 20261123. ATTENZIONE: la SAA con partenza 1 usa 20261125 + 1 = 20261126,
lo stesso seme della valutazione finale, sulla replica 0. Le due serie coincidono solo nei primi M pezzi della replica 0
della valutazione finale, che ne scarta i primi 200k come warm-up: sovrapposizione nulla per M <= 200k, 50k pezzi su
1,8M misurati in 1 replica su 40 per M = 250k (la SAA a 1M usa solo la partenza 0). Effetto trascurabile, ma dichiarato.
Le soluzioni del Transformer (gpu_<istanza>.json di studio_gpu.py, modello finale) hanno le chiavi v6, v6_p0..p2, v6+sim, v6+saa.
Uso: python caso_buffer/studio_cpu.py --idx 0
Uscita: results/caso_buffer/studio/cpu_<istanza>.json."""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ricerca import local_search  # noqa: E402
from simula import th_alloc  # noqa: E402
from valutatori import DDXEval, SimEval  # noqa: E402

OUT = "results/caso_buffer/studio"
SEED_SHORT, SEED_SAA, SEED_FINAL = 20261124, 20261125, 20261126


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, required=True)
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--short-reps", type=int, default=4)
    ap.add_argument("--short-M", type=int, default=500_000)
    ap.add_argument("--saa-M", default="10000,50000,250000,1000000")
    ap.add_argument("--saa-starts", default="2,2,2,1", help="partenze per ogni fedelta' (prime n di inst['starts'])")
    ap.add_argument("--polish-M", type=int, default=250_000, help="b2: rifinitura SAA dalla soluzione del Transformer")
    ap.add_argument("--ddx-starts", type=int, default=1)
    ap.add_argument("--final-reps", type=int, default=40)
    ap.add_argument("--final-M", type=int, default=2_000_000)
    ap.add_argument("--skip-saa-above", type=float, default=4 * 3600, help="salta fedelta' piu' alte se la ricerca supera s")
    a = ap.parse_args()
    th_alloc(np.ones((10, 3)), np.array([2, 2], np.int64), True)
    inst = json.load(open(os.path.join(OUT, "istanze.json")))[a.idx]
    nm, lo, hi = inst["name"], inst["lo"], inst["hi"]
    G = json.load(open(os.path.join(OUT, f"gpu_{nm}.json")))
    res = dict(name=nm, cfg=vars(a))
    fout = os.path.join(OUT, f"cpu_{nm}.json")

    def save():
        json.dump(res, open(fout + ".tmp", "w"))
        os.replace(fout + ".tmp", fout)
    sols = {"uniforme": inst["starts"][0], "v6": G["best"]}
    for i, r in enumerate(G["runs"]):
        sols[f"v6_p{i}"] = r["alloc"]

    # (b) shortlist del surrogato verificata con simulazione
    t0 = time.time()
    E = SimEval(inst, a.short_M, SEED_SHORT, a.short_reps, a.workers)
    v = E(np.array(G["shortlist"]))
    E.close()
    res["shortlist"] = dict(sim=v.tolist(), wall_s=time.time() - t0, core_s=E.core_s, pick=int(np.argmax(v)))
    sols["v6+sim"] = G["shortlist"][int(np.argmax(v))]
    print(nm, f"shortlist: scelta {int(np.argmax(v))} di {len(v)}, {time.time() - t0:.0f} s, {E.core_s:.0f} core*s", flush=True)

    # (b2) rifinitura: ricerca SAA dalla soluzione del Transformer, stesso campione (seme) della ricerca SAA dall'uniforme a pari M
    t0 = time.time()
    E = SimEval(inst, a.polish_M, SEED_SAA, 1, a.workers)
    tr = []
    r = local_search(E, G["best"], lo, hi, trace=tr)
    E.close()
    r.update(M=a.polish_M, wall_s=time.time() - t0, core_s=E.core_s, trace=tr)
    res["polish"] = r
    sols["v6+saa"] = r["alloc"]
    res["sols"] = sols
    save()
    print(nm, f"rifinitura SAA M {a.polish_M} dal Transformer: f {r['f']:.4f} valutazioni {r['n_eval']} iterazioni {r['it']} "
          f"{r['wall_s']:.0f} s {r['core_s']:.0f} core*s", flush=True)

    # ricerca con simulazione SAA a piu' fedelta'
    res["saa"] = []
    for M, ns in zip(map(int, a.saa_M.split(",")), map(int, a.saa_starts.split(","))):
        for s in range(ns):
            t0 = time.time()
            E = SimEval(inst, M, SEED_SAA + s, 1, a.workers)
            tr = []
            r = local_search(E, inst["starts"][s], lo, hi, trace=tr)
            E.close()
            r.update(M=M, start=s, wall_s=time.time() - t0, core_s=E.core_s, trace=tr)
            res["saa"].append(r)
            sols[f"sim{M // 1000}k_p{s}"] = r["alloc"]
            save()
            print(nm, f"SAA M {M} partenza {s}: f {r['f']:.4f} valutazioni {r['n_eval']} {r['wall_s']:.0f} s "
                  f"{r['core_s']:.0f} core*s", flush=True)
        if max(x["wall_s"] for x in res["saa"] if x["M"] == M) > a.skip_saa_above:
            print(nm, f"fedelta' successive saltate (M {M} oltre {a.skip_saa_above:.0f} s)", flush=True)
            break

    # ricerca con la DDX
    if inst["kind"] == "transfer":
        res["ddx"] = []
        for s in range(a.ddx_starts):
            t0 = time.time()
            E = DDXEval(inst, a.workers)
            tr = []
            r = local_search(E, inst["starts"][s], lo, hi, trace=tr)
            E.close()
            r.update(start=s, wall_s=time.time() - t0, core_s=E.core_s, nonconv=E.n_nonconv, trace=tr)
            res["ddx"].append(r)
            sols[f"ddx_p{s}"] = r["alloc"]
            save()
            print(nm, f"DDX partenza {s}: f {r['f']:.4f} valutazioni {r['n_eval']} {r['wall_s']:.0f} s "
                  f"{r['core_s']:.0f} core*s, non convergenti {E.n_nonconv}", flush=True)

    # valutazione finale indipendente, numeri casuali comuni tra tutte le soluzioni
    names = list(sols)
    A = np.array([sols[k] for k in names])
    t0 = time.time()
    F = np.zeros((a.final_reps, len(A)))
    # una replica per worker: ogni worker genera la sua matrice dei tempi (seme, replica) e valuta tutte le soluzioni
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        for rep, v in pool.imap_unordered(_final, [(inst, a.final_M, rep, A) for rep in range(a.final_reps)]):
            F[rep] = v
    res["final"] = dict(names=names, allocs=A.tolist(), sim=F.tolist(), wall_s=time.time() - t0,
                        reps=a.final_reps, M=a.final_M, seed=SEED_FINAL)
    m = F.mean(0)
    print(nm, "valutazione finale:", {k: round(float(x), 4) for k, x in zip(names, m)}, f"{time.time() - t0:.0f} s", flush=True)
    res["sols"] = sols
    save()


def _final(task):
    from simula import sample_times, th_rb
    inst, M, rep, A = task
    return rep, th_rb(inst, sample_times(inst, M, SEED_FINAL, rep), A)


if __name__ == "__main__":
    main()
