"""Scenario camme: frontiere dei metodi, verifica delle soluzioni del Transformer con simulazione e valutazione finale indipendente.

Per ogni metodo X (cammini greedy in gpu_<TH_MODEL>.json, saa_M*_*.json, mfm_*.json, ddx_*.json), obiettivo T e numero u di
macchine migliorate: B_X(S, T) = budget del primo passo del cammino in cui X stima TH >= T; il progetto di X per (T, u)
e' la configurazione S con |S| = u e B minimo (a pari B, stima piu' alta).
Transformer + verifica: per (T, u) le 3 configurazioni con B minimo; per ciascuna si simulano i punti del cammino attorno
al passo scelto (da -6 a +10; R_VER repliche x M_VER pezzi, seme 20261130) e si prende il primo che raggiunge T in
simulazione; poi la configurazione con il budget verificato minimo.
Valutazione finale: tutti i progetti distinti simulati con R_FIN repliche x M_FIN pezzi, seme 20261131, numeri
casuali comuni fra i progetti della stessa configurazione. Uscita: results/caso_buffer/scenario/finale.json.
Uso: python caso_buffer/scenario/finale.py --saa 10000 [--workers 46]
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from camme import TARGETS  # noqa: E402
from cpu import th_h  # noqa: E402
from greedy import first_reach  # noqa: E402
from simula import sample_times, th_alloc  # noqa: E402

OUT = "results/caso_buffer/scenario"
# modello del Transformer (variabile d'ambiente TH_MODEL, default v6c = modello finale): cammini da gpu_<MODEL>.json,
# metodo "<MODEL>", uscita di default finale.json per il modello finale e finale_<MODEL>.json per gli altri
MODEL = os.environ.get("TH_MODEL", "v6c")
SEED_VER, SEED_FIN = 20261130, 20261131


def load_runs(pattern):
    runs, meta = {}, []
    for f in sorted(glob.glob(os.path.join(OUT, pattern))):
        d = json.load(open(f))
        meta.append(dict(file=os.path.basename(f), wall_s=d.get("wall_s", d.get("t_total_s"))))
        for r in d["runs"]:
            runs[r["name"]] = r
    return runs, meta


def frontier(runs, insts, T, topn=1):
    """{u: [(B, -val, name, idx), ...]} ordinati, primi topn."""
    out = {}
    for inst in insts:
        r = runs.get(inst["name"])
        if r is None:
            continue
        i = first_reach(r["vals"], T)
        if i is None:
            continue
        B = int(np.sum(r["path"][i]))
        out.setdefault(inst["u"], []).append((B, -r["vals"][i], inst["name"], i))
    return {u: sorted(v)[:topn] for u, v in out.items()}


def _sim_task(task):
    inst, A, M, seed, rep = task
    t0 = time.perf_counter()
    v = th_h(inst, sample_times(inst, M, seed, rep), np.asarray(A))
    return inst["name"], rep, v, time.perf_counter() - t0


def simulate(pool, insts, designs, M, seed, reps):
    """designs: {name: [alloc, ...]} -> {name: array (reps, n)}, core*s, parete."""
    t0 = time.time()
    tasks = [(insts[nm], A, M, seed, rep) for nm, A in designs.items() for rep in range(reps)]
    out = {nm: np.zeros((reps, len(A))) for nm, A in designs.items()}
    core = 0.0
    for nm, rep, v, t in pool.imap_unordered(_sim_task, tasks, chunksize=1):
        out[nm][rep] = v
        core += t
    return out, core, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saa", default="", help="M (in migliaia) delle ricerche SAA da includere, separati da virgole")
    ap.add_argument("--workers", type=int, default=46)
    ap.add_argument("--verify", default=f"{MODEL},saa1000k,saa20000k,mfm,ddx", help="metodi da verificare lungo il cammino")
    ap.add_argument("--ver-reps", type=int, default=10)
    ap.add_argument("--ver-M", type=int, default=2_000_000)
    ap.add_argument("--fin-reps", type=int, default=50)
    ap.add_argument("--fin-M", type=int, default=4_000_000)
    ap.add_argument("--out", default="finale.json" if MODEL == "v6c" else f"finale_{MODEL}.json", help="nome del file di uscita in results/caso_buffer/scenario")
    ap.add_argument("--solo-verifica", action="store_true",
                    help="si ferma dopo la verifica: costo AUTONOMO della verifica dei metodi in --verify")
    a = ap.parse_args()
    th_alloc(np.ones((10, 3)), np.array([2, 2], np.int64), True)
    D = json.load(open(os.path.join(OUT, "istanze.json")))
    insts = {x["name"]: x for x in D["instances"]}
    L = D["instances"]
    print(f"finale: modello {MODEL}, cammini gpu_{MODEL}.json, uscita {a.out}, verifica {a.verify}", flush=True)
    methods = {MODEL: load_runs(f"gpu_{MODEL}.json")}
    for m in [x for x in a.saa.split(",") if x]:
        methods[f"saa{m}k"] = load_runs(f"saa_M{m}k_*.json")
    for m in ("mfm", "ddx"):
        if glob.glob(os.path.join(OUT, f"{m}_*.json")):
            methods[m] = load_runs(f"{m}_*.json")
    res = dict(targets=TARGETS, methods={k: v[1] for k, v in methods.items()}, designs={}, cfg=vars(a))
    vmeth = [m for m in a.verify.split(",") if m in methods]
    with Pool(a.workers) as pool:
        # --- verifica: per ogni metodo e candidato, ricerca esponenziale e bisezione lungo il cammino del metodo (punti
        # annidati, TH quasi monotono), simulando i punti con numeri casuali comuni dentro la configurazione
        cand = []
        for m in vmeth:
            runs = methods[m][0]
            for T in TARGETS:
                for u, lst in frontier(runs, L, T, topn=3).items():
                    for B, _, nm, i in lst:
                        cand.append(dict(m=m, T=T, u=u, nm=nm, i=i, n=len(runs[nm]["path"]), lo=None, hi=None, step=2))
        cache, t0, rounds = {}, time.time(), 0
        core_m = {m: 0.0 for m in vmeth}
        npts_m = {m: 0 for m in vmeth}

        def probe(c):
            """prossimo punto da simulare per il candidato c (None se deciso). lo: ultimo < T, hi: primo >= T."""
            if c["lo"] is not None and c["hi"] is not None:
                return (c["lo"] + c["hi"]) // 2 if c["hi"] - c["lo"] > 1 else None
            if c["lo"] is None and c["hi"] is None:
                return c["i"]
            if c["hi"] is None:                       # sotto l'obiettivo: avanti, passo raddoppiato
                j = min(c["lo"] + c["step"], c["n"] - 1)
                return None if j == c["lo"] else j
            j = max(c["hi"] - c["step"], 0)           # sopra: indietro
            return None if j == c["hi"] else j
        while True:
            todo = {}
            for c in cand:
                j = probe(c)
                if j is not None and (c["m"], c["nm"], j) not in cache:
                    todo.setdefault((c["m"], c["nm"]), set()).add(j)
            if not todo:
                # aggiorna gli stati con la cache; se nessun candidato ha punti nuovi da chiedere, si chiude
                changed = False
                for c in cand:
                    j = probe(c)
                    if j is None:
                        continue
                    changed = True
                    if cache[(c["m"], c["nm"], j)] >= c["T"]:
                        c["hi"] = j
                    else:
                        c["lo"] = j
                    if c["lo"] is None or c["hi"] is None:
                        c["step"] *= 2
                if not changed:
                    break
                continue
            A, back = {}, {}
            for (m, nm), js in todo.items():
                for j in sorted(js):
                    back.setdefault(nm, []).append((m, j))
                    A.setdefault(nm, []).append(methods[m][0][nm]["path"][j])
            sim, core, _ = simulate(pool, insts, A, a.ver_M, SEED_VER, a.ver_reps)
            rounds += 1
            for nm, lst in back.items():
                cpp = core / sum(len(v) for v in back.values())       # core*s ripartiti per punto
                for k, (m, j) in enumerate(lst):
                    cache[(m, nm, j)] = float(sim[nm][:, k].mean())
                    core_m[m] += cpp
                    npts_m[m] += 1
        wall_ver = time.time() - t0
        print(f"verifica: {len(cache)} punti in {rounds} turni, {wall_ver:.0f} s, {sum(core_m.values()):.0f} core*s", flush=True)
        ver = {}
        for c in cand:
            if c["hi"] is None:
                continue
            j = c["hi"]
            key = (c["m"], c["T"], c["u"])
            B = int(np.sum(methods[c["m"]][0][c["nm"]]["path"][j]))
            if key not in ver or B < ver[key][0]:
                ver[key] = (B, c["nm"], j)
        res["verify"] = dict(core_s=core_m, n_points=npts_m, wall_s=wall_ver, reps=a.ver_reps, M=a.ver_M,
                             seed=SEED_VER, rounds=rounds,
                             cand=[{k: c[k] for k in ("m", "T", "u", "nm", "i", "hi", "lo")} for c in cand])
        if a.solo_verifica:
            res["verify"]["ver"] = {f"{m}|{T}|{u}": [int(v[0]), v[1], int(v[2])] for (m, T, u), v in ver.items()}
            json.dump(res, open(os.path.join(OUT, a.out), "w"))
            return
        # --- progetti di tutti i metodi
        designs = []
        for mname, (runs, _) in methods.items():
            for T in TARGETS:
                for u, lst in frontier(runs, L, T).items():
                    B, nv, nm, i = lst[0]
                    designs.append(dict(method=mname, T=T, u=u, name=nm, step=i, B=B, est=-nv,
                                        alloc=runs[nm]["path"][i]))
        # ricerca "a poche alternative": macchine migliorate in ordine di efficienza crescente (8 configurazioni annidate),
        # con la SAA a fedelta' piu' alta
        saa_keys = [k for k in methods if k.startswith("saa")]
        if saa_keys:
            mk = max(saa_keys, key=lambda k: int(k[3:-1].split("r")[0]))
            runs = methods[mk][0]
            order = sorted(D["elig"], key=lambda i: L[0]["r"][i] / (L[0]["r"][i] + L[0]["p"][i]))
            res["nested_order"] = order
            for u in range(len(order) + 1):
                S = sorted(order[:u])
                nm = "S" + "".join(map(str, S)) if S else "S-"
                if nm not in runs:
                    continue
                for T in TARGETS:
                    i = first_reach(runs[nm]["vals"], T)
                    if i is not None:
                        designs.append(dict(method=mk + "-nested", T=T, u=u, name=nm, step=i,
                                            B=int(np.sum(runs[nm]["path"][i])), est=float(runs[nm]["vals"][i]),
                                            alloc=runs[nm]["path"][i]))
        for (m, T, u), (B, nm, j) in ver.items():
            runs = methods[m][0]
            designs.append(dict(method=m + "+ver", T=T, u=u, name=nm, step=j, B=B, est=float(runs[nm]["vals"][j]),
                                alloc=runs[nm]["path"][j]))
        # buffer pubblicati (41 -> 40), configurazione senza miglioramenti: riferimento
        designs.append(dict(method="fonte", T=0.0, u=0, name="S-", step=-1, B=int(np.sum(D["N_src"])), est=float("nan"),
                            alloc=D["N_src"]))
        # --- valutazione finale
        uniq = {}
        for d in designs:
            uniq.setdefault(d["name"], [])
            if d["alloc"] not in uniq[d["name"]]:
                uniq[d["name"]].append(d["alloc"])
        sim, core_fin, wall_fin = simulate(pool, insts, uniq, a.fin_M, SEED_FIN, a.fin_reps)
        print(f"finale: {sum(len(v) for v in uniq.values())} progetti, {wall_fin:.0f} s, {core_fin:.0f} core*s", flush=True)
        for d in designs:
            k = uniq[d["name"]].index(d["alloc"])
            x = sim[d["name"]][:, k]
            d.update(sim=float(x.mean()), se=float(x.std(ddof=1) / np.sqrt(len(x))))
        res["designs"] = designs
        res["final"] = dict(core_s=core_fin, wall_s=wall_fin, reps=a.fin_reps, M=a.fin_M, seed=SEED_FIN,
                            sims={nm: dict(allocs=uniq[nm], sim=sim[nm].tolist()) for nm in uniq})
    json.dump(res, open(os.path.join(OUT, a.out), "w"))
    for T in TARGETS:
        print("obiettivo", T)
        for d in sorted([d for d in designs if d["T"] == T], key=lambda d: (d["u"], d["method"])):
            print(f"  u {d['u']} {d['method']:7s} {d['name']:10s} B {d['B']:4d} stima {d['est']:.2f} "
                  f"sim {d['sim']:.2f} +/- {1.96 * d['se']:.2f} {'OK' if d['sim'] >= T else 'NO'}")


if __name__ == "__main__":
    main()
