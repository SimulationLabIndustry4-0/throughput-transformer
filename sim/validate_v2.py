"""Validazione del simulatore max-plus v2 (CONWIP + BAS, finestra temporale).

1. Stessi tempi -> stessi istanti di uscita del SimPy fisico (CONWIP e buffer finiti/illimitati insieme).
2. (facoltativo) Riproduzione delle 1.750 righe saturo/FIFO di un simulatore SimPy precedente (50 repliche x W 1..35),
   ricostruendo i tempi con lo stesso seme: TH, CT e WIP devono coincidere. Il file di riferimento
   sim/riferimenti/repliche_saturo_fifo.csv non e' incluso nel repository: senza il file il confronto si salta
   (le repliche servono comunque al punto 3).
3. CONWIP 5 stazioni esponenziali da 10 min contro MVA esatta e PWC w/(w+K-1), IC 95% su 50 repliche.
4. W = 1 -> TH = 1/sum(t_i) per qualunque distribuzione; Little WIP = TH*CT/60.
5. Velocita'.
Uso: python sim/validate_v2.py
"""
from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from maxplus import END_MIN, UNLIMITED, WARM_MIN, departures, run_line  # noqa: E402
import simpy_ref  # noqa: E402

OK = True


def check(cond, msg):
    global OK
    OK &= bool(cond)
    print(("  OK   " if cond else "  ERRORE ") + msg)


def mva_esatta(n, K=5, t=10.0):
    """MVA esatta per una linea CONWIP bilanciata esponenziale di K stazioni. TH in job/h."""
    queue = np.zeros(K)
    for k in range(n):
        residence = t * (1 + queue)
        per_minute = (k + 1) / residence.sum()
        queue = per_minute * residence
    return per_minute * 60, residence.sum()


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), h


def main():
    rng = np.random.default_rng(7)
    print("== 1. max-plus vs SimPy fisico: tutti gli istanti di uscita ==")
    U = UNLIMITED
    cases = []
    for K in (3, 5, 10):
        for W in (0, 1, 3, 12):
            for bname in ("illimitati", "zero", "casuali 0-3", "misti"):
                if W == 0 and bname == "illimitati":
                    continue  # linea aperta senza limiti: degenere
                if bname == "illimitati":
                    b = np.full(K, U)
                elif bname == "zero":
                    b = np.zeros(K, np.int64)
                elif bname == "casuali 0-3":
                    b = rng.integers(0, 4, K)
                else:
                    b = np.where(rng.random(K) < .5, U, rng.integers(0, 3, K))
                cases.append((K, W, bname, np.asarray(b, np.int64)))
    worst = 0.0
    for K, W, bname, b in cases:
        for kind in ("gamma", "interi"):
            if kind == "gamma":
                p = rng.gamma(rng.uniform(.5, 3, K), 1.0, size=(1500, K)) * rng.uniform(5, 50, K)
            else:
                p = rng.integers(1, 4, size=(1500, K)).astype(float)  # molti pareggi
            D1 = departures(p, b, W)
            D2 = simpy_ref.simulate(p, b, W)
            worst = max(worst, float(np.max(np.abs(D1 - D2) / np.maximum(1, np.abs(D2)))))
    check(worst < 1e-12, f"{len(cases) * 2} casi (K 3/5/10, W 0/1/3/12, buffer illimitati/0/casuali/misti, "
                         f"gamma e interi con pareggi): errore relativo max {worst:.1e}")

    print("\n== 2. Riproduzione delle repliche di riferimento (saturo, FIFO, 50 repliche x W 1..35) ==")
    ref = {}
    fref = os.path.join(HERE, "riferimenti", "repliche_saturo_fifo.csv")   # non incluso nel repository
    if os.path.exists(fref):
        with open(fref) as f:
            for r in csv.DictReader(f):
                ref[(int(r["rep"]), int(r["card"]))] = (float(r["th"]), float(r["ct"]), float(r["wip"]))
    else:
        print("  file di riferimento assente: confronto saltato (le repliche servono al punto 3)")
    # costanti del simulatore di riferimento: WARM = 30*1440, DURATION = 4167*8*60
    assert WARM_MIN == 30 * 1440 and END_MIN == 30 * 1440 + 4167 * 8 * 60
    err = np.zeros(3)
    ths = {w: [] for w in range(1, 36)}
    t0 = time.time()
    for rep in range(50):
        seed = np.random.SeedSequence([20261118, rep])
        service_rng, _ = [np.random.default_rng(s) for s in seed.spawn(2)]
        n = int(END_MIN / 60 * 7.5)
        jobs = service_rng.exponential(10., (n, 5))
        for w in range(1, 36):
            th, ct, wip, n_out, cov = run_line(jobs, np.full(5, U, np.int64), w, WARM_MIN, END_MIN)
            assert cov
            if ref:
                r = ref[(rep, w)]
                err = np.maximum(err, np.abs(np.array([th, ct, wip]) / np.array(r) - 1))
            ths[w].append(th)
    if ref:
        check(err.max() < 1e-9, f"1.750 righe: scarto relativo max TH {err[0]:.1e}, CT {err[1]:.1e}, WIP {err[2]:.1e} "
                                f"({time.time() - t0:.1f} s)")

    print("\n== 3. CONWIP 5 x exp(10 min) contro MVA esatta e PWC (IC 95% su 50 repliche) ==")
    print("   W   TH sim [job/h]      MVA     PWC    scarto%   in IC")
    n_in = 0
    for w in range(1, 31):
        m, h = ci(ths[w])
        mva, _ = mva_esatta(w)
        pwc = 6.0 * w / (w + 4)
        inside = abs(m - mva) <= h
        n_in += inside
        if w in (1, 2, 3, 5, 10, 15, 20, 25, 30):
            print(f"  {w:2d}  {m:7.4f} ± {h:6.4f}  {mva:7.4f} {pwc:7.4f}  {100 * (m / mva - 1):+6.3f}   {'si' if inside else 'NO'}")
    check(n_in >= 26, f"MVA dentro l'IC 95% in {n_in}/30 livelli di WIP (attesi ~28,5)")
    check(max(abs(mva_esatta(w)[0] - 6 * w / (w + 4)) for w in range(1, 31)) < 1e-9,
          "MVA esatta = PWC per linea bilanciata esponenziale")

    print("\n== 4. W=1 (TH = 1/somma medie), Little, buffer finiti ==")
    K = 7
    means = rng.uniform(5, 50, K)
    alpha = 0.5
    p = rng.gamma(alpha, 1 / alpha, size=(int(END_MIN / means.sum() * 1.1) + 100, K)) * means
    th, ct, wip, n_out, cov = run_line(p, np.full(K, U, np.int64), 1, WARM_MIN, END_MIN)
    exp_th = 60 / means.sum()
    check(abs(th / exp_th - 1) < 0.01, f"K=7 sbilanciata, gamma alfa 0,5, W=1: TH {th:.5f} vs 1/somma {exp_th:.5f} "
                                       f"({100 * (th / exp_th - 1):+.2f}%)")
    check(abs(wip - 1) < 1e-9, f"W=1: WIP integrato = {wip:.12f}")
    worst_little = 0.0
    for W, b in ((5, np.full(K, U)), (12, rng.integers(0, 3, K)), (0, rng.integers(0, 4, K))):
        N = int(END_MIN / means.max() * 1.05) + W + 2000
        p = rng.gamma(alpha, 1 / alpha, size=(N, K)) * means
        th, ct, wip, n_out, cov = run_line(p, np.asarray(b, np.int64), W, WARM_MIN, END_MIN)
        worst_little = max(worst_little, abs(wip - th * ct / 60))
        print(f"   W={W:2d} buffer={np.asarray(b).tolist()}: TH/r_b={th * means.max() / 60:.4f} WIP={wip:.4f} TH*CT/60={th * ct / 60:.4f} coperto={cov}")
        if W:
            check(abs(wip - W) < 1e-6, f"CONWIP W={W}: WIP integrato {wip:.6f} = W")
    check(worst_little < 0.02, f"Little: |WIP - TH*CT/60| max {worst_little:.4f} pezzi (effetti di bordo)")

    print("\n== 5. Velocita' (1 core) ==")
    for K in (5, 10, 15):
        p = rng.exponential(10.0, size=(300_000, K))
        run_line(p[:1000], np.full(K, U, np.int64), 5, 0.0, 1e9)
        t0 = time.perf_counter()
        th, ct, wip, n_out, cov = run_line(p, np.full(K, U, np.int64), 10, 0.0, 1e12)
        dt = time.perf_counter() - t0
        print(f"   K={K:2d}: {300_000 / dt / 1e6:5.1f} M pezzi/s, {300_000 * K / dt / 1e6:5.0f} M pezzi-stazione/s; "
              f"una replica di 33.336 h a t_b=10 min (~205k pezzi) in {205_000 / (300_000 / dt) * 1000:.0f} ms")

    print("\nESITO:", "TUTTO OK" if OK else "CI SONO ERRORI")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
