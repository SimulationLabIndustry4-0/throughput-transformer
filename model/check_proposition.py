"""Check Proposition 1 (Section 3.3) on 400 transfer lines of 3 to 40 machines.

Compare every departure time over 20,000 parts per line. Both simulators use the
same Bernoulli failure F and geometric repair time G (support 1, 2, ...) per
part and station. In the cycle simulation an operational machine can fail only
when it can work, using the buffer levels at the end of the preceding cycle.
It completes the part in the repair cycle. The BBS recursion uses T = 1 + F*G.
The two negative controls change a buffer capacity or shorten a repair by one cycle.

Run python3 model/check_proposition.py to write results/check_proposition.txt.
"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
from guasti import bbs_departures


@njit(cache=True)
def slotted_paths(F, G, N, M):
    """Return departure cycles D[m, i] and the count of repairs completed while unable to work."""
    k = F.shape[1]
    n = np.zeros(k + 1, np.int64)        # n[i] = buffer a monte della macchina i (n[0], n[k] inutilizzati)
    up = np.ones(k, np.int64)
    rem = np.zeros(k, np.int64)          # cicli di fermo residui
    used = np.zeros(k, np.int64)         # 1 se l'esito del guasto del pezzo corrente e' gia' stato letto
    part = np.zeros(k, np.int64)         # pezzo corrente della macchina i
    D = np.zeros((M, k))
    bad = 0
    t = 0
    while part[k - 1] < M:
        nn = n.copy()
        for i in range(k):
            if part[i] >= M:
                continue
            can = (n[i] > 0 if i > 0 else True) and (n[i + 1] < N[i] if i < k - 1 else True)
            work = False
            if up[i] == 1:
                if can:
                    if used[i] == 0 and F[part[i], i] == 1:
                        used[i] = 1
                        up[i] = 0
                        rem[i] = G[part[i], i]
                    else:
                        work = True
            else:
                rem[i] -= 1
                if rem[i] == 0:
                    up[i] = 1
                    work = can
                    if not can:
                        bad += 1
            if work:
                D[part[i], i] = t + 1
                part[i] += 1
                used[i] = 0
                if i > 0:
                    nn[i] -= 1
                if i < k - 1:
                    nn[i + 1] += 1
        n = nn
        t += 1
    return D, bad


def check():
    rng = np.random.default_rng([20261123, 3])
    n_lines, M = 400, 20_000
    print(f"Proposizione 1 traiettoria per traiettoria: {n_lines} linee, {M:,} pezzi per linea, stesse estrazioni F, G per pezzo")
    print("k uniforme 3-40; N_i log-uniforme intero 2-30 (10% delle linee con N_i = 1-2); r log-uniforme 0,01-0,5; e uniforme 0,6-0,99;")
    print("meta' delle linee omogenee. Confronto esatto di tutti i D_i(m) (k x M istanti per linea).\n")
    n_ok, n_eq, worst, bad_tot, tot_cmp = 0, 0, 0.0, 0, 0
    ks, Ns = [], []
    for L in range(n_lines):
        k = int(rng.integers(3, 41))
        hom = rng.random() < 0.5
        if rng.random() < 0.1:
            N = rng.integers(1, 3, k - 1)
        else:
            N = np.round(np.exp(rng.uniform(np.log(2), np.log(30), k - 1))).astype(np.int64)
        r = np.exp(rng.uniform(np.log(0.01), np.log(0.5), k))
        e = rng.uniform(0.6, 0.99, k)
        if hom:
            N[:] = N[0]
            r[:] = r[0]
            e[:] = e[0]
        p = r * (1 - e) / e
        F = (rng.random((M, k)) < p).astype(np.int64)
        G = rng.geometric(r, (M, k)).astype(np.int64)
        Da, bad = slotted_paths(F, G, N.astype(np.int64), M)
        Db = bbs_departures(1.0 + F * G, N.astype(np.int64))
        diff = float(np.abs(Da - Db).max())
        n_eq += diff == 0
        worst = max(worst, diff)
        bad_tot += bad
        tot_cmp += M * k
        ks.append(k)
        Ns.extend(N.tolist())
        if diff != 0 and n_ok < 5:
            n_ok += 1
            print(f"  linea {L}: k {k}, max |D_a - D_b| = {diff}")
    print(f"linee con istanti di uscita identici: {n_eq} / {n_lines}; max |differenza| = {worst:g} cicli")
    print(f"istanti confrontati: {tot_cmp:,}; riparazioni in un ciclo senza lavoro possibile: {bad_tot}")
    print(f"k da {min(ks)} a {max(ks)} (mediana {int(np.median(ks))}); N_i da {min(Ns)} a {max(Ns)}")
    # controllo di sensibilita': una convenzione sbagliata DEVE rompere l'uguaglianza (il test non e' banale)
    k, M2 = 5, 5000
    N = np.full(k - 1, 3, np.int64)
    p, r = np.full(k, 0.02), np.full(k, 0.1)
    F = (rng.random((M2, k)) < p).astype(np.int64)
    G = rng.geometric(r, (M2, k)).astype(np.int64)
    Da, _ = slotted_paths(F, G, N, M2)
    Dw = bbs_departures(1.0 + F * G, N - 1)           # capacita' sbagliata di un posto
    Dg = bbs_departures(1.0 + F * (G - 1), N)          # pezzo completato DOPO la riparazione sbagliato (G-1)
    print(f"\nControllo che il test discrimini: con N-1 al posto di N max |diff| = {np.abs(Da - Dw).max():g}; "
          f"con T = 1 + F(G-1) max |diff| = {np.abs(Da - Dg).max():g}")
    return n_eq == n_lines and bad_tot == 0 and np.any(Da != Dw) and np.any(Da != Dg)


def main():
    report = io.StringIO()
    with redirect_stdout(report):
        passed = check()
    output = ROOT / "results" / "check_proposition.txt"
    output.parent.mkdir(exist_ok=True)
    output.write_text(report.getvalue(), encoding="utf-8")
    print(report.getvalue(), end="")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
