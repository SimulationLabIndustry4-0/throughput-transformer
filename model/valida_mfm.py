"""Validazione della decomposizione a modi di guasto multipli (model/baseline_mfm.py) e confronto con la DDX.

1. Linea a due macchine con un solo modo: two_machine_mfm contro baseline_ddx.two_machine (stessa catena).
2. Linea a due macchine con piu' modi: catena esatta contro max-plus BBS con T = 1 + sum_j 1{modo j} Geom(r_j)
   (estensione della Proposizione 1 a piu' modi), simulazione lunga.
3. Riparazioni tutte uguali: MFM contro DDX (devono coincidere: con r uguali i modi si fondono e l'equazione dei modi
   remoti, sommata, e' quella della DDX).
4. Linee corte eterogenee: catena di Markov esatta dell'intera linea (k = 3, 4) contro MFM e DDX.
5. Casi di letteratura: Gershwin esatti (benchmark Adwan, casi 4-6), esempio a 20 macchine di Gershwin (1994, p. 63-64),
   esempio a tre macchine delle dispense MIT.
6. Li e Meerkov (linee geometriche): guasti legati al TEMPO. Scarto TDF contro ODF sullo stesso modello, per simulazione.
7. Confronto con gli articoli originali: convenzioni del blocco a due macchine di Tolio, Matta,
   Gershwin (2002) (stati transitori eq. 26, E eq. 2-3, P_s e P_b eq. 37 e 50), convenzione su N (0,8410 di TMG 2002
   Fig. 3; 0,8561 di Gershwin-Werner 2007 p. 3108), TMG 2002 Fig. 3-5, Tolio-Matta (1998) Tab. 1 (linee A, B, C),
   varianti dell'algoritmo (denominatore di TM 1998 eq. 15, inizializzazione di GW 2007 sez. 3.2).
Uso: python model/valida_mfm.py -> results/guasti/validazione_mfm.txt
"""
import itertools
import os
import sys
import time

import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "sim")]
import baseline_ddx as X  # noqa: E402
import baseline_mfm as M  # noqa: E402
from guasti import bbs_departures, failure_times, slotted, th_from_departures  # noqa: E402

OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def exact_line(r, p, N):
    """TH esatto (pezzi per ciclo) della linea a k macchine, stessa dinamica di sim/guasti.slotted (catena completa)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    k = len(r)
    levels = [range(n + 1) for n in N]
    states = list(itertools.product(*levels, *([(0, 1)] * k)))
    index = {s: i for i, s in enumerate(states)}
    rows, cols, vals, prod = [], [], [], np.zeros(len(states))
    for si, s in enumerate(states):
        n, a = list(s[:k - 1]), s[k - 1:]
        outs = []
        for i in range(k):
            can = (n[i - 1] > 0 if i > 0 else True) and (n[i] < N[i] if i < k - 1 else True)
            if a[i] == 1:
                outs.append([(p[i], 0, 0), (1 - p[i], 1, 1)] if can else [(1.0, 1, 0)])
            else:
                outs.append([(r[i], 1, int(can)), (1 - r[i], 0, 0)])
        for comb in itertools.product(*outs):
            q = np.prod([c[0] for c in comb])
            if q == 0:
                continue
            nn = n.copy()
            for i, c in enumerate(comb):
                if c[2]:
                    if i > 0:
                        nn[i - 1] -= 1
                    if i < k - 1:
                        nn[i] += 1
            rows.append(si)
            cols.append(index[tuple(nn) + tuple(c[1] for c in comb)])
            vals.append(q)
            prod[si] += q * comb[-1][2]
    S = len(states)
    A = sp.csc_matrix((np.r_[vals, -np.ones(S)], (np.r_[cols, np.arange(S)], np.r_[rows, np.arange(S)])), shape=(S, S))
    ref = index[tuple(min(1, x) for x in N) + (1,) * k]
    keep = np.r_[0:ref, ref + 1:S]
    x = splu(A[keep][:, keep].tocsc(), permc_spec="MMD_AT_PLUS_A").solve(-A[keep][:, ref].toarray().ravel())
    pi = np.empty(S)
    pi[keep] = x
    pi[ref] = 1
    pi = np.clip(pi, 0, None)
    pi /= pi.sum()
    return float(pi @ prod), S


def multimode_times(p, r, M_, rng):
    """Tempi per pezzo di una macchina con piu' modi (guasti legati al funzionamento, al piu' un guasto per ciclo)."""
    p, r = np.asarray(p), np.asarray(r)
    u = rng.random(M_)
    cum = np.cumsum(p)
    mode = np.searchsorted(cum, u, side="right")          # == len(p): nessun guasto
    t = np.ones(M_)
    for j in range(len(p)):
        sel = mode == j
        t[sel] += rng.geometric(r[j], sel.sum())
    return t


@njit(cache=True)
def slotted_mm(P, R, N, T, seed):
    """Simulatore diretto a tempo discreto con modi multipli (P, R di forma (k, F)), stessa dinamica di guasti.slotted
    e delle ipotesi di TMG 2002 pp. 51-52: la macchina operativa che puo' lavorare si guasta nel modo j con
    probabilita' P[i, j] (al piu' un modo); guasta nel modo j si ripara con R[i, j] e, se puo', produce nel ciclo stesso."""
    np.random.seed(seed)
    k, F = P.shape
    n = np.zeros(k + 1, np.int64)
    a = np.zeros(k, np.int64)
    prod = 0
    for t in range(T):
        nn = n.copy()
        for i in range(k):
            can = (n[i] > 0 if i > 0 else True) and (n[i + 1] < N[i] if i < k - 1 else True)
            work = False
            if a[i] == 0:
                if can:
                    u = np.random.random()
                    c = 0.0
                    for j in range(F):
                        c += P[i, j]
                        if u < c:
                            a[i] = j + 1
                            break
                    work = a[i] == 0
            elif np.random.random() < R[i, a[i] - 1]:
                a[i] = 0
                work = can
            if work:
                if i > 0:
                    nn[i] -= 1
                if i < k - 1:
                    nn[i + 1] += 1
                elif t > T // 10:
                    prod += 1
        n = nn
    return prod / (T - T // 10 - 1)


@njit(cache=True)
def slotted_seq(P, R, N, T, seed):
    """Variante di slotted_mm NON conforme a TMG 2002: modi estratti in sequenza e indipendenti (modo 1 con P[i, 0], poi
    modo 2 con P[i, 1] se il primo non e' avvenuto). Serve solo a vedere se spiega la simulazione pubblicata della linea B."""
    np.random.seed(seed)
    k, F = P.shape
    n = np.zeros(k + 1, np.int64)
    a = np.zeros(k, np.int64)
    prod = 0
    for t in range(T):
        nn = n.copy()
        for i in range(k):
            can = (n[i] > 0 if i > 0 else True) and (n[i + 1] < N[i] if i < k - 1 else True)
            work = False
            if a[i] == 0:
                if can:
                    for j in range(F):
                        if np.random.random() < P[i, j]:
                            a[i] = j + 1
                            break
                    work = a[i] == 0
            elif np.random.random() < R[i, a[i] - 1]:
                a[i] = 0
                work = can
            if work:
                if i > 0:
                    nn[i] -= 1
                if i < k - 1:
                    nn[i + 1] += 1
                elif t > T // 10:
                    prod += 1
        n = nn
    return prod / (T - T // 10 - 1)


def modo_medio(p, r):
    """Modo unico equivalente a pari efficienza (TMG 2002 eq. 63): p = sum p_j, 1/r = sum (p_j/p) / r_j."""
    p, r = np.asarray(p, float), np.asarray(r, float)
    P = p.sum()
    return P, 1.0 / ((p / P) / r).sum()


# Tolio-Matta (1998) Tab. 1: 5 macchine, 2 modi, buffer 10; (simulazione pubblicata, IC), metodo pubblicato
TM98 = {
    "A": ([[.001, .014], [.005, .050], [.002, .024], [.009, .080], [.004, .052]],
          [[.090, .307], [.840, .612], [.056, .122], [.061, .193], [.066, .402]], .5840, .0005, .5846),
    "B": ([[.002, .031], [.014, .167], [.035, .035], [.036, .101], [.002, .015]],
          [[.078, .092], [.080, .651], [.090, .250], [.092, .629], [.070, .256]], .5024, .001, .5008),
    "C": ([[.005, .066], [.044, .013], [.003, .011], [.006, .096], [.004, .066]],
          [[.060, .372], [.094, .424], [.057, .365], [.065, .297], [.087, .241]], .5679, .0003, .5778),
}
TM98["A, r21=0,084"] = (TM98["A"][0], [TM98["A"][1][0], [.084, .612]] + TM98["A"][1][2:]) + TM98["A"][2:]


def sim_mm(p, r, N, nrep, M_, tag):
    th = []
    for s in range(nrep):
        g = np.random.default_rng([20261121, tag, N, s])
        Tm = np.column_stack([multimode_times(pi, ri, M_, g) for pi, ri in zip(p, r)])
        th.append(th_from_departures(bbs_departures(Tm, np.full(len(p) - 1, N, np.int64))))
    from scipy import stats
    return np.mean(th), stats.t.ppf(0.975, nrep - 1) * np.std(th, ddof=1) / np.sqrt(nrep)


def articoli():
    say("\n7. Confronto con gli articoli originali (Tolio-Matta 1998, Tolio-Matta-Gershwin 2002, Gershwin-Werner 2007)")
    say("   7a. Blocco a due macchine contro le definizioni di TMG 2002 (50 linee casuali, 1-3 modi per macchina, N 3-14)")
    rng = np.random.default_rng(5)
    wt = we = 0.0
    for _ in range(50):
        s_, t_ = rng.integers(1, 4, 2)
        N = int(rng.integers(3, 15))
        r1, r2 = rng.uniform(.02, .6, s_), rng.uniform(.02, .6, t_)
        p1, p2 = r1 * rng.uniform(.005, .08, s_), r2 * rng.uniform(.005, .08, t_)
        d = M.two_machine_mfm(p1, r1, p2, r2, N, merge=False, full=True)
        pi = d["pi"]                                   # a = 0 operativa (alpha = 1 nell'articolo), a = j guasta
        trans = [pi[0, 0, 0], pi[0, 0, 1:].sum(), pi[0, 1:, 1:].sum(), pi[1, 0, 1:].sum(),
                 pi[N, 0, 0], pi[N, 1:, 0].sum(), pi[N - 1, 1:, 0].sum(), pi[N, 1:, 1:].sum()]
        wt = max(wt, max(trans))
        E1 = pi[:N, 0, :].sum()                        # eq. 2: alpha1 = 1, n < N
        E2 = pi[1:, :, 0].sum()                        # eq. 3: alpha2 = 1, n > 0
        we = max(we, abs(E1 - d["E"]), abs(E2 - d["E"]), np.abs(d["ps"] - pi[0, 1:, 0]).max(),
                 np.abs(d["pb"] - pi[N, 0, 1:]).max())
    say(f"       probabilita' massima degli stati transitori di eq. (26): {wt:.1e}")
    say(f"       max |E - E eq.(2)|, |E - E eq.(3)|, |P_s - p(0,u_i,1)|, |P_b - p(N,1,d_j)|: {we:.1e}")
    say("   7b. Convenzione su N (un modo per macchina, linea simmetrica, catena esatta)")
    for N in (9, 10, 11):
        a = X.two_machine(.09, .01, .09, .01, N)[0]
        b = X.two_machine(.1, .01, .1, .01, N)[0]
        say(f"       N={N:2d}: p=0,01 r=0,09 -> {a:.5f} (TMG 2002 Fig. 3: 0,8410)   p=0,01 r=0,1 -> {b:.5f} "
            f"(GW 2007 p. 3108: 0,8561)")
    say("   7c. TMG 2002 Fig. 3-4: M^u con due modi p^u1 = p^u2 = 0,005, e^u = 0,9; M^d p = 0,01, r = 0,09; N = 10")
    say("       (Gershwin a un modo, eq. 63: p = 0,01, r = 0,09 -> 0,84103, n medio 5,000; errore = 100 (G - P) / P)")
    G = X.two_machine(.09, .01, .09, .01, 10)
    say(f"       {'r^u1':>6s} {'r^u2':>6s} {'E MFM':>8s} {'err E %':>8s} {'n medio':>8s} {'err n %':>8s}")
    for r1 in (.05, .06, .07, .08, .09, .11, .13, .15, .17, .19, .21, .23, .25):
        r2 = .005 / (1 / 9 - .005 / r1)
        d = M.two_machine_mfm([.005, .005], [r1, r2], [.01], [.09], 10)
        say(f"       {r1:6.2f} {r2:6.3f} {d['E']:8.5f} {100 * (G[0] - d['E']) / d['E']:8.3f} {d['nbar']:8.3f} "
            f"{100 * (d['nbar'] - G[3]) / d['nbar']:8.2f}")
    say("   7d. TMG 2002 Fig. 5: stesse condizioni, p^u1 + p^u2 = 0,01; E MFM per r^u1 (primo punto ammissibile e 0,25)")
    for pu1 in (.001, .003, .005, .007, .009):
        pu2 = .01 - pu1
        row = []
        for r1 in (.01, .02, .03, .05, .07, .09, .10, .15, .25):
            if pu1 / r1 >= 1 / 9 - 1e-12:
                continue
            r2 = pu2 / (1 / 9 - pu1 / r1)
            row.append(f"{r1:.2f}:{M.two_machine_mfm([pu1, pu2], [r1, r2], [.01], [.09], 10)['E']:.4f}")
        say(f"       p^u1={pu1:.3f} p^u2={pu2:.3f}  " + "  ".join(row))
    say("       letti sulla Fig. 5 (pagina a 250 dpi, +-1e-4): p^u1 0,001: 0,8296 (0,01), 0,8396 (0,02); 0,003: 0,8348 (0,03),")
    say("       0,8404 (0,05); 0,005: 0,8382 (0,05), 0,8395 (0,25); 0,007: 0,8403 (0,07), 0,8385 (0,25); 0,009: 0,8368 (0,25)")
    say("   7e. Tolio-Matta 1998 Tab. 1 (buffer 10 parti -> N = 10, vedi 7b). Simulazione: max-plus BBS con tempi a")
    say("       miscela (10 rep x 5M pezzi a N = 10, 4 rep a N = 9 e 11); DDX con il modo medio di TMG 2002 eq. (63)")
    say(f"       {'linea':14s} {'N':>2s} {'MFM':>8s} {'it':>3s} {'DDX':>7s} {'simulazione':>16s} {'MFM %':>7s} {'DDX %':>7s}"
        f"   pubblicati: sim / metodo")
    for tag, (name, (p, r, ps_, hs_, pm_)) in enumerate(TM98.items()):
        for N in (10, 9, 11):
            a = M.mfm(r, p, [N] * 4)
            mm = [modo_medio(pi, ri) for pi, ri in zip(p, r)]
            dd = X.ddx([x[1] for x in mm], [x[0] for x in mm], [N] * 4)["E"]
            m, h = sim_mm(p, r, N, 10 if N == 10 else 4, 5_000_000, tag)
            pub = f"{ps_:.4f} ± {hs_:.4f} / {pm_:.4f}" if N == 10 else ""
            say(f"       {name:14s} {N:2d} {a['E']:8.5f} {a['it']:3d} {dd:7.4f} {m:9.4f} ± {h:.4f} "
                f"{100 * (a['E'] / m - 1):+7.2f} {100 * (dd / m - 1):+7.2f}   {pub}")
    P_, R_ = np.array(TM98["B"][0]), np.array(TM98["B"][1])
    thb = [slotted_mm(P_, R_, np.full(4, 10, np.int64), 20_000_000, s) for s in range(8)]
    from scipy import stats
    say(f"       linea B, simulatore diretto a tempo discreto (8 rep x 20M cicli): {np.mean(thb):.4f} ± "
        f"{stats.t.ppf(.975, 7) * np.std(thb, ddof=1) / np.sqrt(8):.4f}")
    row = []
    for name in ("A, r21=0,084", "B", "C"):
        P_, R_ = np.array(TM98[name][0]), np.array(TM98[name][1])
        th = [slotted_seq(P_, R_, np.full(4, 10, np.int64), 20_000_000, s) for s in range(6)]
        row.append(f"{name.split(',')[0]} {np.mean(th):.4f} ± {stats.t.ppf(.975, 5) * np.std(th, ddof=1) / np.sqrt(6):.4f}")
    say("       variante con modi indipendenti estratti in sequenza (non conforme a TMG 2002, 6 rep x 20M cicli): " + ", ".join(row))
    say("       -> non spiega la simulazione pubblicata di B (A e C escono dai loro IC): simulazione di B non riprodotta")
    say("   7f. Varianti dell'algoritmo: denominatore E del blocco proprio (TM 1998 eq. 15, GW 2007 eq. 12-13) e")
    say("       inizializzazione dei modi remoti a p_kj (GW 2007 sez. 3.2) contro il default (E del blocco vicino, zeri)")
    rng = np.random.default_rng(21)
    w1 = w2 = 0.0
    lines = [(TM98[n][1], TM98[n][0], [10] * 4) for n in ("A, r21=0,084", "B", "C")]
    for _ in range(8):
        k = int(rng.integers(8, 16))
        r = 0.05 * np.exp(rng.uniform(-np.log(10), np.log(10), k))
        e = rng.uniform(0.75, 0.97, k)
        lines.append((r, r * (1 - e) / e, rng.integers(2, 11, k - 1)))
    for r, p, N in lines:
        a = M.mfm(r, p, N)["E"]
        w1 = max(w1, abs(M.mfm(r, p, N, denom="proprio")["E"] - a))
        w2 = max(w2, abs(M.mfm(r, p, N, init="p")["E"] - a))
    say(f"       {len(lines)} linee (Tab. 1 e 8 eterogenee k 8-15, N 2-10): max |diff| denominatore {w1:.1e}, "
        f"inizializzazione {w2:.1e} (tolleranza 1e-6)")


@njit(cache=True)
def slotted_tdf(p, r, N, T, seed):
    """Come guasti.slotted ma con guasti legati al TEMPO (convenzione di Li e Meerkov per le macchine geometriche):
    la macchina operativa si guasta con probabilita' p anche se affamata o bloccata."""
    np.random.seed(seed)
    k = len(p)
    n = np.zeros(k + 1, np.int64)
    a = np.ones(k, np.int64)
    prod = 0
    for t in range(T):
        nn = n.copy()
        for i in range(k):
            can = (n[i] > 0 if i > 0 else True) and (n[i + 1] < N[i] if i < k - 1 else True)
            work = False
            if a[i] == 1:
                if np.random.random() < p[i]:
                    a[i] = 0
                else:
                    work = can
            elif np.random.random() < r[i]:
                a[i] = 1
                work = can
            if work:
                if i > 0:
                    nn[i] -= 1
                if i < k - 1:
                    nn[i + 1] += 1
                elif t > T // 10:
                    prod += 1
        n = nn
    return prod / (T - T // 10 - 1)


def main():
    t0 = time.time()
    say("Validazione della decomposizione a modi multipli (MFM, baseline_mfm.py), " + time.strftime("%d/%m/%Y %H:%M"))
    # 1
    say("\n1. Due macchine, un modo: two_machine_mfm contro two_machine (max |diff| su E, ps, pb, nbar)")
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        r1, r2 = rng.uniform(0.01, 0.5, 2)
        e1, e2 = rng.uniform(0.6, 0.99, 2)
        p1, p2 = r1 * (1 - e1) / e1, r2 * (1 - e2) / e2
        N = int(rng.integers(2, 40))
        a = X.two_machine(r1, p1, r2, p2, N)
        b = M.two_machine_mfm([p1], [r1], [p2], [r2], N)
        worst = max(worst, abs(a[0] - b["E"]), abs(a[1] - b["ps"][0]), abs(a[2] - b["pb"][0]), abs(a[3] - b["nbar"]) / N)
    say(f"   200 casi casuali (N 2-39): max |diff| = {worst:.1e}")
    # 2
    say("\n2. Due macchine, piu' modi: catena esatta contro max-plus BBS con tempi a miscela (10 rep x 10M pezzi, IC95)")
    cases2 = [
        ("M1 2 modi, M2 1", [0.004, 0.02], [0.01, 0.3], [0.01], [0.1], 6),
        ("M1 3 modi, M2 2", [0.002, 0.01, 0.03], [0.02, 0.15, 0.5], [0.005, 0.02], [0.05, 0.4], 10),
        ("M1 1, M2 3 modi", [0.01], [0.1], [0.001, 0.008, 0.02], [0.01, 0.1, 0.3], 4),
    ]
    for name, p1, r1, p2, r2, N in cases2:
        ex = M.two_machine_mfm(p1, r1, p2, r2, N)["E"]
        th = []
        for s in range(10):
            g = np.random.default_rng([20261120, 77, s])
            Tm = np.column_stack([multimode_times(p1, r1, 10_000_000, g), multimode_times(p2, r2, 10_000_000, g)])
            th.append(th_from_departures(bbs_departures(Tm, np.array([N], np.int64))))
        m, h = np.mean(th), 2.262 * np.std(th, ddof=1) / np.sqrt(10)
        say(f"   {name:18s} N={N:2d}  esatta {ex:.5f}  max-plus {m:.5f} ± {h:.5f}  diff {100 * (m / ex - 1):+.3f}%")
    # 3
    say("\n3. Riparazioni uguali: MFM contro DDX")
    rng = np.random.default_rng(3)
    w = 0.0
    for _ in range(300):
        r1, r2 = rng.uniform(0.01, 0.5, 2)
        e1, e2 = rng.uniform(0.6, 0.99, 2)
        p1, p2 = r1 * (1 - e1) / e1, r2 * (1 - e2) / e2
        E, ps, pb, _ = X.two_machine(r1, p1, r2, p2, int(rng.integers(2, 40)))
        w = max(w, abs(E - e2 * (1 - ps)), abs(E - e1 * (1 - pb)))
    say(f"   identita' su cui poggia l'equivalenza, E = e_d (1 - P_s) = e_u (1 - P_b), 300 linee a due macchine: max |diff| = {w:.1e}")
    worst, n3 = 0.0, 0
    for k in (3, 5, 10, 20):
        for r0 in (0.02, 0.1, 0.3):
            for e0 in (0.8, 0.95):
                for N0 in (2, 5, 20):
                    rng = np.random.default_rng([k, int(r0 * 100), int(e0 * 100), N0])
                    r = np.full(k, r0)
                    e = np.clip(e0 + rng.uniform(-0.05, 0.04, k), 0.6, 0.99)    # efficienze diverse, stessa r
                    p = r * (1 - e) / e
                    N = np.maximum(2, np.round(N0 * np.exp(rng.uniform(np.log(.5), np.log(2), k - 1)))).astype(int)
                    worst = max(worst, abs(M.mfm(r, p, N)["E"] - X.ddx(r, p, N)["E"]))
                    n3 += 1
    say(f"   {n3} linee (k 3-20, p e N diversi per macchina, r uguale): max |E_MFM - E_DDX| = {worst:.1e} "
        f"(tolleranza di convergenza 1e-6)")
    # 4
    say("\n4. Linee corte eterogenee: catena esatta dell'intera linea contro MFM e DDX (errore % sul TH esatto)")
    say(f"   {'caso':>4s} {'k':>2s} {'r':>24s} {'N':>10s} {'stati':>6s} {'esatto':>8s} {'MFM %':>7s} {'DDX %':>7s}")
    rng = np.random.default_rng(20261120)
    em, ed = [], []
    for c in range(40):
        k = 3 if c < 24 else 4
        spread = 10.0 if c % 2 else 2.0                 # r diverse di un fattore fino a 2 o fino a 10
        r = 0.05 * np.exp(rng.uniform(-np.log(spread), np.log(spread), k)) * (2 if c % 4 >= 2 else 1)
        e = rng.uniform(0.8, 0.97, k)
        p = r * (1 - e) / e
        Nmax = 12 if k == 3 else 6
        N = rng.integers(2, Nmax + 1, k - 1)
        ex, S = exact_line(r, p, N)
        a, b = M.mfm(r, p, N)["E"], X.ddx(r, p, N)["E"]
        em.append(100 * (a / ex - 1))
        ed.append(100 * (b / ex - 1))
        say(f"   {c:4d} {k:2d} {np.array2string(r, precision=3, separator=','):>24s} {str(N.tolist()):>10s} {S:6d} "
            f"{ex:8.5f} {em[-1]:+7.3f} {ed[-1]:+7.3f}")
    em, ed = np.abs(em), np.abs(ed)
    say(f"   |err| medio MFM {em.mean():.3f}% (max {em.max():.3f})  DDX {ed.mean():.3f}% (max {ed.max():.3f});  "
        f"MFM meglio in {(em < ed).sum()}/{len(em)}")
    # 5
    say("\n5. Casi di letteratura")
    bench = [([0.002] * 3, [0.05] * 3, [5, 5], 0.899), ([0.01, 0.013, 0.007], [0.07, 0.10, 0.05], [10, 10], 0.754),
             ([0.01] * 3, [0.09] * 3, [4, 15], 0.797)]
    for i, (p, r, N, ref) in enumerate(bench):
        ex, _ = exact_line(r, p, N)
        a, b = M.mfm(r, p, N)["E"], X.ddx(r, p, N)["E"]
        say(f"   Gershwin (Adwan caso {4 + i}) N={N}: pubblicato {ref}  catena esatta {ex:.4f}  MFM {a:.4f}  DDX {b:.4f}")
    tan = [([0.067, 0.029, 0.039, 0.043, 0.09], [0.72, 0.23, 0.44, 0.102, 0.33], [4, 8, 7, 7]),
           ([0.01, 0.012, 0.014, 0.016], [0.10, 0.12, 0.08, 0.14], [4, 4, 4]),
           ([0.05, 0.037, 0.002, 0.12], [0.24, 0.066, 0.019, 0.78], [4, 5, 4])]
    for i, (p, r, N) in enumerate(tan):
        ex, S = exact_line(r, p, N)
        a, b = M.mfm(r, p, N)["E"], X.ddx(r, p, N)["E"]
        say(f"   Tan 2003 (Adwan caso {1 + i}, pezzi/ciclo nel nostro modello) N={N}: catena esatta {ex:.4f} ({S} stati)  "
            f"MFM {100 * (a / ex - 1):+.2f}%  DDX {100 * (b / ex - 1):+.2f}%")
    k = 20
    a = M.mfm(np.full(k, 0.00833), np.full(k, 0.000258), np.full(k - 1, 10))["E"]
    say(f"   Gershwin 1994 p. 63-64, 20 macchine: decomposizione pubblicata 0,6764, simulazione 0,6769; MFM {a:.4f}")
    mit = [M.mfm([.2] * 3, [.05, p2, p3], [5, 5])["E"] - X.ddx([.2] * 3, [.05, p2, p3], [5, 5])["E"]
           for p2 in (0.05, 0.25, 0.45) for p3 in (0.1, 0.3, 0.5, 0.7)]
    say(f"   esempio MIT a tre macchine (r uguali): max |MFM - DDX| = {max(map(abs, mit)):.1e}")
    # 6
    say("\n6. Guasti legati al tempo (Li-Meerkov) contro guasti legati al funzionamento (nostro modello): TH simulato")
    for name, r, p, N in [("k5 omogenea", [0.05] * 5, [0.005] * 5, [5] * 4),
                          ("k10 r 0,1 e 0,9 N 10", [0.1] * 10, [0.1 / 9] * 10, [10] * 9),
                          ("k20 r 0,02 e 0,8 N 5", [0.02] * 20, [0.005] * 20, [5] * 19)]:
        r, p, N = np.array(r), np.array(p), np.array(N, np.int64)
        odf = np.mean([slotted(p, r, N, 2_000_000, s) for s in range(3)])
        tdf = np.mean([slotted_tdf(p, r, N, 2_000_000, s) for s in range(3)])
        say(f"   {name:24s} ODF {odf:.4f}  TDF {tdf:.4f}  TDF/ODF - 1 = {100 * (tdf / odf - 1):+.2f}%")
    articoli()
    say(f"\n(tempo totale {time.time() - t0:.0f} s)")
    open(os.path.join(HERE, "..", "results", "guasti", "validazione_mfm.txt"), "w").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
