"""Algoritmo DDX (Dallery, David, Xie 1988) per linee di trasferimento con macchine inaffidabili e buffer finiti.

Modello (Buzacott / Gershwin, tempo discreto, "deterministic processing time line"), dalle dispense MIT 2.852
di S. B. Gershwin (corso 2.852, lezioni "Transfer lines" e "Long lines"; non incluse nel repository):
- tutti i tempi di lavorazione = 1 ciclo; buffer B_i fra M_i e M_{i+1} con 0 <= n_i <= N_i;
- guasti legati al funzionamento: una macchina che puo' lavorare nel ciclo (non affamata, non bloccata) si guasta con
  probabilita' p_i (e quel ciclo non produce); una macchina guasta si ripara con probabilita' r_i per ciclo e, se puo',
  produce nel ciclo stesso della riparazione;
- convenzione temporale: le condizioni di fame/blocco si valutano sui livelli al ciclo precedente.
Equivalenza esatta (verificata in model/valida_ddx.py): la linea e' una linea max-plus con blocco PRIMA della lavorazione
(BBS), capacita' N_i, e tempi T_i = 1 + Bernoulli(p_i) * Geom(r_i), Geom su {1, 2, ...}.

Linea a due macchine: due solutori con le stesse uscite, scelti con il parametro solver di two_machine e ddx:
- "chiusa" (default, dal 04/12/2026): forma chiusa di Gershwin (dispense slide 94-95; Gershwin 1994 cap. 3) compilata con
  numba, in blocco_chiuso.py; per N <= 2, dove la forma chiusa non vale, la stessa catena di Markov compilata;
- "numerica": catena di Markov sugli stati (n, a1, a2) costruita con cicli Python e risolta con np.linalg.solve
  (two_machine_num, la versione usata fino al 04/12/2026; confronto in valida_forma_chiusa.py).
Decomposizione: equazioni modificate a monte / a valle (slide 50-52 delle dispense) e iterazione DDX, identiche per i due
solutori.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import blocco_chiuso as BC  # noqa: E402
except ImportError:              # numba non disponibile: solver="chiusa" ripiega sulla catena numerica (con avviso)
    BC = None


def _senza_numba():
    import warnings
    warnings.warn("baseline_ddx: numba non disponibile, uso la catena numerica (solver='numerica')", stacklevel=3)
    return "numerica"


def two_machine(r1, p1, r2, p2, N, solver="chiusa"):
    """Linea a due macchine esatta. Ritorna (E, ps, pb, nbar), con ps = prob(n = 0, M2 operativa) (fame) e
    pb = prob(n = N, M1 operativa) (blocco). solver: "chiusa" (forma chiusa compilata, catena compilata per N <= 2) o
    "numerica" (two_machine_num)."""
    if solver != "numerica" and BC is None:
        solver = _senza_numba()
    if solver == "numerica":
        return two_machine_num(r1, p1, r2, p2, N)
    E, ps, pb, nbar, _ = BC.tm1(float(r1), float(p1), float(r2), float(p2), int(N))
    return E, ps, pb, nbar


def two_machine_num(r1, p1, r2, p2, N):
    """Linea a due macchine esatta, catena costruita in Python e risolta numericamente. Ritorna (E, ps, pb, nbar).
    ps = prob(n = 0, M2 operativa) (fame), pb = prob(n = N, M1 operativa) (blocco)."""
    S = 4 * (N + 1)
    P = np.zeros((S, S))
    idx = lambda n, a1, a2: 4 * n + 2 * a1 + a2  # noqa: E731
    rate = np.zeros(S)  # pezzi prodotti da M2 nella transizione
    for n in range(N + 1):
        for a1 in (0, 1):
            for a2 in (0, 1):
                s = idx(n, a1, a2)
                can1 = n < N          # M1 mai affamata
                can2 = n > 0          # M2 mai bloccata
                # esiti per macchina: lista (prob, nuovo stato, produce)
                def outcomes(a, r, p, can):
                    if a == 1:
                        if can:
                            return [(p, 0, 0), (1 - p, 1, 1)]
                        return [(1.0, 1, 0)]
                    return [(r, 1, 1 if can else 0), (1 - r, 0, 0)]
                for q1, b1, w1 in outcomes(a1, r1, p1, can1):
                    for q2, b2, w2 in outcomes(a2, r2, p2, can2):
                        q = q1 * q2
                        if q == 0:
                            continue
                        P[s, idx(n + w1 - w2, b1, b2)] += q
                        rate[s] += q * w2
    A = P.T - np.eye(S)
    A[-1, :] = 1.0
    rhs = np.zeros(S)
    rhs[-1] = 1.0
    try:
        pi = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        pi = np.linalg.lstsq(A, rhs, rcond=None)[0]
    pi = np.clip(pi, 0, None)
    pi /= pi.sum()
    E = float(pi @ rate)
    ps = float(sum(pi[idx(0, a1, 1)] for a1 in (0, 1)))
    pb = float(sum(pi[idx(N, 1, a2)] for a2 in (0, 1)))
    nbar = float(sum(n * pi[4 * n:4 * n + 4].sum() for n in range(N + 1)))
    return E, ps, pb, nbar


def ddx(r, p, N, eps=1e-6, max_it=2000, floor=1e-9, solver="chiusa"):
    """Linea a k macchine (r, p di lunghezza k, N di lunghezza k-1). Ritorna dict con E (TH, pezzi per ciclo),
    E per blocco, livelli medi dei buffer, iterazioni, convergenza. solver: come in two_machine.
    'ripieghi' = blocchi con N >= 3 risolti con la catena perche' la forma chiusa non era utilizzabile (solo "chiusa")."""
    if solver != "numerica" and BC is None:
        solver = _senza_numba()
    nfb = [0]
    if solver == "numerica":
        tm = two_machine_num
    else:
        def tm(a, b, c, d, n):
            E_, ps_, pb_, nb_, used = BC.tm1(a, b, c, d, n)
            if not used and n >= BC.N_MIN_1:
                nfb[0] += 1
            return E_, ps_, pb_, nb_
    r = np.asarray(r, float)
    p = np.asarray(p, float)
    N = [int(x) for x in N]
    k = len(r)
    if k == 1:
        return dict(E=r[0] / (r[0] + p[0]), Eb=[], nbar=[], it=0, conv=True, clamps=0)
    e = r / (r + p)
    nb = k - 1
    ru, pu = r[:-1].copy(), p[:-1].copy()
    rd, pd = r[1:].copy(), p[1:].copy()
    res = [tm(ru[i], pu[i], rd[i], pd[i], N[i]) for i in range(nb)]
    conv = False
    it = 0
    clamps = 0
    for it in range(1, max_it + 1):
        old = np.concatenate([ru, pu, rd, pd])
        for i in range(1, nb):                     # a monte (blocchi 2..k-1 in notazione 1-based)
            E_prev, ps_prev = res[i - 1][0], res[i - 1][1]
            X = min(max(ps_prev * ru[i] / (pu[i] * max(E_prev, floor)), 0.0), 1.0)
            E_prev = max(E_prev, floor)
            v = ru[i - 1] * X + r[i] * (1 - X)
            clamps += v < floor
            ru[i] = max(v, floor)
            v = ru[i] * (1 / E_prev + 1 / e[i] - 2 - pd[i - 1] / rd[i - 1])
            clamps += v < floor
            pu[i] = max(v, floor)
            res[i] = tm(ru[i], pu[i], rd[i], pd[i], N[i])
        for i in range(nb - 2, -1, -1):            # a valle
            E_next, pb_next = res[i + 1][0], res[i + 1][2]
            Y = min(max(pb_next * rd[i] / (pd[i] * max(E_next, floor)), 0.0), 1.0)
            E_next = max(E_next, floor)
            v = rd[i + 1] * Y + r[i + 1] * (1 - Y)
            clamps += v < floor
            rd[i] = max(v, floor)
            v = rd[i] * (1 / E_next + 1 / e[i + 1] - 2 - pu[i + 1] / ru[i + 1])
            clamps += v < floor
            pd[i] = max(v, floor)
            res[i] = tm(ru[i], pu[i], rd[i], pd[i], N[i])
        new = np.concatenate([ru, pu, rd, pd])
        Es = np.array([x[0] for x in res])
        if np.max(np.abs(new - old)) < eps and np.max(np.abs(Es - Es[0])) < 1e-5:
            conv = True
            break
    Es = np.array([x[0] for x in res])
    return dict(E=float(Es.mean()), Eb=Es.tolist(), nbar=[x[3] for x in res], it=it, conv=conv, clamps=int(clamps),
                ripieghi=nfb[0])


if __name__ == "__main__":
    # esempio delle dispense (3 macchine, r = 0,2, p1 = 0,05, N = 5)
    for p2 in (0.05, 0.25, 0.45):
        print(p2, [round(ddx([.2, .2, .2], [.05, p2, p3], [5, 5])["E"], 4) for p3 in (0.1, 0.3, 0.5, 0.7)])
