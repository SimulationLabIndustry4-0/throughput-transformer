"""Controllo della forma chiusa del blocco a due macchine (blocco_chiuso.py) contro la catena numerica.

Uso: python model/valida_forma_chiusa.py [ddx|mfm|tutto] [--n 20000]
Uscite in results/revisione/forma_chiusa/: blocchi_ddx.txt, blocchi_mfm.txt (scarti massimi per famiglia di casi).

Blocchi casuali: r e p log-uniformi fra 1e-4 e 0,9, N da 1 (un modo) o 2 (modi multipli) a 60, piu' famiglie di casi
limite: efficienze uguali, quasi uguali (1e-12 .. 1e-6 relativo), p molto piccoli (fino a 1e-9, il pavimento della DDX),
N piccoli. Soglie del brief: |delta| <= 1e-10 su E, ps, pb e <= 1e-8 su nbar.
Il confronto e' fra il solutore usato dalla decomposizione (forma chiusa, con la catena compilata dove la forma chiusa
non vale) e la versione numerica di riferimento (catena costruita in Python). Si conta anche quante volte si e' usata la
catena per N >= N_MIN (forma chiusa non utilizzabile: denominatori non positivi o probabilita' negative).
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baseline_ddx as X  # noqa: E402
import baseline_mfm as F  # noqa: E402
import blocco_chiuso as B  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "revisione", "forma_chiusa")
MP_MAX = 30         # stati per livello massimi per l'arbitro in alta precisione
TOL = dict(E=1e-10, ps=1e-10, pb=1e-10, nbar=1e-8)


def catena_mp(p1, r1, p2, r2, N, dps=40):
    """Arbitro: catena (n, a1, a2) del modello a modi multipli (a = 0 operativa, a = j guasta nel modo j; un modo per
    macchina = blocco DDX) risolta in aritmetica a dps cifre (mpmath). Transizioni di ogni macchina come in
    baseline_mfm._machine_ops, modi con la stessa r fusi come nei due solutori. La catena cambia livello di al piu' 1 per
    passo: pi Q = 0 (Q = P - I) si risolve per riduzione dei livelli (U_0 = Q_00, U_n = Q_nn - Q_n,n-1 U_{n-1}^-1
    Q_n-1,n; pi_N nel nucleo sinistro di U_N; pi_n = -pi_n+1 Q_n+1,n U_n^-1), poi si normalizza.
    Ritorna (E, ps, pb, nbar) con ps, pb per i modi originali."""
    import mpmath as mp
    mp.mp.dps = dps
    p1, r1, p2, r2 = (np.atleast_1d(np.asarray(x, float)) for x in (p1, r1, p2, r2))
    q1, s1, inv1 = F._merge(p1, r1)
    q2, s2, inv2 = F._merge(p2, r2)

    def ops(p, r):
        # come baseline_mfm._machine_ops ma con le probabilita' complementari (1 - sum p, 1 - r) in alta precisione:
        # calcolate in doppia hanno un errore ~1e-16 che, diviso per p ~ 1e-9, sposta la soluzione di ~1e-7
        F_ = len(p)
        P = [mp.mpf(float(x)) for x in p]
        R = [mp.mpf(float(x)) for x in r]
        C = [(0, j, P[j - 1], 0) for j in range(1, F_ + 1)] + [(0, 0, 1 - sum(P), 1)]
        C += [(j, 0, R[j - 1], 1) for j in range(1, F_ + 1)] + [(j, j, 1 - R[j - 1], 0) for j in range(1, F_ + 1)]
        X_ = [(0, 0, mp.mpf(1), 0)] + [(j, 0, R[j - 1], 0) for j in range(1, F_ + 1)]
        X_ += [(j, j, 1 - R[j - 1], 0) for j in range(1, F_ + 1)]
        return C, X_
    CA, XA = ops(q1, s1)
    CB, XB = ops(q2, s2)
    m1, m2 = len(q1) + 1, len(q2) + 1
    m = m1 * m2
    # blocchi Q[n][d] = transizioni dal livello n al livello n + d (d = -1, 0, +1), meno l'identita' su d = 0
    Q = [{d: mp.zeros(m, m) for d in (-1, 0, 1)} for _ in range(N + 1)]
    rate = [[mp.mpf(0)] * m for _ in range(N + 1)]
    for n in range(N + 1):
        o1 = CA if n < N else XA
        o2 = CB if n > 0 else XB
        for f1, t1, w1, u1 in o1:
            for f2, t2, w2, u2 in o2:
                q = w1 * w2
                if q == 0:
                    continue
                Q[n][u1 - u2][f1 * m2 + f2, t1 * m2 + t2] += q
                rate[n][f1 * m2 + f2] += q * u2
        for i in range(m):
            Q[n][0][i, i] -= 1
    # pi_n Q[n][0] + pi_{n-1} Q[n-1][+1] + pi_{n+1} Q[n+1][-1] = 0 (righe = stato di partenza)
    U = [None] * (N + 1)
    Ui = [None] * (N + 1)
    U[0] = Q[0][0]
    for n in range(1, N + 1):
        Ui[n - 1] = mp.inverse(U[n - 1])
        U[n] = Q[n][0] - Q[n][-1] * Ui[n - 1] * Q[n - 1][1]
    # nucleo sinistro di U_N: x U_N = 0, x[k] = 1 per lo stato k che da' il residuo minimo
    best = None
    for k in range(m):
        Ak = U[N].T.copy()
        for j in range(m):
            Ak[k, j] = 0
        Ak[k, k] = 1
        bk = mp.zeros(m, 1)
        bk[k] = 1
        try:
            x = mp.lu_solve(Ak, bk)
        except (ZeroDivisionError, TypeError, ValueError):     # matrice singolare per questo k
            continue
        res = mp.norm(x.T * U[N]) / mp.norm(x)
        if best is None or res < best[0]:
            best = (res, x.T)
    pis = [None] * (N + 1)
    pis[N] = best[1]
    for n in range(N - 1, -1, -1):
        pis[n] = -(pis[n + 1] * Q[n + 1][-1]) * Ui[n]
    tot = sum(sum(pis[n][0, i] for i in range(m)) for n in range(N + 1))
    E = float(sum(pis[n][0, i] * rate[n][i] for n in range(N + 1) for i in range(m)) / tot)
    nbar = float(sum(n * pis[n][0, i] for n in range(N + 1) for i in range(m)) / tot)
    psg = np.array([float(pis[0][0, j * m2] / tot) for j in range(1, m1)])
    pbg = np.array([float(pis[N][0, j] / tot) for j in range(1, m2)])
    ps = psg[inv1] * np.divide(p1, q1[inv1], out=np.zeros_like(p1), where=q1[inv1] > 0)
    pb = pbg[inv2] * np.divide(p2, q2[inv2], out=np.zeros_like(p2), where=q2[inv2] > 0)
    return E, ps, pb, nbar


def lu(rng, lo, hi, size=None):
    return 10 ** rng.uniform(np.log10(lo), np.log10(hi), size)


# --------------------------------------------------------------------------------------------------- un modo (DDX)
def casi_ddx(n, seed=20261204):
    rng = np.random.default_rng(seed)
    fam = ["generico", "eff_uguali", "eff_quasi_uguali", "p_piccoli", "N_piccoli", "r_grandi"]
    out = []
    for i in range(n):
        f = fam[i % len(fam)]
        r1, r2 = lu(rng, 1e-4, 0.9, 2)
        p1, p2 = lu(rng, 1e-4, 0.9, 2)
        N = int(rng.integers(1, 61))
        if f == "eff_uguali":
            p2 = p1 * r2 / r1
        elif f == "eff_quasi_uguali":
            p2 = p1 * r2 / r1 * (1 + rng.choice([-1, 1]) * lu(rng, 1e-12, 1e-6))
        elif f == "p_piccoli":
            p1, p2 = lu(rng, 1e-9, 1e-4, 2)
        elif f == "N_piccoli":
            N = int(rng.integers(1, 6))
        elif f == "r_grandi":
            r1, r2 = rng.uniform(0.3, 0.9, 2)
        out.append((f, float(r1), float(p1), float(r2), float(p2), N))
    return out


def valida_ddx(n):
    casi = casi_ddx(n)
    B.tm1(0.1, 0.01, 0.1, 0.01, 5)
    rows = []
    t_num = t_cf = 0.0
    for f, r1, p1, r2, p2, N in casi:
        t0 = time.perf_counter()
        ref = X.two_machine_num(r1, p1, r2, p2, N)
        t1 = time.perf_counter()
        E, ps, pb, nbar, used = B.tm1(r1, p1, r2, p2, N)
        t2 = time.perf_counter()
        t_num += t1 - t0
        t_cf += t2 - t1
        d = (abs(E - ref[0]), abs(ps - ref[1]), abs(pb - ref[2]), abs(nbar - ref[3]))
        src = "numerica"
        if fuori(d):                                  # disaccordo: arbitro in alta precisione
            a = catena_mp(p1, r1, p2, r2, N)
            dn = abs(ref[3] - a[3])
            d = (abs(E - a[0]), abs(ps - a[1][0]), abs(pb - a[2][0]), abs(nbar - a[3]))
            src = f"arbitro mp (|dnbar| catena-arbitro {dn:.1e})"
        rows.append((f, N, used) + d + (2, src))
    return rows, t_num, t_cf


# --------------------------------------------------------------------------------------------------- modi multipli
def casi_mfm(n, seed=20261205):
    rng = np.random.default_rng(seed)
    fam = ["generico", "molti_modi", "eff_uguali", "eff_quasi_uguali", "p_piccoli", "N_piccoli", "r_ripetute",
           "un_modo"]
    out = []
    for i in range(n):
        f = fam[i % len(fam)]
        s, t = rng.integers(1, 5, 2)
        if f == "molti_modi":
            s, t = rng.integers(5, 21, 2)
        if f == "un_modo":
            s = t = 1
        r1, r2 = lu(rng, 1e-3, 0.9, s), lu(rng, 1e-3, 0.9, t)
        # p totali sotto 0,9: p di ogni modo log-uniformi, poi riscalate se la somma supera il tetto
        p1, p2 = lu(rng, 1e-4, 0.5, s), lu(rng, 1e-4, 0.5, t)
        for p in (p1, p2):
            tot = p.sum()
            cap = rng.uniform(0.01, 0.9)
            if tot > cap:
                p *= cap / tot
        N = int(rng.integers(2, 61))
        if f == "eff_uguali":                                     # sum p/r a monte = sum q/rho a valle
            p2 *= (p1 / r1).sum() / (p2 / r2).sum()
        elif f == "eff_quasi_uguali":
            p2 *= (p1 / r1).sum() / (p2 / r2).sum() * (1 + rng.choice([-1, 1]) * lu(rng, 1e-12, 1e-6))
        elif f == "p_piccoli":                                    # modi remoti quasi spenti (come all'inizio della MFM)
            p1[rng.random(s) < 0.5] *= lu(rng, 1e-12, 1e-6)
            p2[rng.random(t) < 0.5] *= lu(rng, 1e-12, 1e-6)
        elif f == "N_piccoli":
            N = int(rng.integers(2, 6))
        elif f == "r_ripetute":                                   # modi con la stessa r (si fondono)
            r1[:] = rng.choice(r1[:1].tolist() + [0.05, 0.1], s)
            r2[:] = rng.choice(r2[:1].tolist() + [0.05, 0.1], t)
        if p1.sum() >= 1 or p2.sum() >= 1:
            continue
        out.append((f, p1, r1, p2, r2, N))
    return out


def valida_mfm(n):
    casi = casi_mfm(n)
    F.two_machine_mfm(np.array([.01]), np.array([.1]), np.array([.01]), np.array([.1]), 5)
    rows = []
    t_num = t_cf = 0.0
    for f, p1, r1, p2, r2, N in casi:
        t0 = time.perf_counter()
        ref = F.two_machine_mfm_num(p1, r1, p2, r2, N)
        t1 = time.perf_counter()
        out = F.two_machine_mfm(p1, r1, p2, r2, N)
        t2 = time.perf_counter()
        t_num += t1 - t0
        t_cf += t2 - t1
        d = (abs(out["E"] - ref["E"]), np.abs(out["ps"] - ref["ps"]).max(), np.abs(out["pb"] - ref["pb"]).max(),
             abs(out["nbar"] - ref["nbar"]))
        if not fuori(d):
            rows.append((f, N, out["closed"]) + d + (len(p1) + len(p2), "numerica"))
            continue
        # disaccordo: arbitro = stessa catena in alta precisione (o, se troppo grande, risolta con la riga di
        # normalizzazione)
        m = (len(np.unique(r1)) + 1) * (len(np.unique(r2)) + 1)
        if m <= MP_MAX:
            aE, aps, apb, anb = catena_mp(p1, r1, p2, r2, N)
            how = "mp"
        else:
            arb = F.two_machine_mfm_num(p1, r1, p2, r2, N, norma=True)
            aE, aps, apb, anb = arb["E"], arb["ps"], arb["pb"], arb["nbar"]
            how = "norma"
        da = (abs(out["E"] - aE), np.abs(out["ps"] - aps).max(), np.abs(out["pb"] - apb).max(), abs(out["nbar"] - anb))
        dn = max(abs(ref["E"] - aE), abs(ref["nbar"] - anb))
        rows.append((f, N, out["closed"]) + da + (len(p1) + len(p2), f"arbitro {how} (catena-arbitro {dn:.1e})"))
    return rows, t_num, t_cf


def fuori(d, f=0.01):
    """Si chiama l'arbitro quando la catena di riferimento si scosta oltre f volte la soglia: cosi' lo scarto riportato
    e' quello della forma chiusa e non l'errore della catena in doppia precisione."""
    return d[0] > f * TOL["E"] or d[1] > f * TOL["ps"] or d[2] > f * TOL["pb"] or d[3] > f * TOL["nbar"]


def report(name, rows, t_num, t_cf, nmin):
    lines = [f"Forma chiusa contro catena numerica, blocchi '{name}': {len(rows)} casi "
             f"(soglie E, ps, pb {TOL['E']:.0e}, nbar {TOL['nbar']:.0e}; forma chiusa per N >= {nmin}, catena sotto)",
             f"tempo totale numerica {t_num:.2f} s, forma chiusa {t_cf:.3f} s (x{t_num / max(t_cf, 1e-12):.0f})", "",
             f"{'famiglia':18s} {'casi':>6s} {'chiusa':>6s} {'catena':>6s} {'max|dE|':>9s} {'max|dps|':>9s} "
             f"{'max|dpb|':>9s} {'max|dnbar|':>10s}  esito"]
    fams = list(dict.fromkeys(r[0] for r in rows)) + ["TUTTI"]
    ok_all = True
    for f in fams:
        R = [r for r in rows if f == "TUTTI" or r[0] == f]
        d = np.array([r[3:7] for r in R])
        mx = d.max(0)
        ok = mx[0] <= TOL["E"] and mx[1] <= TOL["ps"] and mx[2] <= TOL["pb"] and mx[3] <= TOL["nbar"]
        ok_all &= ok
        nc = sum(bool(r[2]) for r in R)
        lines.append(f"{f:18s} {len(R):6d} {nc:6d} {len(R) - nc:6d} {mx[0]:9.1e} {mx[1]:9.1e} {mx[2]:9.1e} "
                     f"{mx[3]:10.1e}  {'OK' if ok else 'NO'}")
    arb = [r for r in rows if r[8] != "numerica"]
    if arb:
        lines += ["", f"Casi in cui la catena numerica di riferimento si scosta dalla forma chiusa oltre 1/100 delle soglie: {len(arb)};",
                  "  per questi lo scarto in tabella e' quello contro l'arbitro (stessa catena risolta a 40 cifre con mpmath,",
                  "  o, oltre 30 stati per livello, risolta in doppia precisione con la riga di normalizzazione); fra parentesi",
                  "  lo scarto (E o nbar) della catena di riferimento dall'arbitro:"]
        for r in arb[:15]:
            lines.append(f"  {r[0]:16s} N={r[1]:2d} modi={r[7]:2d} |dE| {r[3]:.1e} |dps| {r[4]:.1e} |dpb| {r[5]:.1e} "
                         f"|dnbar| {r[6]:.1e}  {r[8]}")
    lost = [r for r in rows if r[1] >= nmin and not r[2]]
    lines += ["", f"N >= {nmin} risolti con la catena perche' la forma chiusa non era utilizzabile: {len(lost)}"]
    for r in lost[:10]:
        lines.append(f"  {r}")
    lines += ["", "Per N: " + ", ".join(f"N={N}: {np.max([max(r[3:6]) for r in rows if r[1] == N]):.1e}"
                                           for N in sorted({r[1] for r in rows}) if N <= 8)]
    lines += ["", "ESITO: " + ("tutte le soglie rispettate" if ok_all else "SOGLIE SUPERATE")]
    return "\n".join(lines) + "\n", ok_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="tutto", choices=["ddx", "mfm", "tutto"])
    ap.add_argument("--n", type=int, default=20000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    ok = True
    if a.what in ("ddx", "tutto"):
        txt, o = report("un modo (DDX)", *valida_ddx(a.n), B.N_MIN_1)
        print(txt)
        open(os.path.join(OUT, "blocchi_ddx.txt"), "w").write(txt)
        ok &= o
    if a.what in ("mfm", "tutto"):
        txt, o = report("modi multipli (MFM)", *valida_mfm(a.n), 2)      # N = 2: blocco_chiuso.tmg_n2
        print(txt)
        open(os.path.join(OUT, "blocchi_mfm.txt"), "w").write(txt)
        ok &= o
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
