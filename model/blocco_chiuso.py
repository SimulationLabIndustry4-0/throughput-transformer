"""Linea a due macchine del modello a tempo deterministico (Buzacott/Gershwin) in FORMA CHIUSA, compilata con numba.
Stesso modello, stesse convenzioni e stesse uscite di baseline_ddx.two_machine_num (un modo di guasto per macchina) e di
baseline_mfm.two_machine_mfm_num (modi multipli); qui cambia solo COME si risolve il blocco.

Un modo per macchina (DDX). Fonte: S. B. Gershwin, dispense MIT 2.852 "Transfer lines" (2010), slide 94-95 "Summary of Steady-State Probabilities" (= Gershwin 1994,
Manufacturing Systems Engineering, cap. 3, sez. 3.6 / 3.7 "Deterministic processing time model"). Stati (n, a1, a2) con
a = 1 operativa, a = 0 guasta; con C costante di normalizzazione
    Y1 = (r1 + r2 - r1 r2 - r1 p2) / (p1 + p2 - p1 p2 - p1 r2),  Y2 = (r1 + r2 - r1 r2 - p1 r2) / (p1 + p2 - p1 p2 - r1 p2),
    X = Y2 / Y1,
    interni (2 <= n <= N-2):  p(n, a1, a2) = C X^n Y1^a1 Y2^a2,
    confine basso: p(0,0,1) = C X (r1 + r2 - r1 r2 - r1 p2) / (r1 p2),  p(1,0,0) = C X,  p(1,0,1) = C X Y2,
                   p(1,1,1) = C X (r1 + r2 - r1 r2 - r1 p2) / (p2 (p1 + p2 - p1 p2 - r1 p2)),
    confine alto:  p(N-1,0,0) = C X^(N-1),  p(N-1,1,0) = C X^(N-1) Y1,
                   p(N-1,1,1) = C X^(N-1) (r1 + r2 - r1 r2 - p1 r2) / (p1 (p1 + p2 - p1 p2 - p1 r2)),
                   p(N,1,0) = C X^(N-1) (r1 + r2 - r1 r2 - p1 r2) / (p1 r2),
    tutti gli altri stati 0 (transitori). Con efficienze uguali X = 1: nessun caso particolare, perche' le somme sulle n
    si fanno termine a termine (al piu' 60 termini) invece che con la serie geometrica chiusa.
Validita': verificata contro la catena numerica in model/valida_forma_chiusa.py (soglia N_MIN_1 sotto la quale si usa la
catena, compilata anch'essa).

Modi multipli (MFM). Fonte: T. Tolio, A. Matta, S. B. Gershwin (2002), IIE Transactions 34(1), 51-62 (TMG02),
sez. 4-5 e app. A. Notazione dell'articolo: a monte modi u_i (p_i, r_i), i = 1..s, a valle d_j (q_j, rho_j), j = 1..t,
P^U = sum p_i, P^D = sum q_j. Interni (eq. 35): p(n, a1, a2) = sum_m C_m X_m^n U_{i,m}^[a1 = u_i] D_{j,m}^[a2 = d_j], con
K_m radici del polinomio (23) diverse dalla radice K = 1 (eq. 25, 57-58: C_R = 0), e (eq. 21, 22, 24)
    U_{i,m} = p_i / (K_m - 1 + r_i),  D_{j,m} = q_j / (1/K_m - 1 + rho_j),  X_m = [1 - P^U + sum_i U_{i,m} r_i] / K_m.
Radici (app. A, p. 61): una e una sola fra due poli consecutivi (poli 1 - r_i in (0,1) e 1/(1 - rho_j) > 1), due
nell'intervallo fra l'ultimo polo a monte e il primo a valle, di cui una e' K = 1. Qui si cerca lo zero della funzione
deflazionata h(K) = F(K)/(K - 1) = b(K) - a(K) - (K - 1) a(K) b(K), con a(K) = sum_i p_i/(K - 1 + r_i) e
b(K) = sum_j q_j/(1 - K(1 - rho_j)) (si ricava da (23) con A(1) = B(1) = 1): F ha s + t radici, h ne ha s + t - 1, una per
intervallo, e in ogni intervallo h va da -inf (estremo sinistro) a +inf (destro). Con efficienze uguali h(1) = 0: la radice
K = 1 resta fra le s + t - 1 (le soluzioni distinte restano s + t - 1, e (54)-(55) non vincolano piu' la sua C).
Ogni radice si trova per bisezione nella distanza dal polo piu' vicino (precisione relativa piena anche quando p e' piccolo
e la radice cade vicinissima al polo). Stati di confine: eq. (36)-(51); costanti C_m: eq. (59)-(61) (sistema di s + t + 1
equazioni, rango s + t - 1: come a p. 57 si scarta una equazione di (59) e una di (60) e si risolve il sistema quadrato
con LU, colonne scalate per X_m^N e righe per la grandezza dei loro addendi; se il residuo su tutte le righe supera
1e-10 si risolve ai minimi quadrati). Le uscite (E, P_s, P_b, nbar)
si ottengono dalle somme sulle n, senza costruire gli stati.
"""
from __future__ import annotations

import numpy as np
from numba import njit

N_MIN_1 = 3        # forma chiusa a un modo usata per N >= N_MIN_1 (sotto: catena compilata); fissato in valida_forma_chiusa.py
N_MIN_M = 3        # idem per i modi multipli
NEG_TOL = 1e-12    # probabilita' negative tollerate (relative al totale) prima di passare alla catena


# ----------------------------------------------------------------------------------------------- un modo per macchina
@njit(cache=True)
def tm1_chain(r1, p1, r2, p2, N):
    """Catena (n, a1, a2) costruita e risolta come baseline_ddx.two_machine_num (stessa matrice, stessa normalizzazione,
    stesso taglio dei negativi), compilata. Ritorna (E, ps, pb, nbar)."""
    S = 4 * (N + 1)
    P = np.zeros((S, S))
    rate = np.zeros(S)
    for n in range(N + 1):
        can1 = n < N
        can2 = n > 0
        for a1 in range(2):
            for a2 in range(2):
                s = 4 * n + 2 * a1 + a2
                # esiti per macchina: (prob, nuovo stato, produce), al piu' due
                if a1 == 1:
                    if can1:
                        q1a, b1a, w1a, q1b, b1b, w1b, m1 = p1, 0, 0, 1.0 - p1, 1, 1, 2
                    else:
                        q1a, b1a, w1a, q1b, b1b, w1b, m1 = 1.0, 1, 0, 0.0, 0, 0, 1
                else:
                    q1a, b1a, w1a, q1b, b1b, w1b, m1 = r1, 1, 1 if can1 else 0, 1.0 - r1, 0, 0, 2
                if a2 == 1:
                    if can2:
                        q2a, b2a, w2a, q2b, b2b, w2b, m2 = p2, 0, 0, 1.0 - p2, 1, 1, 2
                    else:
                        q2a, b2a, w2a, q2b, b2b, w2b, m2 = 1.0, 1, 0, 0.0, 0, 0, 1
                else:
                    q2a, b2a, w2a, q2b, b2b, w2b, m2 = r2, 1, 1 if can2 else 0, 1.0 - r2, 0, 0, 2
                for u in range(m1):
                    if u == 0:
                        q1, b1, w1 = q1a, b1a, w1a
                    else:
                        q1, b1, w1 = q1b, b1b, w1b
                    for v in range(m2):
                        if v == 0:
                            q2, b2, w2 = q2a, b2a, w2a
                        else:
                            q2, b2, w2 = q2b, b2b, w2b
                        q = q1 * q2
                        if q == 0.0:
                            continue
                        P[s, 4 * (n + w1 - w2) + 2 * b1 + b2] += q
                        rate[s] += q * w2
    A = P.T - np.eye(S)
    A[S - 1, :] = 1.0
    rhs = np.zeros(S)
    rhs[S - 1] = 1.0
    pi = np.linalg.solve(A, rhs)
    tot = 0.0
    for i in range(S):
        if pi[i] < 0.0:
            pi[i] = 0.0
        tot += pi[i]
    E = 0.0
    nbar = 0.0
    for i in range(S):
        pi[i] /= tot
        E += pi[i] * rate[i]
        nbar += (i // 4) * pi[i]
    ps = pi[1] + pi[3]
    pb = pi[4 * N + 2] + pi[4 * N + 3]
    return E, ps, pb, nbar


@njit(cache=True)
def tm1_closed(r1, p1, r2, p2, N):
    """Forma chiusa di Gershwin (slide 94-95), N >= 3. Ritorna (E, ps, pb, nbar, ok); ok = False se un denominatore non e'
    positivo o una probabilita' esce negativa (allora il chiamante usa la catena)."""
    n1 = r1 + r2 - r1 * r2 - r1 * p2
    n2 = r1 + r2 - r1 * r2 - p1 * r2
    d1 = p1 + p2 - p1 * p2 - p1 * r2
    d2 = p1 + p2 - p1 * p2 - r1 * p2
    if not (n1 > 0.0 and n2 > 0.0 and d1 > 0.0 and d2 > 0.0 and p1 > 0.0 and p2 > 0.0 and r1 > 0.0 and r2 > 0.0):
        return 0.0, 0.0, 0.0, 0.0, False
    Y1 = n1 / d1
    Y2 = n2 / d2
    X = Y2 / Y1
    # pesi w(n) = X^n / X^m, m = N - 1 se X > 1 (cosi' tutti i pesi sono <= 1 e niente trabocchi)
    m = N - 1 if X > 1.0 else 1
    lX = np.log(X)
    w1 = np.exp((1 - m) * lX)
    wN1 = np.exp((N - 1 - m) * lX)
    # stati di confine (C = 1)
    p001 = w1 * n1 / (r1 * p2)
    p100 = w1
    p101 = w1 * Y2
    p111 = w1 * n1 / (p2 * d2)
    q00 = wN1
    q10 = wN1 * Y1
    q11 = wN1 * n2 / (p1 * d1)
    pN10 = wN1 * n2 / (p1 * r2)
    # interni: somma su n = 2..N-2 dei pesi, e di n per i pesi
    s0 = 0.0
    s1 = 0.0
    for n in range(2, N - 1):
        w = np.exp((n - m) * lX)
        s0 += w
        s1 += n * w
    g = (1.0 + Y1) * (1.0 + Y2)        # somma su (a1, a2) di Y1^a1 Y2^a2
    tot = p001 + p100 + p101 + p111 + s0 * g + q00 + q10 + q11 + pN10
    nbar = 1.0 * (p100 + p101 + p111) + s1 * g + (N - 1) * (q00 + q10 + q11) + N * pN10
    # E come in two_machine_num: probabilita' che M2 produca nella transizione, (1 - p2) se operativa, r2 se guasta,
    # con n >= 1
    E = ((1.0 - p2) * (p101 + p111) + r2 * p100 + s0 * (1.0 + Y1) * ((1.0 - p2) * Y2 + r2)
         + (1.0 - p2) * q11 + r2 * (q00 + q10) + r2 * pN10)
    return E / tot, p001 / tot, pN10 / tot, nbar / tot, True


@njit(cache=True)
def tm1(r1, p1, r2, p2, N):
    """Blocco a un modo: forma chiusa per N >= N_MIN_1, altrimenti (o se la forma chiusa non e' utilizzabile) catena
    compilata. Ritorna (E, ps, pb, nbar, usata_forma_chiusa)."""
    if N >= N_MIN_1:
        E, ps, pb, nbar, ok = tm1_closed(r1, p1, r2, p2, N)
        if ok:
            return E, ps, pb, nbar, True
    E, ps, pb, nbar = tm1_chain(r1, p1, r2, p2, N)
    return E, ps, pb, nbar, False


# ----------------------------------------------------------------------------------------------- modi multipli (TMG02)
@njit(cache=True)
def _terms(p, r, q, rho, atype, k, sgn, d, gu, gd):
    """Scrive in gu, gd i fattori K - 1 + r_i e 1 - K (1 - rho_j) per K = polo + sgn * d, dove il polo e' 1 - r_k
    (atype 0) o 1/(1 - rho_k) (atype 1); le differenze fra poli sono calcolate senza cancellazione. Ritorna (K, K - 1)."""
    if atype == 0:
        rk = r[k]
        for i in range(p.size):
            gu[i] = (r[i] - rk) + sgn * d
        for j in range(q.size):
            gd[j] = (rk + rho[j] - rk * rho[j]) - sgn * d * (1.0 - rho[j])
        return (1.0 - rk) + sgn * d, -rk + sgn * d
    rk = rho[k]
    c = rk / (1.0 - rk)
    for i in range(p.size):
        gu[i] = (c + r[i]) + sgn * d
    for j in range(q.size):
        gd[j] = (rho[j] - rk) / (1.0 - rk) - sgn * d * (1.0 - rho[j])
    return 1.0 / (1.0 - rk) + sgn * d, c + sgn * d


@njit(cache=True)
def _h(p, r, q, rho, atype, k, sgn, d, gu, gd):
    """h(K) = b - a - (K - 1) a b, con a = sum p_i / (K - 1 + r_i), b = sum q_j / (1 - K (1 - rho_j))."""
    K, km1 = _terms(p, r, q, rho, atype, k, sgn, d, gu, gd)
    a = 0.0
    for i in range(p.size):
        a += p[i] / gu[i]
    b = 0.0
    for j in range(q.size):
        b += q[j] / gd[j]
    return b - a - km1 * a * b


@njit(cache=True)
def _h_dh(p, r, q, rho, atype, k, sgn, d, gu, gd):
    """h e la sua derivata rispetto a d (K = polo + sgn d): dh/dd = sgn h'(K), con
    h' = b' - a' - a b - (K - 1)(a' b + a b'), a' = -sum p_i/gu_i^2, b' = sum q_j (1 - rho_j)/gd_j^2."""
    K, km1 = _terms(p, r, q, rho, atype, k, sgn, d, gu, gd)
    a = 0.0
    da = 0.0
    for i in range(p.size):
        x = p[i] / gu[i]
        a += x
        da -= x / gu[i]
    b = 0.0
    db = 0.0
    for j in range(q.size):
        x = q[j] / gd[j]
        b += x
        db += x * (1.0 - rho[j]) / gd[j]
    h = b - a - km1 * a * b
    dh = db - da - a * b - km1 * (da * b + a * db)
    return h, sgn * dh


@njit(cache=True)
def _root(p, r, q, rho, ta, ka, tb, kb, L, gu, gd):
    """Radice di h nell'intervallo (polo sinistro (ta, ka), polo destro (tb, kb)) di ampiezza L. Ritorna l'ancora e la
    distanza (atype, k, sgn, d) cosi' che i fattori si ricalcolino esatti con _terms. Newton nella distanza dal polo
    piu' vicino, protetto dall'intervallo che contiene la radice (passo di bisezione, geometrica se l'intervallo copre
    molti ordini di grandezza, quando Newton esce dall'intervallo)."""
    hm = _h(p, r, q, rho, ta, ka, 1.0, 0.5 * L, gu, gd)
    if hm == 0.0:
        return ta, ka, 1.0, 0.5 * L
    if hm > 0.0:            # radice nella meta' sinistra: d dal polo sinistro, h < 0 vicino al polo
        at, k, sgn, want = ta, ka, 1.0, -1.0
    else:                   # meta' destra: d dal polo destro, h > 0 vicino al polo
        at, k, sgn, want = tb, kb, -1.0, 1.0
    hi = 0.5 * L
    # estremo sinistro con il segno del lato del polo: si scende di 1e-3 alla volta (di solito basta un passo)
    lo = hi * 1e-3
    while True:
        hv = _h(p, r, q, rho, at, k, sgn, lo, gu, gd)
        if hv == 0.0:
            return at, k, sgn, lo
        if hv * want > 0.0:
            break
        hi = lo
        lo *= 1e-3
        if lo < 1e-290:
            return at, k, sgn, lo
    # h(lo) ha il segno 'want' (lato del polo), h(hi) il segno opposto. Prima bisezione geometrica finche' hi <= 4 lo
    # (vicino al polo h ~ -p/d e Newton farebbe solo raddoppiare d), poi Newton protetto (rtsafe): passo di bisezione se
    # Newton esce dall'intervallo o non dimezza il passo precedente.
    while hi > 4.0 * lo:
        mid = np.sqrt(lo * hi)
        hv = _h(p, r, q, rho, at, k, sgn, mid, gu, gd)
        if hv == 0.0:
            return at, k, sgn, mid
        if hv * want > 0.0:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    dxold = hi - lo
    dx = dxold
    hv, dv = _h_dh(p, r, q, rho, at, k, sgn, x, gu, gd)
    for _ in range(200):
        if hv == 0.0:
            break
        if hv * want > 0.0:
            lo = x
        else:
            hi = x
        nx = x - hv / dv if dv != 0.0 else lo
        if abs(nx - x) <= 1e-15 * x:                               # Newton gia' convergente
            if nx > lo and nx < hi:
                x = nx
            break
        if hi - lo <= 1e-15 * x:                                   # intervallo ridotto alla precisione di macchina
            break
        if not (nx > lo and nx < hi) or abs(2.0 * hv) > abs(dxold * dv):
            dxold = dx
            dx = 0.5 * (hi - lo)
            nx = lo + dx
        else:
            dxold = dx
            dx = nx - x
        if abs(nx - x) <= 1e-15 * x or nx <= lo or nx >= hi:
            x = nx if (nx > lo and nx < hi) else x
            break
        x = nx
        hv, dv = _h_dh(p, r, q, rho, at, k, sgn, x, gu, gd)
    return at, k, sgn, x


@njit(cache=True)
def tmg_closed(p, r, q, rho, N):
    """Linea a due macchine con modi multipli in forma chiusa (TMG02), N >= 3, tutte le p e q > 0, r distinte fra loro
    a monte e rho distinte a valle (modi gia' fusi). Ritorna (E, ps[s], pb[t], nbar, ok, residuo)."""
    s = p.size
    t = q.size
    R1 = s + t - 1
    PU = p.sum()
    PD = q.sum()
    ps = np.zeros(s)
    pb = np.zeros(t)
    gu = np.empty(s)
    gd = np.empty(t)
    # poli ordinati: a monte 1 - r crescente (r decrescente), a valle 1/(1 - rho) crescente (rho crescente)
    ou = np.argsort(-r)
    od = np.argsort(rho)
    # intervalli: (tipo sx, indice sx, tipo dx, indice dx, ampiezza)
    ta = np.empty(R1, np.int64)
    ka = np.empty(R1, np.int64)
    tb = np.empty(R1, np.int64)
    kb = np.empty(R1, np.int64)
    LL = np.empty(R1)
    m = 0
    for i in range(s - 1):
        ta[m], ka[m], tb[m], kb[m] = 0, ou[i], 0, ou[i + 1]
        LL[m] = r[ou[i]] - r[ou[i + 1]]
        m += 1
    ta[m], ka[m], tb[m], kb[m] = 0, ou[s - 1], 1, od[0]
    LL[m] = rho[od[0]] / (1.0 - rho[od[0]]) + r[ou[s - 1]]
    m += 1
    for j in range(t - 1):
        a_, b_ = rho[od[j]], rho[od[j + 1]]
        ta[m], ka[m], tb[m], kb[m] = 1, od[j], 1, od[j + 1]
        LL[m] = (b_ - a_) / ((1.0 - a_) * (1.0 - b_))
        m += 1
    # radici, U, D, X per ogni radice
    U = np.empty((R1, s))
    D = np.empty((R1, t))
    K = np.empty(R1)
    X = np.empty(R1)
    for m in range(R1):
        at, k, sgn, d = _root(p, r, q, rho, ta[m], ka[m], tb[m], kb[m], LL[m], gu, gd)
        Km, km1 = _terms(p, r, q, rho, at, k, sgn, d, gu, gd)
        K[m] = Km
        a = 1.0 - PU
        for i in range(s):
            U[m, i] = p[i] / gu[i]
            a += U[m, i] * r[i]
        for j in range(t):
            D[m, j] = q[j] * Km / gd[j]
        X[m] = a / Km
    # potenze scalate xp[m, n] = X^n / sc_m, sc_m = |X|^N se |X| > 1 (tutte <= 1 in modulo)
    xp = np.empty((R1, N + 1))
    G0 = np.zeros(R1)
    G1 = np.zeros(R1)
    for m in range(R1):
        ax = abs(X[m])
        lsc = N * np.log(ax) if ax > 1.0 else 0.0
        sg = 1.0 if X[m] > 0 else -1.0
        for n in range(N + 1):
            v = np.exp(n * np.log(ax) - lsc) if ax > 0.0 else (1.0 if n == 0 else 0.0)
            xp[m, n] = v * (sg ** n)
        for n in range(2, N - 1):
            G0[m] += xp[m, n]
            G1[m] += n * xp[m, n]
    # somme per radice
    SU = np.zeros(R1)
    SD = np.zeros(R1)
    SUr = np.zeros(R1)
    SDr = np.zeros(R1)
    SU1r = np.zeros(R1)   # sum U_i (1 - r_i)
    SD1r = np.zeros(R1)   # sum D_j (1 - rho_j)
    for m in range(R1):
        for i in range(s):
            SU[m] += U[m, i]
            SUr[m] += U[m, i] * r[i]
            SU1r[m] += U[m, i] * (1.0 - r[i])
        for j in range(t):
            SD[m] += D[m, j]
            SDr[m] += D[m, j] * rho[j]
            SD1r[m] += D[m, j] * (1.0 - rho[j])
    ii = np.argmax(p)      # (37), (43), (47), (50) valgono per ogni i / j: si usa il modo con p (q) massima
    jj = np.argmax(q)
    # righe del sistema (59) (s righe), (60) (t righe), (61) normalizzazione; colonne = C'_m = C_m sc_m
    A = np.zeros((s + t + 1, R1))
    Amag = np.zeros(s + t + 1)          # grandezza degli addendi di ogni riga (per scalarla senza gonfiare gli zeri)
    rhs = np.zeros(s + t + 1)
    for m in range(R1):
        base59 = xp[m, N - 1] * (SUr[m] * SDr[m] + (1.0 - PU) * SDr[m]) + xp[m, N] * K[m] * SD1r[m]
        for i in range(s):
            l59 = PU / p[i] * xp[m, N - 1] * U[m, i] * K[m]
            A[i, m] = l59 - base59
            Amag[i] = max(Amag[i], abs(l59) + abs(base59))
        base60 = xp[m, 1] * (SUr[m] * SDr[m] + (1.0 - PD) * SUr[m]) + xp[m, 0] * SU1r[m] / K[m]
        for j in range(t):
            l60 = PD / q[j] * xp[m, 1] * D[m, j] / K[m]
            A[s + j, m] = l60 - base60
            Amag[s + j] = max(Amag[s + j], abs(l60) + abs(base60))
    # coefficienti delle probabilita' di confine (vettori su m)
    c_ps = np.zeros((s, R1))
    c_pb = np.zeros((t, R1))
    c111 = np.zeros(R1)
    cN111 = np.zeros(R1)
    for m in range(R1):
        c111[m] = xp[m, 1] * D[m, jj] / K[m] / q[jj]                       # (43)
        cN111[m] = xp[m, N - 1] * U[m, ii] * K[m] / p[ii]                  # (47)
        for i in range(s):                                                 # (37)
            c_ps[i, m] = ((1.0 - r[i]) / r[i] * xp[m, 0] * U[m, i] / K[m]
                          + p[i] * (1.0 - PD) / (q[jj] * r[i]) * xp[m, 1] * D[m, jj] / K[m])
        for j in range(t):                                                 # (50)
            c_pb[j, m] = ((1.0 - rho[j]) / rho[j] * xp[m, N] * D[m, j] * K[m]
                          + q[j] * (1.0 - PU) / (p[ii] * rho[j]) * xp[m, N - 1] * U[m, ii] * K[m])
    # totale per livello (coefficienti): n=0 sum ps; n=1 (40)-(43); interni (35); n=N-1 (44)-(47); n=N sum pb
    cL1 = np.zeros(R1)
    cLN1 = np.zeros(R1)
    cT = np.zeros(R1)
    for m in range(R1):
        cL1[m] = xp[m, 1] * (SU[m] * SD[m] + SU[m]) + c111[m]
        cLN1[m] = xp[m, N - 1] * (SU[m] * SD[m] + SD[m]) + cN111[m]
        cT[m] = c_ps[:, m].sum() + cL1[m] + G0[m] * (1.0 + SU[m]) * (1.0 + SD[m]) + cLN1[m] + c_pb[:, m].sum()
    for m in range(R1):
        A[s + t, m] = cT[m]
        Amag[s + t] = max(Amag[s + t], abs(cT[m]))
    rhs[s + t] = 1.0
    # righe scalate con la grandezza dei loro addendi (il sistema e' compatibile: cambia solo il condizionamento)
    for row in range(s + t + 1):
        if Amag[row] > 0.0:
            A[row] /= Amag[row]
            rhs[row] /= Amag[row]
    # sistema quadrato come in TMG02 p. 57 (una equazione di (59) e una di (60) sono dipendenti e si scartano: qui
    # l'ultima di ciascun gruppo), risolto con LU; controllo del residuo su tutte le righe e, se serve, minimi quadrati
    sel = np.empty(R1, np.int64)
    c = 0
    for row in range(s - 1):
        sel[c] = row
        c += 1
    for row in range(s, s + t - 1):
        sel[c] = row
        c += 1
    sel[c] = s + t
    res = np.inf
    C = np.zeros(R1)
    try:
        C = np.linalg.solve(A[sel], rhs[sel])
        res = np.abs(A @ C - rhs).max()
    except Exception:  # noqa: BLE001  (matrice singolare: minimi quadrati)
        res = np.inf
    if not res < 1e-10:
        C, _, _, _ = np.linalg.lstsq(A, rhs)
        res = np.abs(A @ C - rhs).max()
    tot = (cT * C).sum()
    for i in range(s):
        ps[i] = (c_ps[i] * C).sum() / tot
    for j in range(t):
        pb[j] = (c_pb[j] * C).sum() / tot
    p111 = (c111 * C).sum() / tot
    pN111 = (cN111 * C).sum() / tot
    # E come in two_machine_mfm_num: M2 produce con prob. 1 - P^D se operativa, rho_j se guasta nel modo j; n >= 1
    E = 0.0
    nbar = 0.0
    for m in range(R1):
        e1 = (1.0 - PD) * xp[m, 1] * SU[m] + xp[m, 1] * SU[m] * SDr[m]
        ei = G0[m] * (1.0 + SU[m]) * ((1.0 - PD) + SDr[m])
        eN1 = xp[m, N - 1] * SDr[m] * (1.0 + SU[m])
        E += C[m] * (e1 + ei + eN1) / tot
        nbar += C[m] * (cL1[m] + G1[m] * (1.0 + SU[m]) * (1.0 + SD[m]) + (N - 1) * cLN1[m]
                        + N * c_pb[:, m].sum()) / tot
    for j in range(t):
        E += rho[j] * pb[j]
    E += (1.0 - PD) * (p111 + pN111)
    ok = res < 1e-8 and E > 0.0 and E <= 1.0 and p111 >= -NEG_TOL and pN111 >= -NEG_TOL
    for i in range(s):
        ok = ok and ps[i] >= -NEG_TOL
    for j in range(t):
        ok = ok and pb[j] >= -NEG_TOL
    return E, ps, pb, nbar, ok, res


@njit(cache=True)
def tmg_n2(p, r, q, rho):
    """Blocco a modi multipli con N = 2, in forma chiusa (derivazione nostra, non nelle fonti: TMG02 vale per N >= 3).
    Con N = 2 gli stati non transitori sono (0, u_i, 1), (1, 1, 1), (1, u_i, d_j) e (2, 1, d_j): (1, u_i, 1) e (1, 1, d_j)
    sono transitori come in TMG02 (26) (N - 1 = 1), gli altri per le stesse ragioni (una macchina affamata o bloccata non
    si guasta). Con pi(1,1,1) = 1:
      (1, u_i, d_j): entra solo da (1,1,1) con due guasti insieme e vi resta se nessuna e' riparata,
                     pi = p_i q_j / (1 - (1 - r_i)(1 - rho_j));
      (0, u_i, 1):   esce solo con la riparazione di M1, r_i pi = p_i (1 - P^D) + sum_j pi(1,u_i,d_j) (1 - r_i) rho_j;
      (2, 1, d_j):   esce solo con la riparazione di M2, rho_j pi = q_j (1 - P^U) + sum_i pi(1,u_i,d_j) r_i (1 - rho_j).
    Ritorna (E, ps[s], pb[t], nbar) con le stesse definizioni di tmg_closed (vale anche con p = 0)."""
    s = p.size
    t = q.size
    PU = p.sum()
    PD = q.sum()
    ps = np.zeros(s)
    pb = np.zeros(t)
    tot = 1.0
    E = 1.0 - PD
    nbar = 1.0
    for i in range(s):
        ps[i] = p[i] * (1.0 - PD)
    for j in range(t):
        pb[j] = q[j] * (1.0 - PU)
    for i in range(s):
        for j in range(t):
            x = p[i] * q[j] / (r[i] + rho[j] - r[i] * rho[j])
            tot += x
            nbar += x
            E += rho[j] * x
            ps[i] += x * (1.0 - r[i]) * rho[j]
            pb[j] += x * r[i] * (1.0 - rho[j])
    for i in range(s):
        ps[i] /= r[i]
        tot += ps[i]
    for j in range(t):
        pb[j] /= rho[j]
        tot += pb[j]
        E += rho[j] * pb[j]
        nbar += 2.0 * pb[j]
    for i in range(s):
        ps[i] /= tot
    for j in range(t):
        pb[j] /= tot
    return E / tot, ps, pb, nbar / tot


@njit(cache=True)
def _merge_nb(p, r):
    """Come baseline_mfm._merge (np.unique): r distinte in ordine crescente, p sommate, indice del gruppo."""
    o = np.argsort(r, kind="mergesort")
    inv = np.empty(r.size, np.int64)
    ru = np.empty(r.size)
    g = -1
    for idx in range(r.size):
        i = o[idx]
        if g < 0 or r[i] != ru[g]:
            g += 1
            ru[g] = r[i]
        inv[i] = g
    ru = ru[:g + 1].copy()
    qu = np.zeros(g + 1)
    for i in range(r.size):
        qu[inv[i]] += p[i]
    return qu, ru, inv


@njit(cache=True)
def tmg_block(p1, r1, p2, r2, N):
    """Blocco a modi multipli completo: fonde i modi con la stessa r, toglie i modi con p = 0 (stati non raggiungibili,
    P_s = P_b = 0), usa tmg_n2 per N = 2 e tmg_closed per N >= 3, riparte P_s e P_b dei gruppi sui modi originali in
    proporzione alle p (stessa r: stessa durata). Ritorna (E, ps, pb, nbar, ok, stati della catena equivalente)."""
    q1, s1, inv1 = _merge_nb(p1, r1)
    q2, s2, inv2 = _merge_nb(p2, r2)
    m1 = q1.size
    m2 = q2.size
    states = (N + 1) * (m1 + 1) * (m2 + 1)
    ps = np.zeros(p1.size)
    pb = np.zeros(p2.size)
    if N == 2:
        if s1.min() <= 0.0 or s2.min() <= 0.0:
            return 0.0, ps, pb, 0.0, False, states
        E, psg, pbg, nbar = tmg_n2(q1, s1, q2, s2)
    else:
        n1 = 0
        n2 = 0
        for i in range(m1):
            n1 += q1[i] > 0.0
        for j in range(m2):
            n2 += q2[j] > 0.0
        if n1 == 0 or n2 == 0 or s1.max() >= 1.0 or s2.max() >= 1.0:
            return 0.0, ps, pb, 0.0, False, states
        a1 = np.empty(n1, np.int64)
        a2 = np.empty(n2, np.int64)
        c = 0
        for i in range(m1):
            if q1[i] > 0.0:
                a1[c] = i
                c += 1
        c = 0
        for j in range(m2):
            if q2[j] > 0.0:
                a2[c] = j
                c += 1
        E, psk, pbk, nbar, ok, _ = tmg_closed(q1[a1], s1[a1], q2[a2], s2[a2], N)
        if not ok:
            return 0.0, ps, pb, 0.0, False, states
        psg = np.zeros(m1)
        pbg = np.zeros(m2)
        for c in range(n1):
            psg[a1[c]] = psk[c]
        for c in range(n2):
            pbg[a2[c]] = pbk[c]
    for i in range(p1.size):
        g = inv1[i]
        if q1[g] > 0.0:
            ps[i] = psg[g] * (p1[i] / q1[g])
    for j in range(p2.size):
        g = inv2[j]
        if q2[g] > 0.0:
            pb[j] = pbg[g] * (p2[j] / q2[g])
    return E, ps, pb, nbar, True, states
