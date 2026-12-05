"""Baseline analitica per linee seriali con buffer finiti (BAS) e tempi generali: decomposizione di
Bierbooms, Adan, van Vuuren (2010), "Approximate analysis of single-server tandem queues with finite buffers",
Eurandom 2010-014.

Stesso modello del simulatore: M0 mai affamata, ultima mai bloccata, BAS, b_i = posti di attesa ESCLUSA la macchina
(nel paper il sottosistema ha livelli 0..b+2, b+2 = server di arrivo bloccato). Ogni tempo e' descritto solo da media
e SCV e approssimato con Erlang_{k-1,k} (SCV < 1) o iperesponenziale H2 a medie bilanciate (SCV > 1), eq. (2)-(3).

Implementazione (sez. 2-6 del paper):
  - sottosistema L_i = buffer B_i tra M_{i-1} (server di arrivo, tempo A_i i.i.d., eq. 1) e M_i (server di partenza,
    processo di servizio markoviano con le situazioni (i) bloccato-poi-sbloccato, (ii) buffer a valle appena pieno,
    (iii) buffer a valle non pieno; transizioni p^{b,nf}, p^{f,nf}, p^{nf,f});
  - QBD a livelli 0..b+2 risolta come catena finita (sparsa) invece che con il metodo matrice-geometrico: stesso
    risultato, piu' semplice;
  - iterazione: passo 1 da L_1 a L_{N-1} (E(A_i) da Little + conservazione del flusso, SCV da eq. 1), passo 2 da
    L_{N-2} a L_1 (momenti di D^b, D^f e probabilita' di transizione dal sottosistema a valle), convergenza sui TH.
Differenze dichiarate rispetto al testo: al livello b+2 il server di arrivo riparte con il vettore iniziale alpha_A
(il testo usa la fase 1, equivalente per le Erlang ma non per la H2); SCV minimo SCV_MIN per limitare il numero di fasi
(il paper testa SCV >= 0,5; le stazioni quasi deterministiche del nostro dataset vengono approssimate);
p^{nf,f} calcolata CONDIZIONATA alla situazione (iii) (PNFF_COND): la formula incondizionata del testo conta anche gli
arrivi che seguono un riempimento e, su linee esponenziali confrontate con la catena esatta, sottostima il TH del 2-6%
con buffer >= 1 (il paper riporta errori < 2% per SCV = 1).
Uso: python model/baseline_bas.py   -> piccolo controllo (2 stazioni esponenziali, soluzione esatta nota)
"""
import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SCV_MIN = 0.1          # al massimo 10 fasi per i tempi di servizio
SCV_MIN_D = 0.2        # al massimo 5 fasi per D^b, D^f (tempi aggregati)
TINY = 1e-12
PNFF_COND = True       # p^{nf,f} condizionata alla situazione (iii): vedi solve_subsystem
A2_AOR = False         # True: E[A^2] dalla eq. (3) dell'articolo AOR 2013 (Ann Oper Res 209:67-84, p. 71 e App. A),
                       # combinato con E[A] di Little; False: SCV della rappresentazione applicato a E[A] (rapporto 2010)


# ------------------------------------------------------------------ distribuzioni di tipo fase
class PH:
    def __init__(self, a, T):
        self.a, self.T = np.asarray(a, float), np.asarray(T, float)
        self.t = -self.T.sum(1)
        self.n = len(self.a)

    def moments(self):
        N = np.linalg.inv(-self.T)
        m1 = self.a @ N.sum(1)
        m2 = 2 * self.a @ (N @ N).sum(1)
        return m1, m2


def ph_fit(mean, scv, scv_min=SCV_MIN):
    """Eq. (2)-(3) del paper. None se la media e' (quasi) nulla."""
    if mean <= TINY:
        return None
    scv = max(float(scv), scv_min)
    if abs(scv - 1) < 1e-9:
        return PH([1.0], [[-1 / mean]])
    if scv < 1:
        k = max(2, math.ceil(1 / scv - 1e-12))
        p = (k * scv - math.sqrt(max(k * (1 + scv) - k * k * scv, 0))) / (1 + scv)
        mu = (k - p) / mean
        T = np.zeros((k, k))
        for j in range(k):
            T[j, j] = -mu
        for j in range(k - 2):
            T[j, j + 1] = mu
        T[k - 2, k - 1] = (1 - p) * mu          # con prob. p si esce dopo k-1 fasi
        a = np.zeros(k)
        a[0] = 1
        return PH(a, T)
    p = 0.5 * (1 + math.sqrt((scv - 1) / (scv + 1)))
    return PH([p, 1 - p], np.diag([-2 * p / mean, -2 * (1 - p) / mean]))


def ph_from_moments(m1, m2, scv_min):
    if m1 <= TINY:
        return None
    return ph_fit(m1, max(m2 / m1 ** 2 - 1, 0.0), scv_min)


# ------------------------------------------------------------------ processo del server di partenza (sez. 4-5)
def departure_process(S, Db, Df, pbnf, pfnf, pnff):
    """Restituisce Qd0, Qd1 (servizio), Qs (affamato), Qbar1 (partenza che svuota -> stati affamati), J (affamato ->
    inizio servizio, con alpha_S). Situazioni: 0 = (i) con D^b, 1 = (ii) con D^f, 2 = (iii)."""
    nS = S.n
    idx, sidx = {}, {}

    def add(d, key):
        d[key] = len(d)
    for x, D in ((0, Db), (1, Df)):
        nD = D.n if D is not None else 0
        for s in range(nS):
            for d in range(nD):
                add(idx, (x, s, d))
        for d in range(nD):
            add(idx, (x, -1, d))                  # S finita, D in corso
        for s in range(nS):
            add(idx, (x, s, -1))                  # D finita, S in corso
        for d in range(nD):
            add(sidx, (x, d))                     # affamato, D in corso
        add(sidx, (x, -1))                        # affamato, D finita
    for s in range(nS):
        add(idx, (2, s))
    add(sidx, (2,))
    nd, ns = len(idx), len(sidx)

    def init(x):                                  # vettore iniziale di servizio nella situazione x
        v = np.zeros(nd)
        D = (Db, Df, None)[x]
        for s in range(nS):
            if x == 2:
                v[idx[(2, s)]] += S.a[s]
            elif D is None:
                v[idx[(x, s, -1)]] += S.a[s]
            else:
                for d in range(D.n):
                    v[idx[(x, s, d)]] += S.a[s] * D.a[d]
        return v

    def sinit(x):                                 # vettore iniziale da affamato nella situazione x
        v = np.zeros(ns)
        D = (Db, Df, None)[x]
        if x == 2:
            v[sidx[(2,)]] = 1
        elif D is None:
            v[sidx[(x, -1)]] = 1
        else:
            for d in range(D.n):
                v[sidx[(x, d)]] += D.a[d]
        return v
    I0, I1, I2 = init(0), init(1), init(2)
    J0, J1, J2 = sinit(0), sinit(1), sinit(2)
    # senza D^b (o D^f) la situazione corrispondente coincide con (iii): D = S (passo 0 del paper, nessun blocco)
    if Db is None:
        I0, J0 = I2, J2
    if Df is None:
        I1, J1 = I2, J2
    Q0 = np.zeros((nd, nd))
    dep = np.zeros((nd, 3))                       # tasso di partenza verso ciascuna situazione successiva
    for key, r in idx.items():
        x = key[0]
        if x == 2:
            s = key[1]
            for s2 in range(nS):
                if s2 != s and S.T[s, s2] > 0:
                    Q0[r, idx[(2, s2)]] += S.T[s, s2]
            dep[r, 1] += S.t[s] * pnff
            dep[r, 2] += S.t[s] * (1 - pnff)
            continue
        D = (Db, Df)[x]
        _, s, d = key
        if s >= 0 and d >= 0:
            for s2 in range(nS):
                if s2 != s and S.T[s, s2] > 0:
                    Q0[r, idx[(x, s2, d)]] += S.T[s, s2]
            Q0[r, idx[(x, -1, d)]] += S.t[s]
            for d2 in range(D.n):
                if d2 != d and D.T[d, d2] > 0:
                    Q0[r, idx[(x, s, d2)]] += D.T[d, d2]
            Q0[r, idx[(x, s, -1)]] += D.t[d]
        elif s < 0:                               # S finita prima: partenza quando finisce D -> prossima in (i)
            for d2 in range(D.n):
                if d2 != d and D.T[d, d2] > 0:
                    Q0[r, idx[(x, -1, d2)]] += D.T[d, d2]
            dep[r, 0] += D.t[d]
        else:                                     # D finita prima: partenza alla fine di S
            for s2 in range(nS):
                if s2 != s and S.T[s, s2] > 0:
                    Q0[r, idx[(x, s2, -1)]] += S.T[s, s2]
            pn = pbnf if x == 0 else pfnf
            dep[r, 2] += S.t[s] * pn
            dep[r, 1] += S.t[s] * (1 - pn)
    Qd1 = np.outer(dep[:, 0], I0) + np.outer(dep[:, 1], I1) + np.outer(dep[:, 2], I2)
    Qbar1 = np.outer(dep[:, 0], J0) + np.outer(dep[:, 1], J1) + np.outer(dep[:, 2], J2)
    np.fill_diagonal(Q0, -(Q0.sum(1) + dep.sum(1)))
    Qs = np.zeros((ns, ns))
    J = np.zeros((ns, nd))
    for key, r in sidx.items():
        x = key[0]
        if x == 2:
            J[r] = I2
            continue
        D = (Db, Df)[x]
        d = key[1]
        if d >= 0:
            for d2 in range(D.n):
                if d2 != d and D.T[d, d2] > 0:
                    Qs[r, sidx[(x, d2)]] += D.T[d, d2]
            Qs[r, sidx[(x, -1)]] += D.t[d]
            for s in range(nS):
                J[r, idx[(x, s, d)]] += S.a[s]
        else:
            for s in range(nS):
                J[r, idx[(x, s, -1)]] += S.a[s]
    np.fill_diagonal(Qs, -Qs.sum(1))
    return Q0, Qd1, Qs, Qbar1, J


# ------------------------------------------------------------------ sottosistema (QBD finita)
def solve_subsystem(A, b, dp):
    Qd0, Qd1, Qs, Qbar1, J = dp
    na, nd, ns = A.n, Qd0.shape[0], Qs.shape[0]
    Ia, Id, Is = sp.identity(na), sp.identity(nd), sp.identity(ns)
    TA, tA, aA = sp.csr_matrix(A.T), A.t, A.a
    R = sp.csr_matrix(np.outer(tA, aA))           # fine servizio di arrivo -> nuovo servizio
    L = b + 3
    sizes = [na * ns] + [na * nd] * (b + 1) + [nd]
    off = np.concatenate([[0], np.cumsum(sizes)])
    blocks = [[None] * L for _ in range(L)]
    blocks[0][0] = sp.kron(TA, Is) + sp.kron(Ia, sp.csr_matrix(Qs))
    blocks[0][1] = sp.kron(R, sp.csr_matrix(J))
    blocks[1][0] = sp.kron(Ia, sp.csr_matrix(Qbar1))
    A1 = sp.kron(TA, Id) + sp.kron(Ia, sp.csr_matrix(Qd0))
    A0 = sp.kron(R, Id)
    A2 = sp.kron(Ia, sp.csr_matrix(Qd1))
    for lv in range(1, b + 2):
        blocks[lv][lv] = A1
        if lv <= b:
            blocks[lv][lv + 1] = A0
        if lv >= 2:
            blocks[lv][lv - 1] = A2
    C10 = sp.kron(sp.csr_matrix(tA[:, None]), Id)
    C01 = sp.kron(sp.csr_matrix(aA[None, :]), sp.csr_matrix(Qd1))
    blocks[b + 1][b + 2] = C10
    blocks[b + 2][b + 2] = sp.csr_matrix(Qd0)
    blocks[b + 2][b + 1] = C01
    for i in range(L):                            # blocchi mancanti: zeri delle giuste dimensioni
        for j in range(L):
            if blocks[i][j] is None and abs(i - j) <= 1:
                blocks[i][j] = sp.csr_matrix((sizes[i], sizes[j]))
    Q = sp.bmat(blocks, format="csr")
    rs = np.abs(np.asarray(Q.sum(1)).ravel()).max()
    assert rs < 1e-8 * max(1.0, abs(Q).max()), f"righe del generatore non a somma zero ({rs})"
    n = Q.shape[0]
    M = Q.T.tolil()
    M[0, :] = np.ones(n)
    rhs = np.zeros(n)
    rhs[0] = 1
    pi = spla.spsolve(M.tocsc(), rhs)
    pi = np.maximum(pi, 0)
    pi /= pi.sum()
    P = [pi[off[i]:off[i + 1]] for i in range(L)]
    d = Qd1.sum(1)
    dA = np.kron(np.ones(na), d)
    T = sum(P[lv] @ dA for lv in range(1, b + 2)) + P[b + 2] @ d
    # server di arrivo visto dal sottosistema a valle: q^e e residuo di A all'istante di una partenza che svuota
    v = (P[1].reshape(na, nd) * d[None, :]).sum(1)          # per fase di arrivo
    qe = v.sum() / T
    beta = v / v.sum() if v.sum() > 0 else aA
    RA = PH(beta, A.T).moments()
    p_block = P[b + 2].sum()
    # quantita' per il sottosistema a monte (sez. 5, servizio del server di partenza)
    def vm(v, Mx):                                          # vettore riga per matrice sparsa
        return np.asarray(Mx.T @ v).ravel()
    phib = vm(P[b + 2], C01)                                # ingresso in b+1 per partenza
    B01 = blocks[0][1]
    if b >= 1:
        flow_f = vm(P[b], A0)
        den = vm(P[0], B01).sum() + sum(vm(P[lv], A0).sum() for lv in range(1, b + 1))
        pnff = flow_f.sum() / den                           # formula del paper (incondizionata)
        if PNFF_COND:
            # p^{nf,f} CONDIZIONATA: probabilita' che l'arrivo successivo riempia il buffer, partendo subito dopo un
            # arrivo che NON lo ha riempito (situazione (iii) del server a monte). Prima passaggio sui livelli 0..b
            # con gli arrivi assorbenti; assorbimento "riempie" = arrivo dal livello b.
            sz = [na * ns] + [na * nd] * b
            o2 = np.concatenate([[0], np.cumsum(sz)])
            bl = [[None] * (b + 1) for _ in range(b + 1)]
            bl[0][0] = blocks[0][0]
            for lv in range(1, b + 1):
                bl[lv][lv] = A1
                bl[lv][lv - 1] = blocks[1][0] if lv == 1 else A2
            for i in range(b + 1):
                for j in range(b + 1):
                    if bl[i][j] is None and abs(i - j) <= 1:
                        bl[i][j] = sp.csr_matrix((sz[i], sz[j]))
            Mt = sp.bmat(bl, format="csc")
            psi = np.zeros(o2[-1])
            psi[o2[1]:o2[2]] = vm(P[0], B01)                  # arrivi che portano al livello 1
            for lv in range(2, b + 1):
                psi[o2[lv]:o2[lv + 1]] = vm(P[lv - 1], A0)    # arrivi che portano al livello lv <= b
            rfill = np.zeros(o2[-1])
            rfill[o2[b]:o2[b + 1]] = np.kron(tA, np.ones(nd))
            if psi.sum() > 0:
                h = spla.spsolve((-Mt).T.tocsc(), psi / psi.sum())
                pnff = float(h @ rfill)
    else:
        flow_f = vm(P[0], B01)
        pnff = 1.0
    # corsa partenze/arrivi dal livello b+1: generatore transitorio = A1 (gli arrivi assorbono)
    luT = spla.splu((-A1).T.tocsc())
    Nd = np.linalg.inv(-Qd0)
    Nd1, Nd2 = Nd.sum(1), (Nd @ Nd).sum(1)
    Qd1A = sp.kron(Ia, sp.csr_matrix(Qd1)).tocsr()

    def stats(phi):
        if phi.sum() <= 0:
            return None, 0.0
        phi = phi / phi.sum()
        phid = phi.reshape(na, nd).sum(0)
        m1, m2 = phid @ Nd1, 2 * phid @ Nd2
        x = luT.solve(phi)                                  # phi (-A1)^{-1}
        p1 = x @ dA
        p2 = luT.solve(vm(x, Qd1A)) @ dA if b >= 1 else 0.0
        return (m1, m2), (p2 / p1 if p1 > 0 else 0.0)
    Dbm, pbnf = stats(phib)
    Dfm, pfnf = stats(flow_f)
    return dict(T=T, qe=qe, RA=RA, p_block=p_block, Dbm=Dbm, Dfm=Dfm, pbnf=pbnf, pfnf=pfnf, pnff=pnff)


# ------------------------------------------------------------------ algoritmo iterativo (sez. 6)
def tandem_th(means, scvs, buf, eps=2e-5, max_it=400, scv_min=SCV_MIN, scv_min_d=SCV_MIN_D):
    """TH (pezzi per unita' di tempo) della linea con N = len(means) stazioni e buf[i] = posti tra stazione i e i+1."""
    N = len(means)
    if N == 1:
        return 1 / means[0], 0
    S = [ph_fit(m, c, scv_min) for m, c in zip(means, scvs)]
    Sm = [s.moments() for s in S]
    nsub = N - 1                                  # sottosistema i (0-based) tra stazione i e i+1
    dpar = [dict(Db=None, Df=None, pbnf=0.0, pfnf=0.0, pnff=0.0) for _ in range(nsub)]
    res = [None] * nsub
    p_block = [0.0] * nsub
    T_old = np.zeros(nsub)
    for it in range(1, max_it + 1):
        for i in range(nsub):
            if i == 0:
                A = S[0]
            else:
                up = res[i - 1]
                m1S, m2S = Sm[i]
                mRA, m2RA = up["RA"]
                q = up["qe"]
                mean1 = m1S + q * mRA
                m2 = m2S + q * (m2RA + 2 * mRA * m1S)
                EA = max((1 - p_block[i]) / up["T"], m1S)    # Little + conservazione del flusso
                scvA = max(m2 / (EA if A2_AOR else mean1) ** 2 - 1, 0.0)
                A = ph_fit(EA, scvA, scv_min)
            dp = departure_process(S[i + 1], dpar[i]["Db"], dpar[i]["Df"], dpar[i]["pbnf"], dpar[i]["pfnf"],
                                   dpar[i]["pnff"])
            res[i] = solve_subsystem(A, int(buf[i]), dp)
            p_block[i] = res[i]["p_block"]
        for i in range(nsub - 2, -1, -1):          # passo 2: dal sottosistema a valle
            r = res[i + 1]
            dpar[i] = dict(Db=ph_from_moments(*r["Dbm"], scv_min_d) if r["Dbm"] else None,
                           Df=ph_from_moments(*r["Dfm"], scv_min_d) if r["Dfm"] else None,
                           pbnf=r["pbnf"], pfnf=r["pfnf"], pnff=r["pnff"])
        T = np.array([r["T"] for r in res])
        if np.abs(T - T_old).sum() < eps * T.mean():
            break
        T_old = T
    return float(T[-1]), it


if __name__ == "__main__":
    # 2 stazioni esponenziali (tassi m1, m2), buffer b: soluzione esatta della catena di nascita e morte
    # (stati 0..b+2 come nel sottosistema): TH esatto.
    for m1, m2, b in [(1.0, 1.0, 0), (1.0, 1.0, 2), (1.0, 0.8, 1), (0.7, 1.0, 3)]:
        rho = m1 / m2
        n = b + 2
        p = np.array([rho ** k for k in range(n + 1)])
        p /= p.sum()
        exact = m2 * (1 - p[0])
        th, it = tandem_th([1 / m1, 1 / m2], [1, 1], [b])
        print(f"mu=({m1},{m2}) b={b}: decomposizione {th:.6f}  esatto {exact:.6f}  iterazioni {it}")
