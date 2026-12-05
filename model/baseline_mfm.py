"""Decomposizione a modi di guasto multipli (MFM) per linee di trasferimento a tempo deterministico (modello di
Buzacott/Gershwin: guasti legati al funzionamento, up e down geometrici, buffer finiti; lo stesso modello della DDX,
equivalente esatto della linea max-plus BBS con T = 1 + Bernoulli(p) Geom(r), sim/guasti.py).

Fonti del metodo
- T. Tolio, A. Matta (1998), "A method for performance evaluation of automated flow lines", CIRP Annals 47(1), 373-376
  (TM98): decomposizione. Notazione p. 374: ogni linea a due macchine l(i) ha i modi reali di M_i (a monte) e di M_{i+1}
  (a valle) con le loro p e r, e modi virtuali j,f che rappresentano la fame (macchine 1..i-1) e il blocco
  (macchine i+2..K); le r virtuali sono quelle delle macchine reali (p. 375). Equazioni p. 375: (3)-(4) bilancio
  guasti/riparazioni di ogni modo, (8)-(12) W^u(i) = E(i) e W^d(i-1) = E(i-1), (13)-(14) X^u_{j,f}(i) = Ps_{j,f}(i-1),
  X^d_{j,f}(i-1) = Pb_{j,f}(i), da cui
      (15)  p^u_{j,f}(i) = Ps_{j,f}(i-1) r_{j,f} / E(i),   p^d_{j,f}(i-1) = Pb_{j,f}(i) r_{j,f} / E(i-1),
      (16)  E(i-1) = E(i),
  risolte con un algoritmo "simile alla DDX" (passate avanti e indietro).
- T. Tolio, A. Matta, S. B. Gershwin (2002), "Analysis of two-machine lines with multiple failure modes", IIE
  Transactions 34(1), 51-62 (TMG02): il blocco a due macchine. Ipotesi pp. 51-52 (tutte uguali al nostro modello DDX e a
  sim/guasti.py): tempo di ciclo comune = 1; prima macchina mai affamata, ultima mai bloccata; una macchina affamata o
  bloccata non si guasta; ogni volta che inizia un pezzo si guasta nel modo i con probabilita' p_i, al piu' un modo per
  volta; guasti e riparazioni all'inizio del ciclo, livelli del buffer alla fine; buffer 0 <= n <= N, eq. (1):
  n(t+1) = n(t) + I_1 - I_2 con I_1 = 1 se alpha_1(t+1) = 1 e n(t) < N, I_2 = 1 se alpha_2(t+1) = 1 e n(t) > 0 (fame
  e blocco sul livello del ciclo precedente; la macchina riparata produce nel ciclo stesso). Produzione E eq. (2)-(3),
  stati transitori eq. (26), P_s = p(0, u_i, 1) e P_b = p(N, 1, d_j) eq. (37) e (50). Modo medio a pari efficienza
  per il confronto a un modo: eq. (62)-(63), p = sum p_i, 1/r = sum (p_i/p) / r_i.
- S. B. Gershwin, L. M. Werner (2007), IJPR 45(14), 3085-3111 (GW07): stessa decomposizione estesa ai loop; riporta le
  equazioni di TM98 come (12)-(13) p. 3098 e l'algoritmo in sez. 3.2 p. 3100; N >= 2 nel modello (p. 3088: lo spazio
  nelle macchine non conta come buffer), N >= 3 per la soluzione analitica di TMG02 (pp. 3088, 3099).
Convenzione su N: e' la N di TMG02 e della DDX, quindi la capacita' N_i della max-plus BBS (Proposizione 1, pezzo in
lavorazione su M_{i+1} compreso). Verificato sui numeri pubblicati (valida_mfm.py sez. 7): 0,84103 a N = 10 contro 0,8410
(TMG02 Fig. 3), 0,85617 contro 0,8561 (GW07 p. 3108), TM98 Tab. 1 riprodotta a N = 10 ("buffer di 10 parti").

Differenze rispetto agli articoli (nessuna cambia il risultato a convergenza)
- Denominatore di (15): qui p^u(i) = Ps(i-1) r / E(i-1) e p^d(i) = Pb(i+1) r / E(i+1) (E del blocco vicino appena
  aggiornato, come la DDX), invece di E(i) e E(i-1) del blocco da aggiornare. Al punto fisso e' lo stesso sistema: con
  questa variante X^u(i) = rho Ps(i-1) e X^d(i-1) = Pb(i) / rho, rho = E(i)/E(i-1); sostituendo in (8) e (11),
  E(i) = e_i (1 - rho A - B) ed E(i-1) = e_i (1 - A - B/rho) (A = sum Ps(i-1), B = sum Pb(i)), il cui rapporto impone
  rho = 1, cioe' (16). Numericamente: denom="proprio" da' lo stesso E entro 1,2e-6 (valida_mfm.py sez. 7f).
- Modi remoti inizializzati a 0 (GW07 passo 2: a p_kj): stesso risultato entro 3e-7 (init="p").
- Convergenza: max variazione dei p < 1e-6 (come GW07 sez. 4.2) E conservazione del flusso (16) entro 1e-5; TH = media
  delle E dei blocchi (GW07 usa max_i E(i), perche' la loro iterazione non conserva esattamente il flusso).
- Linea a due macchine: per default in forma chiusa (TMG02, radici del polinomio (23); blocco_chiuso.py); la catena di
  Markov risolta numericamente resta come controllo (solver="numerica"). Limite: N >= 2 (vedi sotto).
Riprodotti (valida_mfm.py sez. 7): TMG02 Fig. 3-5 entro 1e-4 (stesse r^u2 dell'asse superiore, 0,8381 a r^u1 = 0,05).
TM98 Tab. 1 a N = 10: metodo pubblicato 0,5846 / 0,5008 / 0,5778, MFM 0,58463 / 0,50082 / 0,57796 (A e B alla quarta
cifra, C con uno scarto residuo di 1,6e-4). Nella linea A si legge r_{2,1} = 0,840, fuori dall'intervallo 0,05-0,1
dichiarato per il primo modo: con 0,840 MFM 0,5896 e simulazione 0,5895, con 0,084 MFM 0,5846 e simulazione
0,5842 +- 0,0003 (pubblicati 0,5846 e 0,5840 +- 0,0005): verosimile refuso (0,840 a N = 9 darebbe 0,58453 e 0,5846, ma
il testo dice 10 parti per tutti i buffer e B e C tornano solo a N = 10). Linea B: la simulazione pubblicata
(0,5024 +- 0,001) non e' riprodotta, la nostra del modello dichiarato da' 0,4974 (max-plus e simulatore diretto concordi;
una variante con modi indipendenti in sequenza da' 0,4984 e sposta A e C fuori dai loro IC); A e C coincidono.

Solutore del blocco (parametro solver di two_machine_mfm e mfm, dal 04/12/2026):
- "chiusa" (default): soluzione analitica di TMG02 (radici di (23) per l'app. A, stati di confine (36)-(51), costanti da
  (59)-(61)), compilata con numba in blocco_chiuso.tmg_closed; vale per N >= 3. Per N = 2 blocco_chiuso.tmg_n2 (forma
  chiusa ricavata da noi: con N = 2 restano pochi stati non transitori). Se la forma chiusa non e' utilizzabile (residuo
  del sistema delle costanti > 1e-8 o probabilita' negative) si usa la catena numerica qui sotto.
- "numerica": la catena numerica qui sotto (two_machine_mfm_num), usata fino al 04/12/2026.
Confronto in valida_forma_chiusa.py. NOTA: la catena numerica fissa a 1 lo stato (n = 1, entrambe operative) e
normalizza dopo; quando quello stato ha probabilita' minuscola (buffer quasi sempre pieno, p a monte piccole) la soluzione
perde precisione (esempio in valida_forma_chiusa.py: E 0,967 invece di 0,468); la forma chiusa e la DDX non hanno il
problema.

Linea a due macchine: catena di Markov esatta sugli stati (n, a1, a2), a = 0 operativa, a = j guasta nel modo j,
con la stessa dinamica (e le stesse convenzioni temporali) di baseline_ddx.two_machine, risolta numericamente
(matrice sparsa, LU). I modi con la stessa r si fondono esattamente (stessa durata del guasto, p sommate).
Con un solo modo per macchina la catena coincide con two_machine (verificato a 2e-14).

Perche' con r tutte uguali la MFM coincide con la DDX (verifica numerica: 1,7e-6, pari alla tolleranza di convergenza).
Nella linea a due macchine (un modo, N >= 2) vale E = e_d (1 - P_s) = e_u (1 - P_b), con e = r / (r + p) (identita' di
flusso della macchina a valle; verificata a 5e-15 in valida_mfm.py). Se tutte le r sono uguali i modi della macchina a
monte del blocco i si fondono in uno con r^u = r (anche la DDX da' r^u = r) e probabilita' di guasto
p^u(i) = p_i + r P_s(i-1) / E(i-1) = r (1/e_i - 1) + r (1/E(i-1) - 1/e_d(i-1)) = r (1/E(i-1) + 1/e_i - 2 - p^d(i-1)/r^d(i-1)),
che e' l'equazione della DDX; lo stesso a valle con P_b. Quindi la MFM migliora la DDX solo se le r sono diverse.

Limite: N >= 2 per ogni buffer. Con N = 1 lo stato (n = 0, M1 operativa, M2 operativa) e' raggiungibile (M1 bloccata,
M2 svuota il buffer) e la fame che ne segue non e' attribuibile a un modo di guasto; tutte le nostre griglie hanno N >= 2.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import blocco_chiuso as BC  # noqa: E402
except ImportError:              # numba non disponibile: solver="chiusa" ripiega sulla catena numerica (con avviso)
    BC = None

PERMC = "MMD_AT_PLUS_A"   # ordinamento di SuperLU: 5x piu veloce di COLAMD su questi blocchi


def _machine_ops(p, r):
    """Transizioni di fase di una macchina (F+1 fasi: 0 operativa, j = guasta nel modo j), come array di
    (da, a, probabilita', produce). Ritorna (C, X): C = la macchina puo' lavorare; X = non puo' (fame o blocco)."""
    p = np.asarray(p, float)
    r = np.asarray(r, float)
    F = len(p)
    j = np.arange(1, F + 1)
    # puo' lavorare: operativa -> guasta nel modo j (non produce) o lavora; guasta -> riparata e produce nel ciclo
    # stesso (come two_machine) o resta guasta
    C = (np.r_[np.zeros(F + 1, int), j], np.r_[j, 0, np.zeros(F, int)], np.r_[p, 1.0 - p.sum(), r],
         np.r_[np.zeros(F, int), 1, np.ones(F, int)])
    C = (np.r_[C[0], j], np.r_[C[1], j], np.r_[C[2], 1.0 - r], np.r_[C[3], np.zeros(F, int)])
    # non puo' lavorare: operativa resta operativa (guasti legati al funzionamento); guasta come sopra, senza produrre
    X = (np.r_[0, j, j], np.r_[0, np.zeros(F, int), j], np.r_[1.0, r, 1.0 - r], np.zeros(2 * F + 1, int))
    return C, X


def _merge(p, r):
    """Fonde i modi con la stessa r (esatto). Ritorna (p_fusi, r_fusi, indice del gruppo di ogni modo)."""
    r = np.asarray(r, float)
    ru, inv = np.unique(r, return_inverse=True)
    pu = np.bincount(inv, weights=np.asarray(p, float), minlength=len(ru))
    return pu, ru, inv


def two_machine_mfm(p1, r1, p2, r2, N, merge=True, full=False, solver="chiusa"):
    """Linea a due macchine con piu' modi di guasto (vettori p1, r1 per M1, p2, r2 per M2), buffer di capacita' N.
    Ritorna dict: E, ps[j] = P(n=0, M1 guasta nel modo j, M2 operativa), pb[l] = P(n=N, M1 operativa, M2 guasta nel
    modo l), nbar, states (stati della catena equivalente), closed (True se risolto in forma chiusa).
    solver "chiusa": forma chiusa di TMG02 per N >= 3 (modi con la stessa r fusi, modi con p = 0 tolti: i loro stati non
    sono raggiungibili e hanno P_s = P_b = 0), blocco_chiuso.tmg_n2 per N = 2, catena numerica se la forma chiusa non e'
    utilizzabile; "numerica": sempre la catena.
    Con full=True (distribuzione completa) si usa sempre la catena."""
    if solver != "numerica" and BC is None:
        import warnings
        warnings.warn("baseline_mfm: numba non disponibile, uso la catena numerica (solver='numerica')", stacklevel=2)
        solver = "numerica"
    if solver == "numerica" or full or not merge or int(N) < 2:
        out = two_machine_mfm_num(p1, r1, p2, r2, N, merge=merge, full=full)
        out["closed"] = False
        return out
    p1, r1, p2, r2 = (np.atleast_1d(np.asarray(x, float)) for x in (p1, r1, p2, r2))
    E, ps, pb, nbar, ok, states = BC.tmg_block(p1, r1, p2, r2, int(N))
    if ok:
        return dict(E=float(E), ps=ps, pb=pb, nbar=float(nbar), states=int(states), closed=True)
    out = two_machine_mfm_num(p1, r1, p2, r2, N)
    out["closed"] = False
    return out


def two_machine_mfm_num(p1, r1, p2, r2, N, merge=True, full=False, norma=False):
    """Linea a due macchine con piu' modi di guasto, catena di Markov risolta numericamente (versione fino al
    04/12/2026). Ritorna dict: E, ps[j] = P(n=0, M1 guasta nel modo j, M2 operativa), pb[l] = P(n=N, M1 operativa, M2
    guasta nel modo l), nbar; con full=True anche pi[n, a1, a2] (a = 0 operativa, a = j guasta nel modo j, modi fusi se
    merge). norma=True: solo per i controlli, risolve con la riga di normalizzazione (vedi sotto)."""
    p1, r1, p2, r2 = (np.atleast_1d(np.asarray(x, float)) for x in (p1, r1, p2, r2))
    N = int(N)
    if N < 2:
        raise ValueError("baseline_mfm richiede N >= 2 (vedi docstring del modulo)")
    if merge:
        q1, s1, inv1 = _merge(p1, r1)
        q2, s2, inv2 = _merge(p2, r2)
    else:
        q1, s1, inv1 = p1, r1, np.arange(len(p1))
        q2, s2, inv2 = p2, r2, np.arange(len(p2))
    CA, XA = _machine_ops(q1, s1)
    CB, XB = _machine_ops(q2, s2)
    m1, m2 = len(q1) + 1, len(q2) + 1
    m = m1 * m2
    L = N + 1
    regimes = [(np.arange(1, N), CA, CB)] if N > 1 else []      # 0 < n < N: lavorano entrambe
    if N > 0:
        regimes += [(np.array([0]), CA, XB), (np.array([N]), XA, CB)]   # n = 0: M2 affamata; n = N: M1 bloccata
    else:
        regimes += [(np.array([0]), XA, XB)]
    rows, cols, vals = [], [], []
    for lv, (f1, t1, q1_, w1), (f2, t2, q2_, w2) in regimes:
        # tutte le combinazioni (livello, transizione di M1, transizione di M2)
        n = lv[:, None, None]
        src = (n * m1 + f1[None, :, None]) * m2 + f2[None, None, :]
        dst = ((n + w1[None, :, None] - w2[None, None, :]) * m1 + t1[None, :, None]) * m2 + t2[None, None, :]
        v = np.broadcast_to(q1_[None, :, None] * q2_[None, None, :], src.shape)
        rows.append(src.ravel()); cols.append(dst.ravel()); vals.append(v.ravel())
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    nz = vals != 0
    rows, cols, vals = rows[nz], cols[nz], vals[nz]
    S = L * m
    # pi (P - I) = 0 come sistema (P^T - I) pi = 0: si fissa pi del riferimento (n = min(1, N), entrambe operative),
    # si risolve per gli altri stati e si normalizza
    ref = min(1, N) * m
    A = sp.csc_matrix((np.r_[vals, -np.ones(S)], (np.r_[cols, np.arange(S)], np.r_[rows, np.arange(S)])), shape=(S, S))
    if norma:
        # arbitro per i controlli (valida_forma_chiusa.py): una equazione sostituita dalla normalizzazione, come in
        # baseline_ddx.two_machine_num, invece di fissare pi[ref] = 1
        An = A.tolil()
        An[S - 1, :] = np.ones(S)
        rhs = np.zeros(S)
        rhs[S - 1] = 1.0
        pi = splu(An.tocsc(), permc_spec=PERMC).solve(rhs)
    else:
        keep = np.r_[0:ref, ref + 1:S]
        Ar = A[keep][:, keep].tocsc()
        rhs = -A[keep][:, ref].toarray().ravel()
        x = splu(Ar, permc_spec=PERMC).solve(rhs)
        pi = np.empty(L * m)
        pi[keep] = x
        pi[ref] = 1.0
    pi = np.clip(pi, 0.0, None)
    pi /= pi.sum()
    pi3 = pi.reshape(L, m1, m2)
    # produzione di M2: operativa e non affamata -> 1 - sum p2; guasta nel modo l e non affamata -> r_l
    prod2 = np.r_[1.0 - q2.sum(), s2]
    E = float((pi3[1:] * prod2[None, None, :]).sum()) if N > 0 else 0.0
    ps_g = pi3[0, 1:, 0]
    pb_g = pi3[N, 0, 1:]
    # riparte le probabilita' dei gruppi fusi sui modi originali in proporzione alle p (stessa r: stessa durata)
    ps = ps_g[inv1] * np.divide(p1, q1[inv1], out=np.zeros_like(p1), where=q1[inv1] > 0)
    pb = pb_g[inv2] * np.divide(p2, q2[inv2], out=np.zeros_like(p2), where=q2[inv2] > 0)
    nbar = float((pi3.sum(axis=(1, 2)) * np.arange(L)).sum())
    out = dict(E=E, ps=ps, pb=pb, nbar=nbar, states=L * m)
    if full:                                    # distribuzione completa p(n, a1, a2) sui modi (eventualmente fusi)
        out["pi"] = pi3
    return out


def mfm(r, p, N, eps=1e-6, max_it=2000, floor=1e-12, merge=True, verbose=False, denom="vicino", init="zero",
        solver="chiusa"):
    """Linea a k macchine, stesso formato di baseline_ddx.ddx: r, p di lunghezza k (un modo per macchina) oppure
    liste di k vettori (modi reali multipli, come in Tolio-Matta 1998 Tab. 1); N di lunghezza k-1.
    denom: "vicino" (default) divide per la E del blocco vicino gia' aggiornato, p^u(i) = P_s(i-1) r / E(i-1), come la
    DDX; "proprio" usa la E del blocco da aggiornare (valore dell'iterazione precedente), come TM 1998 eq. (15) e
    GW 2007 eq. (12)-(13). Al punto fisso le due varianti coincidono (vedi docstring del modulo).
    init: "zero" (default) modi remoti inizializzati a 0; "p" a p_kj, come GW 2007 sez. 3.2 passo 2.
    solver: "chiusa" (default) o "numerica", come in two_machine_mfm; la decomposizione e' la stessa.
    'ripieghi' = blocchi risolti con la catena perche' la forma chiusa non era utilizzabile (solo con "chiusa").
    Ritorna dict con E (TH, pezzi per ciclo; media dei blocchi), E per blocco, livelli medi dei buffer, iterazioni,
    convergenza."""
    multi = isinstance(r, (list, tuple)) and any(np.ndim(x) > 0 for x in r)
    if multi:
        R = [np.atleast_1d(np.asarray(x, float)) for x in r]
        P = [np.atleast_1d(np.asarray(x, float)) for x in p]
    else:
        R = [np.array([x]) for x in np.asarray(r, float)]
        P = [np.array([x]) for x in np.asarray(p, float)]
    N = [int(x) for x in N]
    k = len(R)
    if k == 1:
        return dict(E=float(1.0 / (1.0 + (P[0] / R[0]).sum())), Eb=[], nbar=[], it=0, conv=True, clamps=0,
                    max_states=0)
    nb = k - 1
    # blocco i (buffer fra M_i e M_{i+1}, base 0): a monte i modi delle macchine 0..i (remoti 0..i-1, locali i),
    # a valle quelli di i+1..k-1 (locali i+1, remoti i+2..k-1)
    z = (lambda m: P[m]) if init == "p" else (lambda m: np.zeros_like(P[m]))
    pu = [np.concatenate([z(m) for m in range(i)] + [P[i]]) for i in range(nb)]
    pd = [np.concatenate([P[i + 1]] + [z(m) for m in range(i + 2, k)]) for i in range(nb)]
    ru = [np.concatenate(R[:i + 1]) for i in range(nb)]
    rd = [np.concatenate(R[i + 1:]) for i in range(nb)]

    nfb = [0]

    def solve(i):
        out = two_machine_mfm(pu[i], ru[i], pd[i], rd[i], N[i], merge=merge, solver=solver)
        if solver == "chiusa" and not out["closed"]:      # forma chiusa non utilizzabile: catena numerica
            nfb[0] += 1
        return out

    res = [solve(i) for i in range(nb)]
    conv = False
    it = 0
    clamps = 0
    own = denom == "proprio"
    for it in range(1, max_it + 1):
        old = np.concatenate([np.concatenate(pu), np.concatenate(pd)])
        for i in range(1, nb):                       # in avanti: modi remoti a monte da P_s del blocco i-1
            Ep = res[i]["E"] if own else res[i - 1]["E"]
            clamps += Ep < floor
            pu[i] = np.r_[res[i - 1]["ps"] * ru[i - 1] / max(Ep, floor), P[i]]
            res[i] = solve(i)
        for i in range(nb - 2, -1, -1):              # all'indietro: modi remoti a valle da P_b del blocco i+1
            En = res[i]["E"] if own else res[i + 1]["E"]
            clamps += En < floor
            pd[i] = np.r_[P[i + 1], res[i + 1]["pb"] * rd[i + 1] / max(En, floor)]
            res[i] = solve(i)
        new = np.concatenate([np.concatenate(pu), np.concatenate(pd)])
        Es = np.array([x["E"] for x in res])
        if verbose:
            print(it, Es.min(), Es.max(), np.max(np.abs(new - old)))
        if np.max(np.abs(new - old)) < eps and np.max(np.abs(Es - Es[0])) < 1e-5:
            conv = True
            break
    Es = np.array([x["E"] for x in res])
    return dict(E=float(Es.mean()), Eb=Es.tolist(), nbar=[x["nbar"] for x in res], it=it, conv=conv,
                clamps=int(clamps), max_states=int(max(x["states"] for x in res)), ripieghi=nfb[0])


if __name__ == "__main__":
    # esempio delle dispense MIT (3 macchine, r = 0,2, p1 = 0,05, N = 5): r uguali -> stessi valori della DDX
    for p2 in (0.05, 0.25, 0.45):
        print(p2, [round(mfm([.2, .2, .2], [.05, p2, p3], [5, 5])["E"], 4) for p3 in (0.1, 0.3, 0.5, 0.7)])
