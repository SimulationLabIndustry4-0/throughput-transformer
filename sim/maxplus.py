"""Simulatore max-plus v2: linea seriale con CONWIP e/o buffer finiti (BAS), finestra temporale.

Convenzioni (le stesse di un simulatore SimPy precedente degli autori):
- tempi interni in MINUTI; TH in job/h; warm-up 720 h; finestra di misura 33.336 h;
- WIP integrato nel tempo sulla finestra (somma delle permanenze tagliate sulla finestra), CT medio dei
  pezzi usciti nella finestra, controllo di Little WIP ~ TH*CT/60;
- target: TH / r_b con r_b = 1 / max_i E[p_i] (job/h).

Modello (pezzi n = 0.., stazioni i = 0..K-1, FIFO, una macchina per stazione):
    R(n)   = D_{K-1}(n - W)  se CONWIP con W card e n >= W, altrimenti 0        (rilascio = card libera)
    S_0(n) = max(R(n), D_0(n-1))         senza CONWIP (W = 0) la prima stazione non e' mai affamata
    S_i(n) = max(D_{i-1}(n), D_i(n-1))   i >= 1
    C_i(n) = S_i(n) + p_i(n)
    D_i(n) = max(C_i(n), D_{i+1}(n - b_i - 1))   b_i = posti di attesa a valle di i, ESCLUSA la macchina
                                                 (b_i = 0: passaggio diretto);
                                                 b_i < 0 (UNLIMITED): buffer illimitato, nessun blocco
    D_{K-1}(n) = C_{K-1}(n)
Ingresso nel sistema: R(n) con CONWIP (il pezzo con card attende davanti alla stazione 1 ed e' WIP),
S_0(n) senza CONWIP. CT = D_{K-1}(n) - ingresso.
"""
from __future__ import annotations

import numpy as np
from numba import njit

UNLIMITED = -1
MIN_PER_H = 60.0
WARM_MIN = 720 * 60.0            # 720 h
WINDOW_MIN = 33_336 * 60.0       # 33.336 h (= 4.167 turni da 8 h, come simulazione.py)
END_MIN = WARM_MIN + WINDOW_MIN


@njit(cache=True)
def run_line(p, buf, W, warm, end, bbs=False):
    """Simula fino a coprire la finestra [warm, end).

    p   : (N, K) tempi in minuti, campionati a priori
    buf : (K,) int64, posti di attesa a valle di ciascuna stazione (UNLIMITED = -1); buf[K-1] ignorato
    W   : numero di card CONWIP (0 = niente CONWIP, prima stazione mai affamata)
    bbs : blocco PRIMA della lavorazione (v5): buf[i] = capacita' N_i >= 1 di B_i contando il pezzo in lavorazione
          a valle; S_i(n) = max(D_{i-1}(n), D_i(n-1), D_{i+1}(n - N_i)), D_i(n) = S_i(n) + p_i(n).
    Ritorna (th_job_h, ct_min, wip, n_out, coperto) con coperto=False se N non basta.
    """
    N, K = p.shape
    maxb = 0
    for i in range(K - 1):
        if buf[i] > maxb:
            maxb = buf[i]
    R = max(W + 1, maxb + 2, 2)
    ring = np.zeros((R, K))          # D_i(n) degli ultimi R pezzi
    n_out = 0
    ct_sum = 0.0
    area = 0.0
    covered = False
    for n in range(N):
        r = n % R
        rp = (n - 1) % R
        # rilascio
        if W > 0:
            rel = ring[(n - W) % R, K - 1] if n >= W else 0.0
        else:
            rel = -1.0  # definito sotto come S_0(n)
        if W > 0 and rel >= end:
            covered = True
            break
        prev = rel if W > 0 else 0.0
        entry = 0.0
        for i in range(K):
            s = prev
            if n > 0 and ring[rp, i] > s:
                s = ring[rp, i]
            if i == 0:
                entry = rel if W > 0 else s
            if bbs and i < K - 1 and buf[i] >= 0:
                k = n - buf[i]
                if k >= 0 and ring[k % R, i + 1] > s:
                    s = ring[k % R, i + 1]
            d = s + p[n, i]
            if not bbs and i < K - 1 and buf[i] >= 0:
                k = n - buf[i] - 1
                if k >= 0:
                    dk = ring[k % R, i + 1]
                    if dk > d:
                        d = dk
            ring[r, i] = d
            prev = d
        if W == 0 and entry >= end:
            covered = True
            break
        dep = prev
        if warm <= dep < end:
            n_out += 1
            ct_sum += dep - entry
        lo = entry if entry > warm else warm
        hi = dep if dep < end else end
        if hi > lo:
            area += hi - lo
    elapsed = end - warm
    th = MIN_PER_H * n_out / elapsed
    ct = ct_sum / n_out if n_out > 0 else np.nan
    return th, ct, area / elapsed, n_out, covered


@njit(cache=True)
def departures(p, buf, W):
    """Tutti gli istanti D[n, i] (per la validazione contro SimPy)."""
    N, K = p.shape
    D = np.empty((N, K))
    for n in range(N):
        if W > 0:
            prev = D[n - W, K - 1] if n >= W else 0.0
        else:
            prev = 0.0
        for i in range(K):
            s = prev
            if n > 0 and D[n - 1, i] > s:
                s = D[n - 1, i]
            d = s + p[n, i]
            if i < K - 1 and buf[i] >= 0:
                k = n - buf[i] - 1
                if k >= 0 and D[k, i + 1] > d:
                    d = D[k, i + 1]
            D[n, i] = d
            prev = d
    return D


def n_pieces_needed(t_b_min, W=0, margin=1.03, end=END_MIN):
    """Pezzi da campionare: il TH non supera 1/t_b (con piccolo margine statistico) + W in volo."""
    return int(end / t_b_min * margin) + W + 2000


def simulate(sample_fn, t_b_min, buf, Ws, warm=WARM_MIN, end=END_MIN, bbs=False):
    """Campiona i tempi con sample_fn(N) -> (N, K), poi simula ogni W sugli STESSI tempi
    (numeri casuali comuni). Se la copertura non basta raddoppia N e ricampiona."""
    Wmax = max(Ws)
    N = n_pieces_needed(t_b_min, Wmax, end=end)
    buf = np.asarray(buf, np.int64)
    while True:
        p = sample_fn(N)
        out = []
        ok = True
        for W in Ws:
            th, ct, wip, n_out, cov = run_line(p, buf, int(W), warm, end, bbs)
            if not cov:
                ok = False
                break
            out.append((th, ct, wip, n_out))
        if ok:
            return out
        N *= 2
