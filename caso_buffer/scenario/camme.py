"""Scenario di progetto ISPIRATO alla linea dell'albero a camme di Chiang, Kuo e Meerkov (2001), convertita al modello
a guasti dipendenti dall'operazione (DDX/BBS, Prop. 1 del paper). 22/11/2026.

Fonte: S.-Y. Chiang, C.-T. Kuo, S. M. Meerkov, "c-Bottlenecks in serial production lines: identification and
application", Mathematical Problems in Engineering 7(6), 543-578, 2001, doi 10.1155/S1024123X01001776 (CC BY),
Fig. 5.1 p. 570: 10 operazioni (Op.20-Op.130), parametri identificati dal registro degli operatori (accuratezza ~10%).
Modello della fonte: macchine "markoviane" in tempo continuo, uptime e downtime esponenziali con tassi p_i e r_i
(1/min), velocita' c_i (pezzi/min), buffer di capacita' N_i; TH calcolato 0,595 pezzi/min, misurato 0,55.

Conversione (trasparente, dichiarata nel paper):
- tempo ciclo COMUNE tau = 1 min per tutte le macchine (la fonte ha c_i da 0,667 a 1,09 pezzi/min; i suoi interventi
  portano Op.40 e Op.70 a 60 s; le altre sono a 55-64 s). Con il ciclo comune spariscono il collo di bottiglia per
  velocita' (Op.40) e le leve usate nella fonte: lo scenario e' "ispirato a", non una replica;
- guasti dipendenti dall'operazione (Gershwin/DDX): per ciclo p_i^cyc = p_i * tau, r_i^cyc = r_i * tau, cioe' stessa
  efficienza e_i = r_i/(r_i+p_i) e stessa durata media del guasto 1/r_i min; MTBF misurato in tempo di lavoro;
- N_i pubblicati letti come capacita' N_i della Prop. 1 (pezzo in lavorazione a valle incluso); 41 -> 40 (limite di
  training e del progetto).
Controllo della conversione: con i cicli della fonte (tau_i = 1/c_i) la linea max-plus BBS da' 0,586 pezzi/min
(fonte: 0,595 calcolato, 0,55 misurato).

Progetto: catalogo di un solo intervento per macchina, "riparazione piu' rapida" (r_i raddoppiato, MTTR dimezzato, p_i
invariato), sulle 7 macchine con e_i < 0,95 -> 2^7 = 128 configurazioni; buffer N_i in [2, 40]; obiettivi di TH in
pezzi/ora. Tutte le efficienze restano <= 0,97 e r <= 0,1: dentro il campo delle linee transfer di train6.
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

SEED = 20261127
OPS = ["Op.20", "Op.30", "Op.40", "Op.50", "Op.60", "Op.70", "Op.90", "Op.100", "Op.110", "Op.130"]
P_MIN = np.array([0.0025, 0.0011, 0.0016, 0.0031, 0.0042, 0.0021, 0.0016, 0.0018, 0.0005, 0.0009])
R_MIN = np.array([0.025, 0.0333, 0.025, 0.0286, 0.05, 0.0333, 0.025, 0.02, 0.05, 0.025])
C_SRC = np.array([1.0714, 1.0714, 0.6667, 0.9375, 1.0, 0.75, 1.0909, 1.0, 1.0, 1.0])
N_SRC = np.array([26, 10, 28, 30, 24, 37, 13, 41, 24])
TAU = 1.0                                   # minuti per ciclo
LO, HI = 2, 40
ELIG = np.flatnonzero(R_MIN / (R_MIN + P_MIN) < 0.95)      # 0,2,3,4,5,6,7
TARGETS = [45.0, 48.0, 51.0]                # pezzi/ora


def t_moments(p, r):
    m = 1 + p / r
    m2 = (1 - p) + p * (1 + 2 / r + (2 - r) / r ** 2)
    return m, (m2 - m * m) / (m * m)


def configs():
    """128 configurazioni: sottoinsiemi delle macchine eleggibili con riparazione piu' rapida."""
    out = []
    for u in range(len(ELIG) + 1):
        for S in itertools.combinations(ELIG.tolist(), u):
            r = R_MIN.copy()
            r[list(S)] *= 2
            out.append(dict(S=list(S), u=u, p=(P_MIN * TAU).tolist(), r=(r * TAU).tolist()))
    return out


def station_tokens(p, r, key):
    """Quantili di T/E[T] (100k campioni, seme per macchina e parametri), t_rel, SCV; t_b in cicli."""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "sim"))
    from famiglie import Q_LEVELS              # import qui: l'ambiente PyTorch puo' non avere scipy
    p, r = np.asarray(p), np.asarray(r)
    m, scv = t_moments(p, r)
    tb = float(m.max())
    q = []
    for i, (pi, ri, mi) in enumerate(zip(p, r, m)):
        g = np.random.default_rng([SEED, 2, i, int(round(ri * 1e6))])
        x = 1.0 + (g.random(100_000) < pi) * g.geometric(ri, 100_000)
        q.append(np.quantile(x / mi, Q_LEVELS).tolist())
    return dict(q=q, t_rel=(m / tb).tolist(), scv=scv.tolist()), tb


def instance(cfg):
    st, tb = station_tokens(cfg["p"], cfg["r"], cfg["S"])
    return dict(name="S" + "".join(str(i) for i in cfg["S"]) if cfg["S"] else "S-", kind="transfer", k=10,
                lo=LO, hi=HI, p=cfg["p"], r=cfg["r"], t_b=tb, st=st, S=cfg["S"], u=cfg["u"])
