"""Modello SimPy di riferimento della stessa linea, costruito dalla descrizione fisica
(NON dalla ricorsione), usato solo per validare sim/maxplus.py.

Fisica:
- tra la stazione i e la i+1 c'e' una coda FIFO con buf[i] posti di attesa (buf[i] < 0: illimitata);
- la macchina i+1 ha un proprio posto (il pezzo in lavorazione o bloccato su di essa);
- un pezzo finito sulla macchina i ci resta (blocco BAS) finche' non trova posto
  nella coda a valle o, se la coda e' vuota e la macchina a valle e' libera, direttamente
  sulla macchina a valle;
- CONWIP con W card (W > 0): un pezzo puo' iniziare alla stazione 1 solo con una card libera;
  la card torna disponibile quando il pezzo lascia l'ultima stazione. W = 0: materia prima infinita.

Implementazione: l'area a valle di i (coda + macchina i+1) ha capacita' buf[i] + 1 ed e'
modellata con un Container di "gettoni posto". Il pezzo prende un gettone dell'area i+1
prima di lasciare la macchina i e lo restituisce quando lascia la macchina i+1.
Cosi' b = 0 (nessun posto di attesa) e' rappresentabile senza Store a capacita' 0.
"""
from __future__ import annotations

import numpy as np
import simpy


def simulate(p, buf, W=0):
    """Ritorna D[n, i], istante in cui il pezzo n lascia la stazione i."""
    p = np.asarray(p, dtype=float)
    N, m = p.shape
    env = simpy.Environment()
    queues = [simpy.Store(env) for _ in range(m)]  # coda d'ingresso (capacita' gestita dai gettoni)
    slots = [None] + [simpy.Container(env, capacity=int(buf[i - 1]) + 1, init=int(buf[i - 1]) + 1)
                      if buf[i - 1] >= 0 else None for i in range(1, m)]
    cards = simpy.Container(env, capacity=W, init=W) if W > 0 else None
    D = np.full((N, m), np.nan)

    def station(i):
        for n in range(N):
            if i == 0:
                job = n  # mai affamata (eventualmente in attesa di card)
                if cards is not None:
                    yield cards.get(1)
            else:
                job = yield queues[i].get()
                assert job == n
            yield env.timeout(p[n, i])          # lavorazione
            if i < m - 1:
                if slots[i + 1] is not None:
                    yield slots[i + 1].get(1)   # aspetta posto a valle (blocco BAS)
                yield queues[i + 1].put(n)
            if i > 0 and slots[i] is not None:
                yield slots[i].put(1)           # libera il proprio posto (coda+macchina i)
            if i == m - 1 and cards is not None:
                yield cards.put(1)              # la card torna libera all'uscita
            D[n, i] = env.now

    for i in range(m):
        env.process(station(i))
    env.run()
    return D
