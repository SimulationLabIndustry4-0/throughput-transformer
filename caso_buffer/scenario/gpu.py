"""Scenario camme, parte GPU: cammino greedy del buffer minimo con il Transformer per TUTTE le 128 configurazioni
(fino a N_i = 40 ovunque) e predizioni di controllo. Uscita: results/caso_buffer/scenario/gpu_<TH_MODEL>.json
(TH_MODEL: variabile d'ambiente, default v6c = modello finale, caso_buffer/surrogato.py).
Tempi: parete sulla V100 per configurazione (token statici calcolati una volta per configurazione) e totale.
Convenzione: BBS, il Transformer riceve le capacita' N_i con il flag bbs = 1 (verificata in caso_buffer/verifica_surrogato.py).
TH in pezzi/ora = 60 / tau * y / t_b con y = TH/r_b predetto e t_b in cicli."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from camme import TAU  # noqa: E402
from greedy import greedy_path  # noqa: E402
from surrogato import MODEL, Surrogato  # noqa: E402

OUT = "results/caso_buffer/scenario"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amp", action="store_true", help="fp16 (default fp32 come lo studio)")
    a = ap.parse_args()
    D = json.load(open(os.path.join(OUT, "istanze.json")))
    t0 = time.perf_counter()
    S = Surrogato(amp=a.amp)
    t_load = time.perf_counter() - t0
    print("device", S.dev, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", f"caricamento {t_load:.1f} s")
    # riscaldamento (compilazione dei kernel) su una configurazione, non conteggiato
    S.set_line(D["instances"][0]["st"], True)
    S.predict(np.full((64, 9), 10))
    sync()
    res, t_all = [], time.perf_counter()
    for inst in D["instances"]:
        sync()
        t0 = time.perf_counter()
        S.set_line(inst["st"], True)
        scale = 60.0 / TAU / inst["t_b"]
        g = greedy_path(lambda X: S.predict(X) * scale, 9, inst["lo"], inst["hi"])
        sync()
        t = time.perf_counter() - t0
        # predizioni per seme lungo il cammino (incertezza: disaccordo fra i semi)
        P = S.predict(np.array(g["path"]), per_seed=True) * scale
        res.append(dict(name=inst["name"], S=inst["S"], u=inst["u"], path=g["path"], vals=g["vals"],
                        seed_vals=P.tolist(), n_eval=g["n_eval"], t_s=t))
        print(inst["name"], f"u {inst['u']} valutazioni {g['n_eval']} {t:.2f} s TH(2) {g['vals'][0]:.2f} "
              f"TH(40) {g['vals'][-1]:.2f} pezzi/h", flush=True)
    t_all = time.perf_counter() - t_all
    json.dump(dict(runs=res, t_total_s=t_all, t_load_s=t_load, amp=a.amp,
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
              open(os.path.join(OUT, f"gpu_{MODEL}.json"), "w"))
    print("scritto", os.path.join(OUT, f"gpu_{MODEL}.json"))
    print(f"totale {t_all:.1f} s, valutazioni {sum(r['n_eval'] for r in res)}")


if __name__ == "__main__":
    main()
