"""Studio, parte GPU: ricerca locale con il Transformer (caso_buffer/surrogato.py) da ogni partenza e shortlist
per la verifica con simulazione. Uscita: results/caso_buffer/studio/gpu_<istanza>.json (una per istanza).
Tempi: secondi di parete sulla V100 (modello gia' caricato; token statici calcolati una volta per linea).
Modello: TH_MODEL (variabile d'ambiente, default v6c = modello finale); per un altro modello le uscite sono
gpu_<TH_MODEL>_<istanza>.json. studio_cpu.py e analisi_studio.py leggono gpu_<istanza>.json, cioe' il modello finale, e
chiamano "v6" (v6, v6_p0, v6+sim, v6+saa) le soluzioni del Transformer."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ricerca import local_search, moves  # noqa: E402
from surrogato import MODEL, Surrogato  # noqa: E402

OUT = "results/caso_buffer/studio"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--short", type=int, default=20, help="dimensione della shortlist")
    ap.add_argument("--only", default="", help="nomi di istanze separati da virgole (prova)")
    a = ap.parse_args()
    I = json.load(open(os.path.join(OUT, "istanze.json")))
    t0 = time.perf_counter()
    S = Surrogato(amp=False)
    t_load = time.perf_counter() - t0
    print("device", S.dev, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", f"caricamento {t_load:.1f} s")
    for inst in I:
        if a.only and inst["name"] not in a.only.split(","):
            continue
        lo, hi = inst["lo"], inst["hi"]
        sync()
        t0 = time.perf_counter()
        S.set_line(inst["st"], inst["kind"] == "transfer")
        runs = []
        for a0 in inst["starts"]:
            tr = []
            r = local_search(lambda X: S.predict(X), a0, lo, hi, trace=tr)
            sync()
            r["trace"] = tr
            runs.append(r)
        best = max(runs, key=lambda r: r["f"])
        # shortlist: soluzioni delle partenze + vicini a uno scambio della migliore, ordinati per predizione
        C = np.vstack([np.array([r["alloc"] for r in runs]), moves(np.array(best["alloc"]), 1, lo, hi)])
        C = np.unique(C, axis=0)
        p = S.predict(C)
        sync()
        o = np.argsort(-p)[: a.short]
        t_tot = time.perf_counter() - t0
        res = dict(name=inst["name"], runs=runs, best=best["alloc"], best_pred=best["f"],
                   shortlist=C[o].tolist(), shortlist_pred=p[o].tolist(), t_gpu_s=t_tot, t_load_s=t_load,
                   n_eval=int(sum(r["n_eval"] for r in runs) + len(C)),
                   pred_uniform=float(S.predict(np.array([inst["starts"][0]]))[0]))
        fo = f"gpu_{inst['name']}.json" if MODEL == "v6c" else f"gpu_{MODEL}_{inst['name']}.json"
        json.dump(res, open(os.path.join(OUT, fo), "w"))
        print(inst["name"], f"k {inst['k']} B {inst['B']}: {MODEL} {best['f']:.4f} (uniforme {res['pred_uniform']:.4f}) "
              f"partenze {[round(r['f'], 4) for r in runs]} valutazioni {res['n_eval']} tempo {t_tot:.1f} s", flush=True)


if __name__ == "__main__":
    main()
