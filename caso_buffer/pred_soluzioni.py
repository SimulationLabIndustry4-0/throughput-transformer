"""Predizione del Transformer (modello finale, fp32, ensemble) su tutte le soluzioni finali dello studio, per l'errore del surrogato sulle soluzioni
ottimizzate da ogni metodo. PyTorch (CPU basta). Uscita: results/caso_buffer/studio/pred_soluzioni.json"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from surrogato import Surrogato  # noqa: E402

OUT = "results/caso_buffer/studio"
I = {i["name"]: i for i in json.load(open(os.path.join(OUT, "istanze.json")))}
S = Surrogato(amp=False)
res = {}
for f in sorted(f for f in glob.glob(os.path.join(OUT, "cpu_*.json")) if not f.endswith(".parziale.json")):
    c = json.load(open(f))
    if "final" not in c and os.path.exists(f.replace(".json", ".parziale.json")):
        c = json.load(open(f.replace(".json", ".parziale.json")))
    if "final" not in c:
        continue
    nm = c["name"]
    S.set_line(I[nm]["st"], I[nm]["kind"] == "transfer")
    res[nm] = dict(zip(c["final"]["names"], S.predict(np.array(c["final"]["allocs"])).tolist()))
json.dump(res, open(os.path.join(OUT, "pred_soluzioni.json"), "w"), indent=1)
print(len(res), "istanze")
