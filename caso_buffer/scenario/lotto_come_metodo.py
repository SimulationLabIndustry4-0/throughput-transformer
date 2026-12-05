"""Scenario camme: i cammini della corsa IN LOTTO (gpu_lotto.py) come metodo a se' per finale.py, cpu.py, analisi.py e
confronto_modello.py, cosi' che tempo e progetti vengano dalla stessa corsa (revisione 04/12).

Legge gpu_<base>_lotto.json e scrive gpu_<base>L.json (es. v6c -> v6cL) con lo schema di gpu.py: per ogni run name, S, u
(da istanze.json), path, vals e n_eval (ricostruito dal cammino: 1 + mosse valutate a ogni passo, come in gpu_lotto.py);
t_s per configurazione non esiste in lotto (None). In cima: t_total_s e wall_s = tempo della corsa in lotto, lotto=True,
model = <base> (il modello che ha prodotto le stime: i checkpoint restano results/<base>/), seq_ref = gpu_<base>.json
(la corsa una configurazione alla volta, solo per i confronti). I file esistenti non cambiano.
Uso: python caso_buffer/scenario/lotto_come_metodo.py [--base v6c]
Poi: TH_MODEL=<base>L per finale.py, cpu.py (pilota, pilota_ana), analisi.py.
NON usare TH_MODEL=<base>L con gli script che importano surrogato.py (gpu.py, gpu_lotto.py, pred_punti.py)."""
import argparse
import json
import os

OUT = "results/caso_buffer/scenario"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v6c")
    a = ap.parse_args()
    Z = json.load(open(os.path.join(OUT, f"gpu_{a.base}_lotto.json")))
    I = {x["name"]: x for x in json.load(open(os.path.join(OUT, "istanze.json")))["instances"]}
    runs = []
    for r in Z["runs"]:
        inst = I[r["name"]]
        hi = inst["hi"]
        n_eval = 1 + sum(sum(1 for v in p if v < hi) for p in r["path"][:-1])
        runs.append(dict(name=r["name"], S=inst["S"], u=inst["u"], path=r["path"], vals=r["vals"], n_eval=n_eval, t_s=None))
    tot = sum(x["n_eval"] for x in runs)
    assert tot == Z["n_eval"], (tot, Z["n_eval"])
    res = {k: v for k, v in Z.items() if k != "runs"}
    res.update(runs=runs, wall_s=Z["t_total_s"], lotto=True, model=a.base, seq_ref=f"gpu_{a.base}.json",
               source=f"gpu_{a.base}_lotto.json")
    fo = os.path.join(OUT, f"gpu_{a.base}L.json")
    json.dump(res, open(fo, "w"))
    print(f"scritto {fo}: {len(runs)} configurazioni, {tot} valutazioni (= n_eval della corsa in lotto), "
          f"t_total_s {Z['t_total_s']:.3f} s su {Z['gpu']}")


if __name__ == "__main__":
    main()
