"""Casi di letteratura: simulazione, DDX, Transformer e catena di Markov."""
import json
import os

import numpy as np


def markov_th(case):
    """TH esatto dei casi 4-6 in pezzi/ciclo, normalizzato per il confronto con le predizioni."""
    per_cycle = {3: 0.899285, 4: 0.753900, 5: 0.793689}
    tb = 1 + max(np.array(case["p"]) / np.array(case["r"]))
    return per_cycle[case["cid"]] * tb


def main():
    ver = os.environ.get("TH_FINAL", "v6c")
    root = "results/benchmark_lett"
    cases = json.load(open(f"{root}/casi.json"))
    preds = [json.load(open(f"{root}/pred_{ver}_M_alibi_360k_s{s}_bbs.json"))["pred"] for s in (0, 1)]
    for c in cases:
        cid = c["cid"]
        tb = 1 + max(np.array(c["p"]) / np.array(c["r"]))
        sim, ddx = c["th_bbs"], c["th_ddx"]
        p0, p1 = (run[str(cid)] for run in preds)
        ens = (p0 + p1) / 2
        print(f"Caso {cid + 1}, K {c['k']}, N {c['N']}, riferimento pubblicato da Adwan et al. {c['ref']}, "
              f"sim/ciclo {sim/tb:.4f} se {c['th_bbs_sd']/tb/np.sqrt(10):.4f}, DDX/ciclo {ddx/tb:.4f}, max r {max(c['r'])}")
        print(f"  vs simulazione: Transformer s0 {100*(p0/sim-1):+.2f}% s1 {100*(p1/sim-1):+.2f}% "
              f"ensemble {100*(ens/sim-1):+.2f}% DDX {100*(ddx/sim-1):+.2f}%")
        if cid >= 3:
            published = c["ref"] * tb
            print(f"  vs valore pubblicato da Adwan et al.: sim {100*(sim/published-1):+.2f}% "
                  f"Transformer ensemble {100*(ens/published-1):+.2f}% DDX {100*(ddx/published-1):+.2f}%")
            exact = markov_th(c)
            print(f"  vs catena di Markov ({exact/tb:.6f} pezzi/ciclo): sim {100*(sim/exact-1):+.2f}% "
                  f"Transformer ensemble {100*(ens/exact-1):+.2f}% DDX {100*(ddx/exact-1):+.2f}%")


if __name__ == "__main__":
    main()
