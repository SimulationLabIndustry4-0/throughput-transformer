"""Throughput estimate of a serial line with the final model of the paper (both seeds), from the command line.

Usage:  python estimator/estimate.py line.json
The JSON file describes one line as on the web page, for example
  {"mode": "bas", "buffers": [2, 2],
   "stations": [{"family": "gamma", "mean": 10, "scv": 0.5},
                {"family": "lognormal", "mean": 12, "scv": 1.0},
                {"family": "deterministic", "mean": 9}]}
mode: bas | bbs | conwip | conwip_bas; "W" (cards) for the CONWIP modes; buffers: K-1 values (waiting places for
BAS, capacity N for BBS). Families: exponential, gamma, erlang (k), lognormal, weibull, deterministic, near_det,
bimodal (w, ratio, scv_c), uniform, failure (c, p, r: base time, failure and repair probability), samples (list).
"""
import json
import sys

import numpy as np

import core

if __name__ == "__main__":
    line = core.parse_line(json.load(open(sys.argv[1])))
    tok, g, t_b, W0, _ = core.build(line)
    p = core.Ensemble().predict_batch([tok], np.stack([g]))[:, 0]
    th = float(p.mean())
    print(f"TH / r_b = {th:.5f}   (seeds {p[0]:.5f}, {p[1]:.5f})")
    print(f"TH = {th / t_b:.6g} parts per time unit of the processing times (bottleneck mean {t_b:.6g})")
    for w in line["warnings"]:
        print("warning:", w)
