"""Loaders of the test rows of the final model with the predictions of both seeds (model/numeri_tab1.py), and of the
DDX grids. The functions keep the historical prefix v6_ (v6_rows, v6_sources, GRID_RUNS["v6"]): they load the final model.

Sources (read only): results/v6c/v6c_s{0,1}_eval/preds.npz, results/v6c/righe_test.csv.gz (scripts/evaluate.sh final),
results/guasti{,2}/casi.csv and pred_<run>.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
FINAL = os.environ.get("TH_FINAL", "v6c")   # folder of the final model
V6_RUNS = [f"{FINAL}_s0_eval", f"{FINAL}_s1_eval"]
REPS_TEST = 20                       # replications of every general test set (test_short ... test_xxlong, test6)
FLOOR_K = float(np.sqrt(2 / np.pi))  # E|mean - true| = sqrt(2/pi) * standard error


def v6_sources():
    return [ROOT / f"results/{FINAL}/{r}/preds.npz" for r in V6_RUNS] + [ROOT / f"results/{FINAL}/righe_test.csv.gz"]


def v6_rows(roles) -> pd.DataFrame:
    """One row per test sample of the given roles, with columns pred_s0, pred_s1, ape_s0, ape_s1 (in %)
    and the per-sample noise floor contribution floor = 100 sqrt(2/pi) se/y, se/y = ci_rel / t_{0.975, R-1}."""
    meta = pd.read_csv(ROOT / f"results/{FINAL}/righe_test.csv.gz").set_index("idx")
    parts = []
    for role in roles:
        df = None
        for s, run in enumerate(V6_RUNS):
            z = np.load(ROOT / f"results/{FINAL}/{run}/preds.npz")
            d = pd.DataFrame({"idx": z[f"{role}_idx"], f"pred_s{s}": z[f"{role}_pred"].astype(np.float64)})
            df = d if df is None else df.merge(d, on="idx", how="inner", validate="one_to_one")
        df = df.join(meta, on="idx")
        assert (df.role == role).all(), role
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    for s in range(len(V6_RUNS)):
        df[f"ape_s{s}"] = 100 * np.abs(df[f"pred_s{s}"] / df.y - 1)
    tq = stats.t.ppf(0.975, REPS_TEST - 1)
    df["floor"] = 100 * FLOOR_K * df.ci_rel / tq
    return df


def mape_by(df: pd.DataFrame, key) -> pd.DataFrame:
    """MAPE per group for each seed, their mean (the number reported in the paper) and the floor."""
    g = df.groupby(key, observed=True)
    out = pd.DataFrame({"n": g.size(), "mape_s0": g.ape_s0.mean(), "mape_s1": g.ape_s1.mean(), "floor": g.floor.mean()})
    out["mape"] = (out.mape_s0 + out.mape_s1) / 2
    return out.reset_index()


GRID_RUNS = {"v6": [f"{FINAL}_M_alibi_360k_s0_bbs", f"{FINAL}_M_alibi_360k_s1_bbs"]}   # key "v6" = final model
K_BINS = [2, 5, 10, 20, 40, 60, 80]
K_LABELS = ["3–5", "6–10", "11–20", "21–40", "41–60", "61–80"]


def grid_sources(folder: str):
    R = ROOT / "results" / folder
    return [R / "casi.csv"] + [R / f"pred_{r}.json" for v in GRID_RUNS.values() for r in v]


def ddx_grid(folder: str = "guasti2") -> pd.DataFrame:
    """Lines of a DDX grid (het < 2, i.e. without the 3-machine example of the MIT notes), truth th_bbs, with the
    predictions of each seed (<ver>_s<i>) and the ensemble mean (<ver>)."""
    R = ROOT / "results" / folder
    df = pd.read_csv(R / "casi.csv")
    df = df[df.het < 2].copy()
    for ver, runs in GRID_RUNS.items():
        for s, run in enumerate(runs):
            P = json.load(open(R / f"pred_{run}.json"))["pred"]
            df[f"{ver}_s{s}"] = df.cid.astype(str).map(P).astype(np.float64)
        df[ver] = df[[f"{ver}_s{s}" for s in range(len(runs))]].mean(axis=1)
    assert not df.filter(regex="^v6").isna().any().any()
    # standard error of the 3-replication mean and its expected absolute error (noise floor, in %)
    df["floor"] = 100 * FLOOR_K * df.th_bbs_sd / np.sqrt(3) / df.th_bbs
    df["kcls"] = pd.cut(df.k, K_BINS, labels=K_LABELS)
    return df


def boot_ci(x, n=4000, seed=20261120):
    """95 % percentile bootstrap interval of the mean over lines."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_ci_lines(ape, line_id, n=4000, seed=20261120):
    """95 % percentile bootstrap interval of the mean over samples, resampling whole lines (the samples of one line,
    e.g. several W of a CONWIP line, are correlated)."""
    d = pd.DataFrame({"a": np.asarray(ape, float), "l": np.asarray(line_id)}).groupby("l").a.agg(["sum", "size"])
    s, c = d["sum"].to_numpy(), d["size"].to_numpy()
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(s), size=(n, len(s)))
    m = s[i].sum(axis=1) / c[i].sum(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
