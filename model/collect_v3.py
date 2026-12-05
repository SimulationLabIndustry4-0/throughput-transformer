"""Parquet del generatore v3 -> .npz piatto.

Token stazione in forma piatta: tok[n_staz_tot, F], line_start[n_linee], line_K[n_linee] (niente padding a Kmax).
Feature stazione (FEAT_ST) e globali (FEAT_GL). In piu' le feature riassuntive per la baseline
appresa "equa" (MLP su riassunti della linea, addestrata sugli stessi dati del Transformer).

Ruoli dei campioni:
  grid_train / grid_test   20% delle coppie (alfa, K) in test (in v3 ogni coppia ha numeri casuali propri)
  train / val              linee di train senza la famiglia esclusa; 10% delle linee in val (per linea)
  test_family              linee di train che contengono la famiglia esclusa (--holdout, default uniform)
  test_long, test_perm     dai rispettivi split
Uso: python model/collect_v3.py data/v3 data/v3/v3.npz [--holdout uniform]
"""
import argparse
import glob
import os
import zlib

import numpy as np
import pandas as pd

NQ = 16
FEAT_ST = [f"log1p_q{k:02d}" for k in range(NQ)] + [
    "t_rel", "log1p_scv", "log1p_b_up", "unl_up", "log1p_b_down", "unl_down", "rel_pos", "is_first", "is_last"]
FEAT_GL = ["log_W", "W_over_K", "W_over_W0", "conwip", "log_K", "W0_over_K", "finite_buf", "bbs"]   # bbs: v5
FEAT_SUM = ["log_W", "W_over_W0", "conwip", "log_K", "W0_over_K", "finite_buf", "scv_mean", "scv_max", "scv_bn",
            "scv_tw", "t2_rel", "n_near_bn", "mean_t_rel", "mean_log1p_b", "min_b", "frac_b0"]


def h01(*keys):
    return (zlib.crc32(("|".join(map(str, keys))).encode()) % 10_000) / 10_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--holdout", default="uniform")
    a = ap.parse_args()
    S = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.root, "*", "samples_*.parquet")))],
                  ignore_index=True)
    T = pd.concat([pd.read_parquet(f, columns=None) for f in sorted(glob.glob(os.path.join(a.root, "*", "stations_*.parquet")))],
                  ignore_index=True)
    T = T.drop(columns=["params"]).sort_values(["split", "line_id", "pos"]).reset_index(drop=True)
    S = S.sort_values(["split", "line_id", "W"]).reset_index(drop=True)
    # ---- token piatti
    q = np.log1p(T[[f"q{k:02d}" for k in range(NQ)]].to_numpy())
    bu, bd = T.b_up.to_numpy(), T.b_down.to_numpy()
    tok = np.column_stack([
        q, T.t_rel, np.log1p(T.scv), np.log1p(np.clip(bu, 0, None)), bu < 0, np.log1p(np.clip(bd, 0, None)), bd < 0,
        T.pos / (T.K - 1), T.pos == 0, T.pos == T.K - 1]).astype(np.float32)
    first = np.flatnonzero(T.pos.to_numpy() == 0)
    lines = T.iloc[first][["split", "line_id", "K"]].reset_index(drop=True)
    line_start = first.astype(np.int64)
    line_K = lines.K.to_numpy().astype(np.int64)
    lkey = {(s, l): i for i, (s, l) in enumerate(zip(lines.split, lines.line_id))}
    # ---- riassunti per linea (baseline equa)
    g = T.groupby(["split", "line_id"], sort=False)
    tr = T.t_rel.to_numpy()
    scv = T.scv.to_numpy()
    T["_tw"] = scv * tr ** 2
    T["_near"] = (tr > 0.9).astype(float)
    T["_b"] = np.where(bd >= 0, np.log1p(np.clip(bd, 0, None)), np.nan)
    T["_bmin"] = np.where(bd >= 0, bd, np.nan)
    T["_b0"] = np.where(bd >= 0, (bd == 0).astype(float), np.nan)
    T["_bnscv"] = np.where(tr >= 0.999999, scv, np.nan)
    T["_t2"] = tr
    agg = g.agg(scv_mean=("scv", "mean"), scv_max=("scv", "max"), scv_bn=("_bnscv", "max"), tw=("_tw", "sum"),
                tsq=("t_rel", lambda x: float(np.sum(np.asarray(x) ** 2))), n_near=("_near", "sum"),
                mean_t=("t_rel", "mean"), mb=("_b", "mean"), minb=("_bmin", "min"), fb0=("_b0", "mean"),
                t2=("_t2", lambda x: float(np.sort(np.asarray(x))[-2]) if len(x) > 1 else 0.0)).reset_index()
    agg["li"] = [lkey[(s, l)] for s, l in zip(agg.split, agg.line_id)]
    agg = agg.set_index("li").sort_index()
    fam_lines = set(map(tuple, T.loc[T.family == a.holdout, ["split", "line_id"]].drop_duplicates().to_numpy()))
    # ---- campioni
    line_idx = np.array([lkey[(s, l)] for s, l in zip(S.split, S.line_id)])
    W, K, W0 = S.W.to_numpy().astype(float), S.K.to_numpy().astype(float), S.W0.to_numpy()
    conw = W > 0
    logW = np.where(conw, np.log(np.maximum(W, 1)), 0)
    G = np.column_stack([logW, W / K, W / W0, conw, np.log(K), W0 / K, S.any_finite_buf,
                         (S["mode"] == "bbs").to_numpy()]).astype(np.float32)
    A = agg.loc[line_idx]
    SUM = np.column_stack([logW, W / W0, conw, np.log(K), W0 / K, S.any_finite_buf, A.scv_mean, A.scv_max, A.scv_bn,
                           A.tw / A.tsq, A.t2, A.n_near, A.mean_t, A.mb.fillna(-1), A.minb.fillna(-1),
                           A.fb0.fillna(-1)]).astype(np.float32)
    role = np.array(S.split.to_numpy(), dtype=object)
    isg = (S.split == "grid").to_numpy()
    role[isg] = np.where([h01("grid", al, k) < 0.2 for al, k in zip(S.alpha[isg], S.K[isg])], "grid_test", "grid_train")
    ist = S.split.isin(["train", "train4", "train5", "train6", "train6c"]).to_numpy()  # train4 = v4 su K 2-40, train5 = v5 (BBS, guasti)
    hold = np.array([(s, l) in fam_lines for s, l in zip(S.split, S.line_id)])
    role[ist] = np.where(hold[ist], "test_family",
                         np.where([h01(sp, l) < 0.1 for sp, l in zip(S.split[ist], S.line_id[ist])], "val", "train"))
    for sp in ("test_long", "test_iid", "test_short", "test_xlong", "test_xxlong", "test5", "test6"):          # linee con la famiglia esclusa
        role[(S.split == sp).to_numpy() & hold] = f"{sp}_family"
    R = int(S.reps.max())
    th_reps = np.full((len(S), R), np.nan, np.float32)
    for i, r in enumerate(S.th_reps.to_numpy()):
        th_reps[i, :len(r)] = r
    np.savez(
        a.out, tok=tok, line_start=line_start, line_K=line_K, G=G, SUM=SUM, line_idx=line_idx,
        y=S.th_rb.to_numpy(np.float32), ci_rel=S.ci_rel.to_numpy(np.float32), role=role.astype(str),
        mode=S["mode"].to_numpy().astype(str), K=S.K.to_numpy(), W=S.W.to_numpy(), W0=W0.astype(np.float32),
        scv_mean=S.scv_mean.to_numpy(np.float32), alpha=S.alpha.to_numpy(np.float32), base=S.base.to_numpy(),
        perm=S.perm.to_numpy(), control=S.control.to_numpy(),
        transfer=(S.transfer.fillna(0) if 'transfer' in S else pd.Series(0, index=S.index)).to_numpy(np.int8), line_id=S.line_id.to_numpy(), reps=S.reps.to_numpy(),
        th_reps=th_reps, t_mean=T["mean"].to_numpy(np.float32),
        feat_st=np.array(FEAT_ST), feat_gl=np.array(FEAT_GL), feat_sum=np.array(FEAT_SUM), holdout=np.array(a.holdout))
    print(f"{len(S)} campioni, {len(lines)} linee, {len(T)} stazioni -> {a.out}  (famiglia esclusa: {a.holdout})")
    print(pd.crosstab(pd.Series(role, name="ruolo"), S["mode"]))
    print(S.assign(ruolo=role).groupby("ruolo").agg(n=("th_rb", "size"), K_min=("K", "min"), K_max=("K", "max"),
                                                    th_rb=("th_rb", "mean"), ci_rel_med=("ci_rel", "median"),
                                                    reps=("reps", "max"), little_max=("little_err", "max")))
    tr_fams = set(T.loc[T.split.isin(["train", "train4", "train5", "train6", "train6c"]) & ~pd.Series([(s, l) in fam_lines for s, l in zip(T.split, T.line_id)]),
                        "family"].unique())
    assert a.holdout not in tr_fams, "la famiglia esclusa e' finita nel training"
    print("famiglie nel training:", sorted(tr_fams))


if __name__ == "__main__":
    main()
