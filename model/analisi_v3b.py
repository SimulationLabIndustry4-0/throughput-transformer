"""(funzioni condivise con analisi_v4.py) Riassunto della campagna v3b. Legge data/v3/v3b.npz, data/v3/v3bim.npz e results/v3b/*/.

  1. MAPE % per ruolo e modo di tutti i modelli, con il pavimento di rumore delle etichette accanto;
     per i ruoli a 20 repliche (test_iid, test_short, test_xlong, test_bn) e' il numero pulito da pubblicare;
  2. ablazione dell'attenzione (deepsets = stessi token e blocchi, nessuna self-attention);
  3. budget 4x (240k passi) per M e L;
  4. estrapolazione in K (2-4, 5-20, 21-40, 41-80) per fasce di K;
  5. collo di bottiglia spostato da solo (test_bn): differenze appaiate e riproduzione del modello;
  6. famiglia esclusa bimodale (v3bim).
Uso: python model/analisi_v3b.py
"""
import contextlib
import glob
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT, J = [], {}
FAMILY_ROLES = ("test_short_family", "test_iid_family", "test_long_family")
POOLED_FAMILY = "family_20rep"
FAMILY_NOTE = "family_20rep = famiglia esclusa K 2-40 (Tab. 1, 20 repliche); test_family = controllo separato (5 repliche)."


def role_mape(metrics, role, mode):
    """MAPE di un seme. Per la famiglia esclusa ogni campione pesa uno, anche fra split di taglia diversa."""
    if role != POOLED_FAMILY:
        return metrics.get(role, {}).get(mode, {}).get("MAPE_%")
    if not all(r in metrics for r in FAMILY_ROLES):
        return None
    groups = [metrics[r][mode] for r in FAMILY_ROLES if mode in metrics[r]]
    n = sum(g["n"] for g in groups)
    return sum(g["n"] * g["MAPE_%"] for g in groups) / n if n else None


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


def load_runs(names_filter, res="results/v3b"):
    runs = {}
    for f in sorted(glob.glob(f"{res}/*/metrics.json")):
        n = os.path.basename(os.path.dirname(f))
        if names_filter(n):
            runs[n] = (json.load(open(f)), os.path.join(os.path.dirname(f), "preds.npz"))
    return runs


def floor(D, sel):
    R, n, y = D["th_reps"][sel], D["reps"][sel], D["y"][sel]
    se = np.nanstd(R, axis=1, ddof=1) / np.sqrt(n)
    return float(100 * np.mean(np.sqrt(2 / np.pi) * se / y))


def mva_exp(D, idx):
    ls, lk, li, tm, W = D["line_start"], D["line_K"], D["line_idx"], D["t_mean"], D["W"]
    out = np.full(len(idx), np.nan)
    for j, i in enumerate(idx):
        w = int(W[i])
        if w <= 0:
            continue
        t = tm[ls[li[i]]:ls[li[i]] + lk[li[i]]].astype(np.float64)
        Q = np.zeros_like(t)
        for k in range(1, w + 1):
            Rr = t * (1 + Q)
            th = k / Rr.sum()
            Q = th * Rr
        out[j] = th * t.max()
    return out


def table(D, runs, roles, cols, prefix=""):
    role, mode, y, W, W0 = D["role"], D["mode"], D["y"], D["W"], D["W0"]
    p(f"{'ruolo':18s}{'modo':11s}{'n':>8s}{'pavim.':>8s}" + "".join(f"{c[0]:>12s}" for c in cols) + f"{'PWC':>8s}{'MVA-exp':>9s}")
    rng = np.random.default_rng(0)
    for r in roles:
        for md in ("tutti", "conwip", "bas", "conwip_bas"):
            sel = np.isin(role, FAMILY_ROLES) if r == POOLED_FAMILY else (role == r)
            if md != "tutti":
                sel &= mode == md
            if sel.sum() == 0:
                continue
            row = {"n": int(sel.sum()), "pavimento": floor(D, sel)}
            for label, names in cols:
                values = [role_mape(runs[n][0], r, md) for n in names if n in runs]
                v = [x for x in values if x is not None]
                row[label] = (float(np.mean(v)), float(np.std(v)), len(v)) if v else None
            pwc = mv = np.nan
            if md == "conwip":
                s = np.flatnonzero(sel)
                if len(s) > 20000:
                    s = np.sort(rng.choice(s, 20000, replace=False))
                pwc = float(100 * np.mean(np.abs(W[s] / (W0[s] + W[s] - 1) / y[s] - 1)))
                mv = float(100 * np.mean(np.abs(mva_exp(D, s) / y[s] - 1)))
            row.update(PWC=pwc, MVA_exp=mv)
            J[f"{prefix}{r}/{md}"] = row
            cells = "".join(f"{row[c[0]][0]:>12.3f}" if row[c[0]] else f"{'—':>12s}" for c in cols)
            p(f"{r:18s}{md:11s}{row['n']:>8,}{row['pavimento']:>8.3f}{cells}{pwc:>8.3f}{mv:>9.3f}")


def by_k(D, runs, names, roles):
    y, K = D["y"], D["K"]
    for n in names:
        if n not in runs:
            continue
        P = np.load(runs[n][1])
        p(f"  {n}:")
        for r in roles:
            if f"{r}_pred" not in P:
                continue
            idx, pr = P[f"{r}_idx"], P[f"{r}_pred"]
            ape = 100 * np.abs(pr / y[idx] - 1)
            for lo, hi in [(2, 3), (3, 4), (4, 5), (5, 11), (11, 16), (16, 21), (21, 31), (31, 41), (41, 51), (51, 61),
                           (61, 71), (71, 81), (81, 91), (91, 101)]:
                s = (K[idx] >= lo) & (K[idx] < hi)
                if s.sum():
                    p(f"     {r:12s} K [{lo},{hi}): n={s.sum():>6,} MAPE {ape[s].mean():6.3f}  p95 {np.quantile(ape[s], .95):6.2f}")


def perm(npz, runs, names, which):
    import analisi_perm_v3

    pf = [runs[n][1] for n in names if n in runs]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = analisi_perm_v3.main(npz, pf, which)
    for line in buf.getvalue().splitlines():
        p("  " + line)
    return res



if __name__ == "__main__":
    # ------------------------------------------------------------------ v3b (famiglia esclusa: uniforme)
    D = np.load("data/v3/v3b.npz")
    runs = load_runs(lambda n: "bim" not in n)
    seeds = [f"M_N1M_alibi_s{i}" for i in range(3)]
    COLS = [("M alibi", seeds), ("M 240k", ["M_N1M_alibi_240k"]), ("L", ["L_N1M_alibi_s0"]), ("L 240k", ["L_N1M_alibi_240k"]),
            ("M senza pos", ["M_N1M_none_s0"]), ("senza attenz", ["deepsets_N1M_s0", "deepsets_N1M_s1"]),
            ("MLP riass", ["mlp_summary_N1M"]), ("MLP paper", ["mlp_paper"])]
    ROLES = ["val", "test_iid", "test_iid_family", "test_family", "test_short", "test_short_family", "test_long",
             "test_xlong", "test_xlong_family", "grid_test", "test_perm", "test_bn"]
    p("=" * 120)
    p("1. MAPE % (pavim. = MAPE minima di un modello perfetto, dovuta al rumore delle etichette; M alibi = media 3 semi,")
    p("   senza attenz = deepsets media 2 semi). test_iid/short/xlong/bn: 20 repliche, linee mai viste.")
    table(D, runs, ROLES, COLS)
    p("\n2. Errore per numero di stazioni K (training su K 5-20)")
    by_k(D, runs, ["M_N1M_alibi_s0", "M_N1M_alibi_240k", "L_N1M_alibi_240k", "deepsets_N1M_s0"],
         ["test_short", "test_iid", "test_long", "test_xlong"])
    p("\n3. Curve di training delle run lunghe (val MAPE % ogni 2000 passi, ogni 10 punti)")
    for n in ["M_N1M_alibi_240k", "L_N1M_alibi_240k", "deepsets_N1M_s0"]:
        if n in runs:
            h = runs[n][0]["history"]
            p(f"  {n:20s} " + " ".join(f"{x['step'] // 1000}k:{x['val_MAPE_%']:.3f}" for x in h[9::10])
              + f" | {runs[n][0]['train_time_s'] / 3600:.1f} h, {h[-1]['campioni_al_s']:,.0f} campioni/s, "
                f"param {runs[n][0]['n_params']:,}")
    p("\n4. Collo di bottiglia spostato DA SOLO (test_bn): 6 posizioni dalla prima all'ultima, rispetto a 'collo in testa'")
    J["test_bn"] = perm("data/v3/v3b.npz", runs, ["M_N1M_alibi_s0", "M_N1M_none_s0", "deepsets_N1M_s0"], "test_bn")
    p("\n5. Permutazioni complete (test_perm), anche per il modello senza attenzione")
    J["test_perm"] = perm("data/v3/v3b.npz", runs, ["M_N1M_alibi_s0", "deepsets_N1M_s0"], "test_perm")

    # ------------------------------------------------------------------ v3bim (famiglia esclusa: bimodale)
    if os.path.exists("data/v3/v3bim.npz"):
        Db = np.load("data/v3/v3bim.npz")
        rb = load_runs(lambda n: "bim" in n)
        p("\n6. Famiglia esclusa BIMODALE (v3bim.npz: training senza linee con stazioni bimodali; uniforme ora nel training)")
        table(Db, rb, ["val", "test_family", "test_iid", "test_iid_family", "test_long", "test_long_family", "test_xlong_family"],
              [("M alibi", ["M_bim_alibi_s0"]), ("senza attenz", ["deepsets_bim_s0"]), ("MLP riass", ["mlp_summary_bim"])],
              prefix="bim/")
    os.makedirs("results/v3b", exist_ok=True)
    open("results/v3b/riassunto.txt", "w").write("\n".join(OUT) + "\n")
    json.dump(J, open("results/v3b/riassunto.json", "w"), indent=1, default=float)
