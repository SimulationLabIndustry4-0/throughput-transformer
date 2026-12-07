"""Python estimator, the same as the web page: final model loading, station tokens and line features, training-range checks.

Everything that touches the network input is rebuilt from the project code, not re-implemented:
- architecture: model/train_v3.py (LineTransformer), checkpoint loading as in model/predici.py;
- station token: model/collect_v3.py (FEAT_ST), quantiles as in sim/famiglie.py quantile_features
  (16 quantiles of x / E[x] at levels (k + 0.5) / 16, np.quantile on 100,000 samples);
- global token: model/collect_v3.py (FEAT_GL), general formula (CONWIP, finite buffers, BBS flag);
- training ranges: sim/gen_v3.py and sim/famiglie.py (train, train4, train5, train6, train6c splits).
Target: TH / r_b with r_b = 1 / max_i E[p_i]. Ensemble = mean of the two seeds; |p0 - p1| / mean = disagreement.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from functools import lru_cache

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "model"))
from famiglie import N_QUANTILES, Q_LEVELS, _weibull_shape_for_scv, sample  # noqa: E402
from train_v3 import LineTransformer  # noqa: E402

CKPTS = [os.path.join(ROOT, "models", f"seed{s}.pt") for s in (0, 1)]
N_SAMPLES_Q = 100_000          # as in quantile_features
QSEED = 20261121               # seed of the site's quantile samples (training used per-station seeds)
UNLIMITED = -1

# ----------------------------------------------------------------------------------------- limits (hard)
K_MAX = 100                    # largest K in the test sets (test_xxlong 81-100)
MAX_SAMPLES_STATION = 20_000
MAX_SAMPLES_TOTAL = 200_000
MIN_SAMPLES_STATION = 32       # 16 quantile levels from 1/32 to 31/32
W_MAX = 2_000
BUF_MAX = 1_000

# ----------------------------------------------------------------------------------------- training ranges (soft)
# From sim/gen_v3.py (random_means, random_buffers, random_buffers5, random_Ws, transfer_line, K_RANGE)
# and sim/famiglie.py (random_station). Used only for warnings.
TRAIN = {
    "K": (2, 60),                         # train4 2-40, train5 2-40, train6 2-60
    "t_rel_min": 0.4,                     # means = t_b * U(0.4, 1); transfer lines >= 0.6
    "W_over_W0": (0.1, 3.0),              # W = max(1, round(r W0)), r log-uniform 0.1-3 (grid: W 1-30, balanced K 5-15)
    "bas_b": (0, 40),                     # BAS / CONWIP+BAS: b in 0-40 (waiting places, machine excluded)
    "bbs_N": (1, 40),                     # BBS: capacity N in 1-40 (counts the part on the downstream machine)
    "scv": {"gamma": (0.02, 2.5), "lognormal": (0.02, 2.5), "weibull": (0.02, 2.5)},
    "erlang_k": (2, 10),
    "bimodal": {"w": (0.05, 0.5), "ratio": (2.0, 6.0), "scv_c": (0.01, 0.2)},
    "failure": {"r": (0.01, 0.5), "e": (0.6, 0.99), "p": (0.0001, 0.34)},
    "uniform_scv": (0.03 ** 2, 0.55 ** 2),   # held-out family, range of the test lines
}
FAMILIES = ["exponential", "gamma", "erlang", "lognormal", "weibull", "deterministic", "near_det", "bimodal",
            "uniform", "failure", "samples"]


# ----------------------------------------------------------------------------------------- user-visible messages
# Every error and warning the user can see is a code with parameters. The English text below is the fallback (str() of
# the error, the "warnings" list); the page renders the code in the chosen language (docs/js/i18n.js, MSG table).
# Format specs are the subset understood by both Python and the page: {x}, {x:g}, {x:.Nf}; lists of station numbers are
# joined with commas (at most 8, then an ellipsis); a nested {"code", "params"} is rendered recursively.
MSG = {
    "missing_param": "missing parameter '{key}'",
    "not_number": "parameter '{key}' is not a number",
    "not_finite": "parameter '{key}' is not finite",
    "not_integer": "parameter '{key}' must be an integer",
    "below": "parameter '{key}' = {v:g} is below {lo:g}",
    "above": "parameter '{key}' = {v:g} is above {hi:g}",
    "station_object": "station must be an object",
    "unknown_family": "unknown family '{fam}'",
    "samples_list": "samples must be a list of numbers",
    "samples_count": "a station needs {lo}-{hi} samples (got {n})",
    "samples_numbers": "samples must be numbers",
    "samples_finite": "samples must be finite and non-negative",
    "samples_zero": "samples have zero mean",
    "weibull_scv": "Weibull SCV must be in 0.005-20",
    "request_object": "request must be an object",
    "mode_invalid": "mode must be one of {modes}",
    "stations_count": "a line needs 2-{kmax} stations",
    "station_error": "station {station}: {detail}",
    "samples_total": "more than {max} samples in total",
    "buffers_count": "give {n} buffers (one between each pair of stations)",
    "buffers_error": "buffers: {detail} (BBS capacities N >= 1, BAS waiting places b >= 0)",
    # warnings
    "w_few_samples": "only {n} samples: the 16 quantiles of the token are rough",
    "w_samples_scv": "SCV {scv:.2f} above 2.5, the largest SCV of the general families in training",
    "w_fail_r": "repair probability r = {r:g} outside the training range {lo:g}-{hi:g}",
    "w_fail_e_low": "isolated efficiency r/(r+p) = {e:.3f} below {lo:g}, the smallest in training",
    "w_fail_e_high": "isolated efficiency {e:.4f} is above the efficiency range of the common-base-time transfer lines in training (maximum {hi:g})",
    "w_scv": "{fam} SCV {scv:g} outside the training range {lo:g}-{hi:g}",
    "w_erlang": "Erlang k = {k} outside the training range {lo}-{hi}",
    "w_bimodal": "bimodal {key} = {v:g} outside the training range {lo:g}-{hi:g}",
    "w_uniform": "uniform family: held out from training (tested as an unseen family)",
    "w_uniform_scv": "uniform SCV {scv:g} outside the tested range {lo:.4f}-{hi:.4f}",
    "at_station": "station {station}: {detail}",
    "at_stations": "stations {stations} ({n}): {detail}",
    "w_buffer_one": "buffer after station {stations} outside the training range {lo}-{hi}",
    "w_buffer_many": "buffers after stations {stations} outside the training range {lo}-{hi}",
    "w_K": "K = {K} stations: beyond the training range for this kind of line (K ≤ {kmax}). For general reliable lines, Table 1 reports "
           "a MAPE of about 0.06% at K ≤ 40, 0.08% at 41–80 and 0.14% at 81–100",
    "w_lowmean_one": "station {stations}: mean time below 40% of the bottleneck's (in training ≥ 40%)",
    "w_lowmean_many": "stations {stations}: mean time below 40% of the bottleneck's (in training ≥ 40%)",
    "w_W": "W / W0 = {r:.2f} outside the training range {lo:g}-{hi:g} (W0 = Σ E[T_i] / max E[T_i] = {W0:.2f})",
    # request errors
    "body_large": "request larger than {mb} MB",
    "invalid_json": "invalid JSON",
    "too_many": "too many requests, wait a minute",
    "sim_k": "simulation is limited to {kmax} stations",
    "sim_busy": "another simulation is running, try again in a few seconds",
    "sim_rate": "at most {n} simulations every {minutes} minutes",
    "sim_timeout": "simulation stopped after {s} s",
    "sim_failed": "simulation failed: {detail}",
}


def msg(code, **params):
    return {"code": code, "params": params}


def msg_text(m):
    """English text of a message (fallback and logs)."""
    p = {}
    for k, v in m["params"].items():
        if isinstance(v, dict) and "code" in v:
            v = msg_text(v)
        elif isinstance(v, (list, tuple)):
            v = ", ".join(map(str, v[:8])) + ("…" if len(v) > 8 else "")
        p[k] = v
    return MSG[m["code"]].format(**p)


class InputError(ValueError):
    def __init__(self, code, **params):
        self.msg = msg(code, **params)
        super().__init__(msg_text(self.msg))


def _num(d, key, lo=None, hi=None, default=None, integer=False):
    v = d.get(key, default)
    if v is None:
        raise InputError("missing_param", key=key)
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise InputError("not_number", key=key)
    if not math.isfinite(v):
        raise InputError("not_finite", key=key)
    if integer:
        if abs(v - round(v)) > 1e-9:
            raise InputError("not_integer", key=key)
        v = int(round(v))
    if lo is not None and v < lo:
        raise InputError("below", key=key, v=v, lo=lo)
    if hi is not None and v > hi:
        raise InputError("above", key=key, v=v, hi=hi)
    return v


def failure_moments(p, r):
    """T = 1 + Bernoulli(p) Geom(r): mean and SCV (as sim/gen_v3.transfer_line)."""
    m = 1 + p / r
    m2 = (1 - p) + p * (1 + 2 / r + (2 - r) / r ** 2)
    return m, m2 / m ** 2 - 1


def parse_station(spec: dict):
    """User station spec -> (st dict in the format of sim/famiglie.py, samples or None, warnings as msg dicts).
    The st dict is what the generator stores for a station: family, mean, scv and the family parameters."""
    if not isinstance(spec, dict):
        raise InputError("station_object")
    fam = spec.get("family")
    if fam not in FAMILIES:
        raise InputError("unknown_family", fam=str(fam)[:40])
    w = []
    if fam == "samples":
        x = spec.get("samples")
        if not isinstance(x, list):
            raise InputError("samples_list")
        if len(x) < MIN_SAMPLES_STATION or len(x) > MAX_SAMPLES_STATION:
            raise InputError("samples_count", lo=MIN_SAMPLES_STATION, hi=MAX_SAMPLES_STATION, n=len(x))
        try:
            x = np.asarray(x, float)
        except (TypeError, ValueError):
            raise InputError("samples_numbers")
        if not np.all(np.isfinite(x)) or np.any(x < 0):
            raise InputError("samples_finite")
        m = float(x.mean())
        if m <= 0:
            raise InputError("samples_zero")
        scv = float(x.var() / m ** 2)        # population variance, as the 'empirical' family of the generator
        st = {"family": "empirical", "mean": m, "scv": scv, "vals": (x / m).tolist(),
              "probs": None, "n": int(len(x))}
        if len(x) < 200:
            w.append(msg("w_few_samples", n=len(x)))
        if scv > 2.5:
            w.append(msg("w_samples_scv", scv=scv))
        return st, x, w
    if fam == "failure":
        c = _num(spec, "c", 1e-9, 1e9)
        p = _num(spec, "p", 1e-6, 0.95)
        r = _num(spec, "r", 1e-4, 1.0)
        mm, scv = failure_moments(p, r)
        st = {"family": "failure", "mean": c * mm, "p": p, "r": r, "scv": float(scv), "c": c}
        e = r / (r + p)
        R = TRAIN["failure"]
        if not R["r"][0] <= r <= R["r"][1]:
            w.append(msg("w_fail_r", r=r, lo=R["r"][0], hi=R["r"][1]))
        if e < R["e"][0]:
            w.append(msg("w_fail_e_low", e=e, lo=R["e"][0]))
        if e > R["e"][1] and p > 0:
            w.append(msg("w_fail_e_high", e=e, hi=R["e"][1]))
        return st, None, w
    m = _num(spec, "mean", 1e-9, 1e9)
    if fam == "exponential":
        st = {"family": "exponential", "mean": m, "scv": 1.0}
    elif fam == "deterministic":
        st = {"family": "deterministic", "mean": m, "scv": 0.0}
    elif fam in ("gamma", "lognormal", "weibull", "near_det"):
        scv = _num(spec, "scv", 1e-4, 50.0)
        if fam == "weibull":
            if not 0.005 <= scv <= 20:
                raise InputError("weibull_scv")
            st = {"family": "weibull", "mean": m, "scv": scv, "shape": _weibull_shape_for_scv(scv)}
        else:
            st = {"family": "gamma" if fam == "near_det" else fam, "mean": m, "scv": scv}
        lo, hi = TRAIN["scv"]["gamma" if fam == "near_det" else fam]
        if not lo <= scv <= hi:
            w.append(msg("w_scv", fam="gamma" if fam == "near_det" else fam, scv=scv, lo=lo, hi=hi))
    elif fam == "erlang":
        k = _num(spec, "k", 1, 200, integer=True)
        st = {"family": "erlang", "mean": m, "k": k, "scv": 1 / k}
        lo, hi = TRAIN["erlang_k"]
        if not lo <= k <= hi:
            w.append(msg("w_erlang", k=k, lo=lo, hi=hi))
    elif fam == "bimodal":
        wt = _num(spec, "w", 0.001, 0.999)
        ratio = _num(spec, "ratio", 1.0001, 100.0)
        scv_c = _num(spec, "scv_c", 1e-4, 1.0)
        m1 = 1.0 / (1 - wt + wt * ratio)
        mu, ws = np.array([m1, m1 * ratio]), np.array([1 - wt, wt])
        st = {"family": "bimodal", "mean": m, "w": wt, "ratio": ratio, "scv_c": scv_c,
              "scv": float(np.sum(ws * mu ** 2 * (1 + scv_c)) - 1.0)}
        for key, val in (("w", wt), ("ratio", ratio), ("scv_c", scv_c)):
            lo, hi = TRAIN["bimodal"][key]
            if not lo <= val <= hi:
                w.append(msg("w_bimodal", key=key, v=val, lo=lo, hi=hi))
    elif fam == "uniform":
        scv = _num(spec, "scv", 1e-6, 0.3333)
        st = {"family": "uniform", "mean": m, "scv": scv}
        w.append(msg("w_uniform"))
        lo, hi = TRAIN["uniform_scv"]
        if not lo <= scv <= hi:
            w.append(msg("w_uniform_scv", scv=scv, lo=lo, hi=hi))
    else:
        raise InputError("unknown_family", fam=str(fam)[:40])
    return st, None, w


def _key(st):
    return json.dumps({k: v for k, v in st.items() if k not in ("mean", "c", "n")}, sort_keys=True)


@lru_cache(maxsize=8192)
def _quantiles_cached(key: str, pos: int):
    st = json.loads(key)
    st["mean"] = 1.0
    if st["family"] == "deterministic":
        return np.ones(N_QUANTILES)
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    # one stream per (parameters, position): as in training, identical stations get independent sampling noise,
    # which averages out across the line (a shared sample made the estimate 4-7 times noisier on homogeneous lines)
    rng = np.random.default_rng(np.random.SeedSequence([QSEED, seed, pos]))
    return np.quantile(sample(st, N_SAMPLES_Q, rng) / st["mean"], Q_LEVELS)


def station_quantiles(st, x=None, pos=0):
    """16 quantiles of T / E[T] as in sim/famiglie.quantile_features (sampled, 100,000 draws; exact for samples)."""
    if x is not None:
        return np.quantile(x / x.mean(), Q_LEVELS)
    return _quantiles_cached(_key(st), pos).copy()


def line_tokens(qs, means, scvs, buf, W, bbs):
    """Station tokens (FEAT_ST) and global token (FEAT_GL) exactly as model/collect_v3.py.
    qs (K, 16) quantiles of x/E[x]; means (K,); scvs (K,); buf (K,) downstream buffers, buf[K-1] ignored
    (b = waiting places for BAS/CONWIP+BAS, N = capacity for BBS, -1 = unlimited); W cards (0 = no CONWIP)."""
    K = len(means)
    means = np.asarray(means, float)
    t_b = means.max()
    t_rel = means / t_b
    b = np.asarray(buf, float).copy()
    b[-1] = UNLIMITED
    bd = b
    bu = np.concatenate([[UNLIMITED], b[:-1]])
    pos = np.arange(K)
    tok = np.column_stack([np.log1p(np.asarray(qs, float)), t_rel, np.log1p(scvs), np.log1p(np.clip(bu, 0, None)), bu < 0,
                           np.log1p(np.clip(bd, 0, None)), bd < 0, pos / (K - 1), pos == 0, pos == K - 1]).astype(np.float32)
    W0 = float(t_rel.sum())                       # = sum(mean) / t_b
    conw = W > 0
    logW = math.log(max(W, 1)) if conw else 0.0
    any_finite = bool((b[:-1] >= 0).any())
    g = np.array([logW, W / K, W / W0, float(conw), math.log(K), W0 / K, float(any_finite), float(bbs)], np.float32)
    return tok, g, t_b, W0


class Ensemble:
    def __init__(self, paths=CKPTS, threads=4):
        torch.set_num_threads(threads)
        self.models, self.norms = [], []
        for p in paths:
            ck = torch.load(p, map_location="cpu", weights_only=True)
            A, nm = ck["args"], ck["norm"]
            assert A["pos"] == "alibi" and A["model"] == "transformer"
            mu, sd, gmu, gsd = (np.asarray(nm[k], np.float32) for k in ("tok_mu", "tok_sd", "g_mu", "g_sd"))
            assert len(mu) == 25 and len(gmu) == 8, "expected the feature set of the final model (25 station, 8 global)"
            m = LineTransformer(len(mu), len(gmu), A["pos"], A["d"], A["heads"], A["layers"], 0.0, attn=True)
            m.load_state_dict(ck["state"])
            m.eval()
            self.models.append(m)
            self.norms.append((mu, sd, gmu, gsd))
        self.n_params = sum(p.numel() for p in self.models[0].parameters())

    @torch.no_grad()
    def predict_batch(self, toks, gs):
        """toks: list of (K_i, 25) arrays, gs: (B, 8). Returns (n_models, B) predictions of TH / r_b (fp32, CPU)."""
        B = len(toks)
        L = max(len(t) for t in toks)
        out = []
        for m, (mu, sd, gmu, gsd) in zip(self.models, self.norms):
            xs = np.zeros((B, L, len(mu)), np.float32)
            ms = np.zeros((B, L), bool)
            for j, t in enumerate(toks):
                xs[j, :len(t)] = (t - mu) / sd
                ms[j, :len(t)] = True
            xg = (np.asarray(gs, np.float32) - gmu) / gsd
            out.append(m(torch.as_tensor(xs), torch.as_tensor(ms), torch.as_tensor(xg)).float().numpy())
        return np.stack(out)


# ----------------------------------------------------------------------------------------- line parsing
MODES = ("bas", "bbs", "conwip", "conwip_bas")


def parse_line(req: dict):
    """Validate a line request. Returns a dict with stations, samples, buf, W, mode and the warnings."""
    if not isinstance(req, dict):
        raise InputError("request_object")
    mode = req.get("mode")
    if mode not in MODES:
        raise InputError("mode_invalid", modes=", ".join(MODES))
    stations = req.get("stations")
    if not isinstance(stations, list) or not 2 <= len(stations) <= K_MAX:
        raise InputError("stations_count", kmax=K_MAX)
    K = len(stations)
    warns, sts, xs, per_msg = [], [], [], {}
    n_tot = 0
    for i, s in enumerate(stations):
        try:
            st, x, w = parse_station(s)
        except InputError as e:
            raise InputError("station_error", station=i + 1, detail=e.msg)
        if x is not None:
            n_tot += len(x)
            if n_tot > MAX_SAMPLES_TOTAL:
                raise InputError("samples_total", max=MAX_SAMPLES_TOTAL)
        sts.append(st)
        xs.append(x)
        for m in w:
            per_msg.setdefault(json.dumps(m, sort_keys=True), []).append(i + 1)
    for mk, ii in per_msg.items():                # one line per message, with the stations it concerns
        m = json.loads(mk)
        warns.append(msg("at_station", station=ii[0], detail=m) if len(ii) == 1 else
                     msg("at_stations", stations=ii, n=len(ii), detail=m))
    W = 0
    if mode in ("conwip", "conwip_bas"):
        W = _num(req, "W", 1, W_MAX, integer=True)
    if mode == "conwip":
        buf = np.full(K, UNLIMITED, np.int64)
    else:
        b = req.get("buffers")
        if not isinstance(b, list) or len(b) != K - 1:
            raise InputError("buffers_count", n=K - 1)
        lo = 1 if mode == "bbs" else 0
        try:
            bb = [_num({"b": v}, "b", lo, BUF_MAX, integer=True) for v in b]
        except InputError as e:
            raise InputError("buffers_error", detail=e.msg)
        buf = np.array(bb + [UNLIMITED], np.int64)
        # general lines (reliable stations, no BBS) were trained with buffers of 0-10 places, the others with 0-40
        general = mode != "bbs" and not any(s["family"] == "failure" for s in sts)
        lo_t, hi_t = TRAIN["bbs_N"] if mode == "bbs" else ((0, 10) if general else TRAIN["bas_b"])
        out = [i + 1 for i, v in enumerate(bb) if not lo_t <= v <= hi_t]
        if out:
            warns.append(msg("w_buffer_one" if len(out) == 1 else "w_buffer_many", stations=out, lo=lo_t, hi=hi_t))
    means = np.array([s["mean"] for s in sts])
    t_rel = means / means.max()
    kmax = 40 if (mode != "bbs" and not any(s["family"] == "failure" for s in sts)) else TRAIN["K"][1]
    if K > kmax:                                  # general lines were trained up to 40 stations, the others up to 60
        warns.insert(0, msg("w_K", K=K, kmax=kmax))
    low = [i + 1 for i, t in enumerate(t_rel) if t < TRAIN["t_rel_min"] - 1e-9]
    if low:
        warns.append(msg("w_lowmean_one" if len(low) == 1 else "w_lowmean_many", stations=low))
    W0 = float(t_rel.sum())
    if W > 0:
        r = W / W0
        lo, hi = TRAIN["W_over_W0"]
        if (r < lo and W > 1) or r > hi:
            warns.append(msg("w_W", r=r, lo=lo, hi=hi, W0=W0))
    return dict(K=K, mode=mode, W=W, buf=buf, stations=sts, samples=xs, warnings=[msg_text(m) for m in warns],
                warnings_msg=warns, W0=W0)


def build(line):
    qs = np.array([station_quantiles(s, x, i) for i, (s, x) in enumerate(zip(line["stations"], line["samples"]))])
    means = np.array([s["mean"] for s in line["stations"]])
    scvs = np.array([s["scv"] for s in line["stations"]])
    tok, g, t_b, W0 = line_tokens(qs, means, scvs, line["buf"], line["W"], line["mode"] == "bbs")
    return tok, g, t_b, W0, qs


def bounds(means, W):
    """Upper bounds on TH / r_b: bottleneck (1) and, with CONWIP, the best case W / W0 (Hopp-Spearman)."""
    W0 = means.sum() / means.max()
    return 1.0 if W == 0 else min(1.0, W / W0)
