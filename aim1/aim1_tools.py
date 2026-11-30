"""Aim 1 analysis functions (steps 11-18 of the manual).

Builds on the cached-shadow repo (src/prep.py, src/signature.py) and on
h3_recovery.py (the seven models, the random-intercept likelihood and the H3
statistic). Every function takes and returns plain pandas / numpy objects so
each step can be checked on its own.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                     # h3_recovery.py
sys.path.insert(0, os.path.dirname(HERE))    # repo root, for src/
import h3_recovery as H                                   # noqa: E402
from src.prep import load_from_config, match_table        # noqa: E402
from src.signature import _design, fe_ols                 # noqa: E402

MODELS = list(H.MODELS)                      # the seven models of H3 (fixed before H4 is added)
PC = "prediction_cache"


def _pc_decreasing():
    """H4 (exploratory): prediction cache with a decreasing learning rate,
    H <- H + (L - H) / (n0 + k), k = matches played so far (repo: prediction_cache_avg)."""
    def init(th, ctx):
        return {"p": np.full(ctx["n"], th[3]), "H": ctx["ET"].astype(float).copy(), "k": 0}

    def logit(th, st, ctx):
        return th[0] * H._dU(st["p"], st["H"], ctx) + th[1]

    def update(th, st, ob, ctx):
        k = st["k"] + 1
        return {"p": st["p"] + th[2] * (ob["o"] - st["p"]), "H": st["H"] + (ob["L"] - st["H"]) / (th[4] + k), "k": k}
    return init, logit, update


EXPLORATORY = ["prediction_cache_avg"]
H.MODELS["prediction_cache_avg"] = (_pc_decreasing(), [(0, 10), (-10, 10), (0, 1), (.01, .99), (0.5, 200)])
H.GEN["prediction_cache_avg"] = [1.085, -0.442, 0.161, 0.399, 15.0]
H.NEUTRAL["prediction_cache_avg"] = [0.5, 0.0, 0.3, 0.5, 5.0]
START_RANGES = {                             # where random starting values are drawn
    "planner": [(0.2, 3), (-2, 2), (0.05, 0.6), (0.2, 0.8)],
    "prediction_cache": [(0.2, 3), (-2, 2), (0.05, 0.6), (0.2, 0.8), (0.01, 0.3)],
    "value_cache": [(-2, 2), (0.01, 0.5), (0.0, 1.0)],
    "value_plus": [(0.2, 3), (-2, 2), (0.05, 0.6), (0.2, 0.8), (0.0, 0.1)],
    "fkr_norm": [(-2, 2), (-3, 3), (0.01, 0.5)],
    "fkr_rawT": [(-2, 2), (-3, 3), (0.01, 0.5)],
    "aspiration": [(-2, 2), (-3, 3), (0.01, 0.5), (0.0, 1.0)],
    "prediction_cache_avg": [(0.2, 3), (-2, 2), (0.05, 0.6), (0.2, 0.8), (1.0, 60.0)],
}


# ------------------------------------------------------------ step 11
def combine_papers(config_list: str) -> pd.DataFrame:
    """config_list: JSON file with a list of src.prep configs (path, colmap,
    constants, treatment_params, coop_values, sheet) plus
      "paper"     the paper code used everywhere else (inclusion table, --exclude-papers)
      "split_by"  optional: a column of the raw file; each value is loaded separately
                  (paper code = "<paper>_<value>", or the value if "paper" is absent)
      "keep"      optional: {column: [values]} rows to keep before loading
    Several entries may point at the same file, e.g. one per treatment when T, S, P
    differ across treatments but are not columns of the file.
    Session, subject and treatment ids are prefixed with the paper code."""
    import tempfile
    from src.prep import read_any
    frames = []
    for cfg in json.load(open(config_list)):
        cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
        paper, split_by, keep = cfg.pop("paper", None), cfg.pop("split_by", None), cfg.pop("keep", None)
        raw = read_any(cfg.pop("path"), cfg.pop("sheet", None))
        for col, vals in (keep or {}).items():
            raw = raw[raw[col].astype(str).isin([str(v) for v in vals])]
        if split_by:
            parts = [(f"{paper}_{v}" if paper else str(v), g) for v, g in raw.groupby(split_by)]
        else:
            parts = [(paper, raw)]
        for name, part in parts:
            with tempfile.TemporaryDirectory() as tmp:
                f = os.path.join(tmp, "part.csv")
                part.to_csv(f, index=False)
                df = load_from_config(dict(cfg, path=f))
            df["session"] = name + "_" + df["session"].astype(str)
            df["subject"] = name + "_" + df["subject"].astype(str)
            df["treatment"] = name + "_" + df["treatment"].astype(str)
            df["paper"] = name
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------ steps 12-13
def build_matches(rounds: pd.DataFrame) -> pd.DataFrame:
    """One row per subject x match (repo match_table) plus
    V   total normalized payoff (mutual C = 1, mutual D = 0) = repo 'pay'
    Vr  total raw payoff / T     (FKR raw-points version)
    drd delta - delta_RD          (FKR baseline)"""
    r = rounds.copy()
    c, o = r["coop"] == 1, r["partner_coop"] == 1
    raw = np.select([c & o, c & ~o, ~c & o], [r["R"], r["S"], r["T"]], default=r["P"])
    r["pay_raw_T"] = raw / r["T"]
    m = match_table(r).rename(columns={"pay": "V"})
    extra = (r.groupby(["subject", "match"])
               .agg(Vr=("pay_raw_T", "sum"), paper=("paper", "first"), n_rounds=("round", "size"))
               .reset_index())
    m = m.merge(extra, on=["subject", "match"], how="left", validate="one_to_one")
    m["drd"] = m["delta"] - (m["g"] + m["l"]) / (1 + m["g"] + m["l"])
    return m


def assign_sequences(m: pd.DataFrame):
    """Cluster id = realized length sequence. Sessions whose (match -> L)
    vectors are equal, or one is the start of the other, share a sequence.
    Returns (m with seq_id, table of sessions, rows where subjects of one session
    disagree on a match's length)."""
    per = m.groupby(["session", "match"])["L"].agg(["nunique", "first"]).reset_index()
    disagree = per[per["nunique"] > 1]
    vecs = per.sort_values(["session", "match"]).groupby("session")["first"].apply(tuple)
    order = sorted(vecs.index, key=lambda s: -len(vecs[s]))
    heads, seq_of = [], {}
    for s in order:
        v = vecs[s]
        for k, h in enumerate(heads):
            if h[:len(v)] == v:
                seq_of[s] = k
                break
        else:
            seq_of[s] = len(heads)
            heads.append(v)
    out = m.copy()
    out["seq_id"] = out["session"].map(seq_of)
    table = pd.DataFrame({"session": list(vecs.index), "seq_id": [seq_of[s] for s in vecs.index],
                          "n_matches": [len(v) for v in vecs]})
    return out, table, disagree


def quality_report(rounds: pd.DataFrame, m: pd.DataFrame) -> dict:
    """Tables to compare with DBF (2018) Table 3 and with the original papers."""
    first = m.copy()
    by_t = (first.groupby(["paper", "treatment"])
                 .agg(delta=("delta", "first"), g=("g", "first"), l=("l", "first"),
                      sessions=("session", "nunique"), subjects=("subject", "nunique"),
                      first_round_choices=("c1", "size"), coop_first_round=("c1", "mean"),
                      mean_L=("L", "mean"), ET=("ET", "first"))
                 .reset_index())
    per_session = (m.groupby("session").agg(paper=("paper", "first"), subjects=("subject", "nunique"),
                                            matches=("match", "nunique")).reset_index())
    rr = rounds.sort_values(["subject", "match", "round"])
    gaps = rr.groupby(["subject", "match"])["round"].apply(lambda s: not np.array_equal(s.values, np.arange(1, len(s) + 1)))
    mgaps = m.sort_values(["subject", "match"]).groupby("subject")["match"].apply(lambda s: bool((np.diff(s.values) != 1).any()))
    flags = pd.DataFrame({
        "check": ["matches whose rounds are not 1..L", "subjects with gaps in match numbers",
                  "first-round choices", "subjects", "sessions"],
        "value": [int(gaps.sum()), int(mgaps.sum()), len(m), m["subject"].nunique(), m["session"].nunique()]})
    return {"by_treatment": by_t, "per_session": per_session, "flags": flags}


# ------------------------------------------------------------ step 14
def h1_estimate(m: pd.DataFrame, cluster: str = "seq_id") -> pd.DataFrame:
    """H1 (pooled) and H2 (split by own previous first move) in the subset where
    the previous partner never cooperated. Slopes in percentage points per extra
    round; CR1 SEs clustered by `cluster`; 95% CI from t with G - 1 df."""
    x = _design(m)
    strict = x[x["o_any_prev"] == 0]
    rows = []
    for label, sub, xs in [("H1: pooled", strict, ["Lrel_prev", "c1_prev", "log_match"]),
                           ("H2: own previous first move C", strict[strict["c1_prev"] == 1], ["Lrel_prev", "log_match"]),
                           ("H2: own previous first move D", strict[strict["c1_prev"] == 0], ["Lrel_prev", "log_match"])]:
        b, se = fe_ols(sub, xs=xs, cluster=cluster)
        G = sub[cluster].nunique()
        t = stats.t.ppf(0.975, G - 1)
        rows.append({"estimate": label, "n": len(sub), "subjects": sub["subject"].nunique(), "clusters": G,
                     "slope_pp": 100 * b["Lrel_prev"], "se_pp": 100 * se["Lrel_prev"],
                     "ci_low_pp": 100 * (b["Lrel_prev"] - t * se["Lrel_prev"]),
                     "ci_high_pp": 100 * (b["Lrel_prev"] + t * se["Lrel_prev"])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ step 15
def to_model_arrays(m: pd.DataFrame, per_subject=("seq_id", "treatment", "paper", "session")) -> dict:
    """(subjects x matches) arrays in the format h3_recovery.Lik expects.
    Rows follow m sorted by subject and match (row_order maps them back)."""
    ms = m.sort_values(["subject", "match"]).reset_index(drop=True)
    groups = list(ms.groupby("subject", sort=True))
    N, M = len(groups), max(len(g) for _, g in groups)
    d = {k: np.zeros((N, M)) for k in ["c1", "o1", "oany", "L", "V", "Vr", "mask"]}
    per = {k: [] for k in ["ET", "g", "l", "drd", "subject", *per_subject]}
    order = []
    for i, (sid, g) in enumerate(groups):
        n = len(g)
        for k, col in [("c1", "c1"), ("o1", "o1"), ("oany", "o_any"), ("L", "L"), ("V", "V"), ("Vr", "Vr")]:
            d[k][i, :n] = g[col].to_numpy(dtype=float)
        d["L"][i, n:] = 1.0
        d["mask"][i, :n] = 1.0
        for k in per:
            per[k].append(sid if k == "subject" else g[k].iloc[0])
        order.extend(g.index.tolist())
    d.update({k: np.asarray(v) for k, v in per.items()})
    d["n"], d["row_order"] = N, np.asarray(order)
    return d


def subset(d: dict, keep) -> dict:
    """Arrays for a subset of subjects (boolean mask or indices)."""
    keep = np.asarray(keep)
    idx = np.flatnonzero(keep) if keep.dtype == bool else keep
    out = {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (d["n"],) else v) for k, v in d.items()}
    out["n"] = len(idx)
    out.pop("row_order", None)
    return out


def fit_model(model: str, d: dict, n_starts: int = 10, Q: int = 40, seed: int = 0,
              pooled: bool = False, x0_list=None) -> dict:
    """Maximum likelihood with a subject random intercept (pooled=True fixes it
    at 0). Starts: the CBB/FKR values, a neutral start, then random starts in
    START_RANGES. Reports how many starts reached the best value."""
    lik = H.Lik(model, d, Q=1 if pooled else Q)
    bounds = H.MODELS[model][1] + [(0.0, 0.0) if pooled else (0.0, 5.0)]
    rng = np.random.default_rng(seed)
    s0 = 0.0 if pooled else 0.8
    starts = list(x0_list) if x0_list is not None else [list(H.GEN[model]) + [s0], list(H.NEUTRAL[model]) + [s0]]
    while len(starts) < n_starts:
        starts.append([rng.uniform(lo, hi) for lo, hi in START_RANGES[model]] +
                      [0.0 if pooled else rng.uniform(0.2, 2.0)])
    runs = []
    for x0 in starts:
        r = minimize(lik, np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds]), jac=True,
                     method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000})
        runs.append(r)
    best = min(runs, key=lambda r: r.fun)
    k = len(H.MODELS[model][1]) + (0 if pooled else 1)
    return {"model": model, "pooled": pooled, "Q": 1 if pooled else Q, "x": [float(v) for v in best.x],
            "nll": float(best.fun), "k": k, "n_obs": lik.n_obs, "bic": float(2 * best.fun + k * np.log(lik.n_obs)),
            "success": bool(best.success), "max_abs_grad": float(np.max(np.abs(best.jac))),
            "starts": len(runs), "starts_within_0.01": int(sum(abs(r.fun - best.fun) < 0.01 for r in runs)),
            "all_start_nll": [float(r.fun) for r in runs]}


def subject_ll(fit: dict, d: dict) -> np.ndarray:
    """Per-subject marginal log-likelihood at the fitted parameters."""
    return H.Lik(fit["model"], d, Q=fit["Q"]).subject_ll(fit["x"])


# ------------------------------------------------------------ step 16
def h3_decision(fits: dict, d: dict, cluster: str = "seq_id", crit: float = 1.645):
    """z_j = ((BIC_j - BIC_PC) / 2) / SE_j for every competitor j; SE_j from
    the cluster sums of the per-subject log-likelihood differences.
    Support if all z_j > crit; against if any z_j < -crit; else inconclusive."""
    pc = dict(fits[PC], Li=subject_ll(fits[PC], d))
    rows = []
    for name, f in fits.items():
        if name == PC:
            continue
        z, G = H.zstat(pc, dict(f, Li=subject_ll(f, d)), d[cluster])
        rows.append({"competitor": name, "dBIC": f["bic"] - pc["bic"], "z": z, "clusters": G,
                     "passes": z > crit, "competitor_better": z < -crit})
    t = pd.DataFrame(rows)
    verdict = "support" if t["passes"].all() else ("against" if t["competitor_better"].any() else "inconclusive")
    return t, verdict


# ------------------------------------------------------------ step 17
def cv_leave_one_cluster(d: dict, fits: dict, cluster: str = "seq_id", max_folds=None) -> pd.DataFrame:
    """Leave one cluster out: refit every model without it (warm start from the
    full-data fit) and score the held-out subjects. Returns held-out
    log-likelihood per fold and model."""
    rows = []
    clusters = np.unique(d[cluster])[:max_folds]
    for c in clusters:
        train, test = subset(d, d[cluster] != c), subset(d, d[cluster] == c)
        for name, f in fits.items():
            ft = fit_model(name, train, Q=f["Q"], pooled=f["pooled"], x0_list=[f["x"]], n_starts=1)
            rows.append({"fold": c, "model": name, "heldout_ll": float(subject_ll(ft, test).sum())})
    return pd.DataFrame(rows)


def cv_summary(cv: pd.DataFrame) -> pd.DataFrame:
    """Prediction cache minus each competitor: summed held-out log-likelihood
    difference, its SE across folds, and folds won."""
    w = cv.pivot(index="fold", columns="model", values="heldout_ll")
    rows = []
    for name in w.columns:
        if name == PC:
            continue
        diff = w[PC] - w[name]
        rows.append({"competitor": name, "sum_diff": diff.sum(), "se": np.sqrt(len(diff)) * diff.std(ddof=1),
                     "folds_PC_better": int((diff > 0).sum()), "folds": len(diff)})
    return pd.DataFrame(rows)


def h3_without_each(d: dict, fits: dict, key: str = "paper", cluster: str = "seq_id") -> pd.DataFrame:
    """Refit all models leaving out one paper (or treatment) at a time and redo H3."""
    rows = []
    for p in np.unique(d[key]):
        dd = subset(d, d[key] != p)
        f2 = {name: fit_model(name, dd, Q=f["Q"], pooled=f["pooled"], x0_list=[f["x"]], n_starts=1)
              for name, f in fits.items()}
        t, verdict = h3_decision(f2, dd, cluster)
        rows.append({"left_out": p, "verdict": verdict, "min_z": t["z"].min(),
                     "weakest": t.loc[t["z"].idxmin(), "competitor"]})
    return pd.DataFrame(rows)


def fitted_params_json(fits: dict, path: str) -> None:
    """Fitted values in the format h3_recovery.py --params-json reads."""
    json.dump({name: {"theta": f["x"][:-1], "sigma": f["x"][-1]} for name, f in fits.items()},
              open(path, "w"), indent=1)


# ------------------------------------------------------------ simulation (mock data, step 18)
def table3_design(rng, share="session", exclude=()):
    """Sessions of DBF (2018) Table 3 (delta > 0, without DF2011) with freshly
    drawn length sequences. Raw payoffs stylized: T = 50, P = 25."""
    design, sess_id = [], 0
    for paper, n_sess, n_subj, delta, g, l, M in H.ROWS:
        if paper in exclude:
            continue
        n = max(2, int(round(n_subj / n_sess)))
        n -= n % 2
        R = (H.T_RAW + g * H.P_RAW) / (1 + g)
        S = H.P_RAW - l * (R - H.P_RAW)
        row_L = rng.geometric(1 - delta, size=M).astype(float)
        for _ in range(n_sess):
            L = row_L if share == "row" else rng.geometric(1 - delta, size=M).astype(float)
            design.append({"paper": paper, "session": f"{paper}_s{sess_id}",
                           "treatment": f"{paper}_d{delta}_g{g}_l{l}", "n": n, "delta": delta,
                           "R": R, "T": H.T_RAW, "S": S, "P": H.P_RAW, "L": L})
            sess_id += 1
    return design


def design_from_matches(m: pd.DataFrame) -> list:
    """The real design: every session with its size, payoffs and realized lengths."""
    design = []
    for s, g in m.groupby("session", sort=False):
        per_match = g.groupby("match")["L"].first().sort_index()
        r0 = g.iloc[0]
        design.append({"paper": r0["paper"], "session": s, "treatment": r0["treatment"],
                       "n": g["subject"].nunique(), "delta": r0["delta"], "R": r0["R"], "T": r0["T"],
                       "S": r0["S"], "P": r0["P"], "L": per_match.to_numpy(dtype=float)})
    return design


def simulate_rounds(gen: str, theta, sigma: float, rng, design: list) -> pd.DataFrame:
    """Round-level data in the repo schema (+ paper). Round 1 from model `gen`
    with a subject random intercept; later rounds semi-grim for both partners;
    random re-matching every match (an odd session gets one extra simulated
    subject whose rows are dropped)."""
    init, logit, update = H.MODELS[gen][0]
    frames, subj0 = [], 0
    for s in design:
        n_real = int(s["n"])
        n = n_real + (n_real % 2)
        R, T, S, P = s["R"], s["T"], s["S"], s["P"]
        g, l = (T - R) / (R - P), (P - S) / (R - P)
        delta = s["delta"]
        ctx = {"n": n, "ET": np.full(n, 1 / (1 - delta)), "g": np.full(n, g), "l": np.full(n, l),
               "drd": np.full(n, delta - (g + l) / (1 + g + l))}
        b = rng.normal(0, sigma, n)
        st = init(theta, ctx)
        recs = []
        for mi, Lm in enumerate(s["L"]):
            c = (rng.random(n) < H.sigmoid(logit(theta, st, ctx) + b)).astype(float)
            perm = rng.permutation(n)
            partner = np.empty(n, int)
            partner[perm[0::2]], partner[perm[1::2]] = perm[1::2], perm[0::2]
            own = c.copy()
            V, Vr = np.zeros(n), np.zeros(n)
            for t in range(int(Lm)):
                if t > 0:
                    oth = own[partner]
                    pc = np.where((own == 1) & (oth == 1), H.SG_CC, np.where(own != oth, H.SG_MIX, H.SG_DD))
                    own = (rng.random(n) < pc).astype(float)
                oth = own[partner]
                recs.append(np.column_stack([np.arange(n), np.full(n, mi + 1), np.full(n, t + 1), own, oth]))
                cc, cd, dc = (own == 1) & (oth == 1), (own == 1) & (oth == 0), (own == 0) & (oth == 1)
                V += np.select([cc, cd, dc], [1.0, -l, 1 + g], 0.0)
                Vr += np.select([cc, cd, dc], [R, S, T], P) / T
            st = update(theta, st, {"c": c, "o": c[partner], "L": np.full(n, float(Lm)), "V": V, "Vr": Vr}, ctx)
        df = pd.DataFrame(np.vstack(recs), columns=["subject", "match", "round", "coop", "partner_coop"])
        df = df[df["subject"] < n_real].astype({"subject": int, "match": int, "round": int,
                                                "coop": int, "partner_coop": int})
        df["subject"] = "u" + (df["subject"] + subj0).astype(str)
        for k in ["session", "treatment", "paper", "delta", "R", "T", "S", "P"]:
            df[k] = s[k]
        frames.append(df)
        subj0 += n_real
    cols = ["session", "subject", "treatment", "delta", "R", "T", "S", "P", "match", "round",
            "coop", "partner_coop", "paper"]
    return pd.concat(frames, ignore_index=True)[cols]


def ppc_simulated(fits: dict, m: pd.DataFrame, n_sims: int = 100, seed: int = 0) -> pd.DataFrame:
    """Simulated-prediction check (step 18): for each fitted model, simulate
    n_sims data sets on the real design (real sessions, sizes, payoffs and
    length sequences) and recompute H1 and H2. Returns one row per simulation."""
    design = design_from_matches(m)
    rows = []
    for k, (name, f) in enumerate(fits.items()):
        rng = np.random.default_rng([seed, k])
        for i in range(n_sims):
            r = simulate_rounds(name, f["x"][:-1], f["x"][-1], rng, design)
            mm, _, _ = assign_sequences(build_matches(r))
            est = h1_estimate(mm)
            rows += [{"model": name, "sim": i, "estimate": e, "slope_pp": s}
                     for e, s in zip(est["estimate"], est["slope_pp"])]
    return pd.DataFrame(rows)


def ppc_summary(sims: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """Median and 95% range of each model's simulated slopes, and where the
    observed slope falls (share of simulations below it)."""
    obs = dict(zip(observed["estimate"], observed["slope_pp"]))
    g = sims.groupby(["model", "estimate"])["slope_pp"]
    out = pd.DataFrame({"median": g.median(), "low_2.5": g.quantile(0.025), "high_97.5": g.quantile(0.975),
                        "share_below_observed": g.apply(lambda s: float(np.mean(s < obs[s.name[1]])))})
    out = out.reset_index()
    out["observed"] = out["estimate"].map(obs)
    return out
