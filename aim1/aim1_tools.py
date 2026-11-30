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
PARAM_NAMES = {                              # order of theta in h3_recovery.MODELS; sigma comes last
    "planner": ["beta", "b", "kappa", "p0"],
    "prediction_cache": ["beta", "b", "kappa", "p0", "eta"],
    "value_cache": ["a0", "lambda", "alpha"],
    "value_plus": ["beta", "b", "kappa", "p0", "lambda"],
    "fkr_norm": ["alpha", "beta", "lambda"],
    "fkr_rawT": ["alpha", "beta", "lambda"],
    "aspiration": ["alpha", "beta", "lambda", "A"],
    "prediction_cache_avg": ["beta", "b", "kappa", "p0", "n0"],
}
H1_XS = ["Lrel_prev", "c1_prev", "log_match"]


# ------------------------------------------------------------ registered constants
RULES_PATH = os.path.join(HERE, "registered_rules.json")


def load_rules(path: str | None = None) -> dict:
    """Constants copied from the OSF registration (aim1/registered_rules.json).
    Keys starting with "_" are comments."""
    with open(path or RULES_PATH, encoding="utf-8") as f:
        rules = json.load(f)
    rules = {k: v for k, v in rules.items() if not k.startswith("_")}
    if rules.get("convergence_mode") not in ("literal", "clarified"):
        raise ValueError('convergence_mode must be "literal" or "clarified"')
    return rules


def param_names(model: str) -> list:
    return PARAM_NAMES[model] + ["sigma"]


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


def assign_sequences(m: pd.DataFrame, session_only=()):
    """Cluster id = realized length sequence. Sessions whose (match -> L)
    vectors are equal, or one is the start of the other, share a sequence.
    Sessions listed in `session_only` (frozen list: cluster = session; registered
    Missing data rule 3) are each their own cluster.
    Returns (m with seq_id, table of sessions, rows where subjects of one session
    disagree on a match's length)."""
    session_only = {str(s) for s in session_only}
    per = m.groupby(["session", "match"])["L"].agg(["nunique", "first"]).reset_index()
    disagree = per[(per["nunique"] > 1) & ~per["session"].astype(str).isin(session_only)]
    vecs = per.sort_values(["session", "match"]).groupby("session")["first"].apply(tuple)
    order = sorted([s for s in vecs.index if str(s) not in session_only], key=lambda s: -len(vecs[s]))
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
    nxt = len(heads)
    for s in vecs.index:
        if str(s) in session_only:
            seq_of[s] = nxt
            nxt += 1
    out = m.copy()
    out["seq_id"] = out["session"].map(seq_of)
    table = pd.DataFrame({"session": list(vecs.index), "seq_id": [seq_of[s] for s in vecs.index],
                          "n_matches": [len(v) for v in vecs],
                          "cluster": ["session" if str(s) in session_only else "length sequence"
                                      for s in vecs.index]})
    return out, table, disagree


def apply_data_rules(rounds: pd.DataFrame, share_limit: float = 0.10, session_only=()):
    """Registered Missing data rule 2, applied before any match table is built:
    - a subject's match whose rounds are not 1..L is dropped for that subject;
    - a match whose length differs across the subjects of a session is dropped for
      every subject of the session (not checked for sessions clustered by session,
      whose pairs may have their own lengths);
    - a session is dropped whole when more than `share_limit` of its matches have
      either problem.
    Returns (rounds kept, one row per dropped session or match)."""
    session_only = {str(s) for s in session_only}
    r = rounds.copy()
    r["_s"] = r["session"].astype(str)
    per = (r.groupby(["_s", "subject", "match"])["round"]
             .agg(lambda s: bool(np.array_equal(np.sort(s.to_numpy()), np.arange(1, len(s) + 1))))
             .rename("rounds_ok").reset_index())
    lens = r.groupby(["_s", "subject", "match"])["round"].max().rename("L").reset_index()
    nlen = lens.groupby(["_s", "match"])["L"].nunique().rename("n_lengths").reset_index()
    nlen = nlen[~nlen["_s"].isin(session_only)]
    bad_sm = set(zip(nlen.loc[nlen["n_lengths"] > 1, "_s"], nlen.loc[nlen["n_lengths"] > 1, "match"]))
    bad_rounds = per[~per["rounds_ok"]]
    bad_ssm = set(zip(bad_rounds["_s"], bad_rounds["subject"], bad_rounds["match"]))
    problem_sm = bad_sm | {(s, mt) for s, _, mt in bad_ssm}
    n_matches = r.groupby("_s")["match"].nunique()
    share = {s: sum(1 for ss, _ in problem_sm if ss == s) / n for s, n in n_matches.items()}
    drop_sessions = {s for s, v in share.items() if v > share_limit}
    rows = [{"session": s, "subject": "all", "match": "all",
             "problem": f"{share[s]:.1%} of its matches have missing rounds or disagreeing lengths",
             "action": "session dropped"} for s in sorted(drop_sessions)]
    rows += [{"session": s, "subject": "all", "match": mt, "problem": "subjects disagree on the match length",
              "action": "match dropped for every subject"}
             for s, mt in sorted(bad_sm) if s not in drop_sessions]
    rows += [{"session": s, "subject": sub, "match": mt, "problem": "rounds are not 1..L",
              "action": "match dropped for this subject"}
             for s, sub, mt in sorted(bad_ssm, key=str) if s not in drop_sessions and (s, mt) not in bad_sm]
    keep = np.array([(s not in drop_sessions) and ((s, mt) not in bad_sm) and ((s, sub, mt) not in bad_ssm)
                     for s, sub, mt in zip(r["_s"], r["subject"], r["match"])], dtype=bool)
    problems = pd.DataFrame(rows, columns=["session", "subject", "match", "problem", "action"])
    return r.loc[keep].drop(columns="_s").reset_index(drop=True), problems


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
def _slope_row(label: str, sub: pd.DataFrame, xs: list, cluster: str) -> dict:
    """Slope of Lrel_prev (percentage points per extra round), CR1 SE clustered by
    `cluster`, 95% CI from a t distribution with G - 1 degrees of freedom."""
    b, se = fe_ols(sub, xs=xs, cluster=cluster)
    G = sub[cluster].nunique()
    t = stats.t.ppf(0.975, G - 1)
    return {"estimate": label, "n": len(sub), "subjects": sub["subject"].nunique(), "clusters": G,
            "slope_pp": 100 * b["Lrel_prev"], "se_pp": 100 * se["Lrel_prev"],
            "ci_low_pp": 100 * (b["Lrel_prev"] - t * se["Lrel_prev"]),
            "ci_high_pp": 100 * (b["Lrel_prev"] + t * se["Lrel_prev"])}


def h1_estimate(m: pd.DataFrame, cluster: str = "seq_id") -> pd.DataFrame:
    """H1 (pooled) and H2 (split by own previous first move) in the subset where
    the previous partner never cooperated in any round."""
    x = _design(m)
    strict = x[x["o_any_prev"] == 0]
    specs = [("H1: pooled", strict, H1_XS),
             ("H2: own previous first move C", strict[strict["c1_prev"] == 1], ["Lrel_prev", "log_match"]),
             ("H2: own previous first move D", strict[strict["c1_prev"] == 0], ["Lrel_prev", "log_match"])]
    return pd.DataFrame([_slope_row(label, sub, xs, cluster) for label, sub, xs in specs])


def add_session_position(m: pd.DataFrame) -> pd.DataFrame:
    """Per subject (all subjects of a session play the same matches): matches
    remaining after this one, rounds played before it, and log(1 + each)."""
    m = m.sort_values(["subject", "match"]).copy()
    g = m.groupby("subject")
    m["remaining"] = g["match_index"].transform("max") - m["match_index"]      # 0 = last match
    m["rounds_before"] = g["L"].cumsum() - m["L"]
    m["log_remaining"] = np.log1p(m["remaining"])
    m["log_rounds_before"] = np.log1p(m["rounds_before"])
    return m


def h1_robustness(m: pd.DataFrame, cluster: str = "seq_id") -> pd.DataFrame:
    """The three registered H1 robustness checks (estimates only), same subset,
    model and clustering as H1: + log(1 + matches remaining in the session);
    + log(1 + rounds played before the match); without each session's last three
    matches."""
    x = _design(add_session_position(m))
    strict = x[x["o_any_prev"] == 0]
    specs = [("H1 + log(1 + matches remaining in the session)", strict, H1_XS + ["log_remaining"]),
             ("H1 + log(1 + rounds played before the match)", strict, H1_XS + ["log_rounds_before"]),
             ("H1 without each session's last three matches", strict[strict["remaining"] >= 3], H1_XS)]
    return pd.DataFrame([_slope_row(label, sub, xs, cluster) for label, sub, xs in specs])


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
            "success": bool(best.success), "grad": [float(v) for v in best.jac],
            "max_abs_grad": float(np.max(np.abs(best.jac))), "bounds": [list(b) for b in bounds],
            "method": "L-BFGS-B", "starts": len(runs),
            "starts_within_0.01": int(sum(abs(r.fun - best.fun) < 0.01 for r in runs)),
            "all_start_nll": [float(r.fun) for r in runs]}


def subject_ll(fit: dict, d: dict) -> np.ndarray:
    """Per-subject marginal log-likelihood at the fitted parameters."""
    return H.Lik(fit["model"], d, Q=fit["Q"]).subject_ll(fit["x"])


# ------------------------------------------------------------ convergence (registered procedure)
def convergence_checks(f: dict, rules: dict) -> dict:
    """The four registered checks for one fit: optimizer success, maximum absolute
    gradient below rules["max_abs_gradient"], at least rules["min_starts_at_best"]
    starts within rules["start_tolerance"] of the best negative log-likelihood,
    and no parameter at a bound.

    convergence_mode "literal" applies the registered text as written: the raw
    gradient is used and any parameter at a bound fails the check.
    convergence_mode "clarified" (only if that clarification was registered before
    the choice data were read): the gradient is the projected gradient (a component
    at an active bound that points out of the parameter space counts as zero), and a
    parameter at a bound is reported but does not fail the check."""
    x = np.asarray(f["x"], float)
    g = np.asarray(f["grad"], float)
    lo = np.array([b[0] for b in f["bounds"]], float)
    hi = np.array([b[1] for b in f["bounds"]], float)
    tol = float(rules["bound_tolerance"])
    fixed = (hi - lo) <= 0                                   # e.g. sigma fixed at 0 in pooled fits
    at_lo = (np.abs(x - lo) <= tol * np.maximum(1.0, np.abs(lo))) & ~fixed
    at_hi = (np.abs(hi - x) <= tol * np.maximum(1.0, np.abs(hi))) & ~fixed
    literal = rules["convergence_mode"] == "literal"
    used = g.copy()
    used[fixed] = 0.0
    if not literal:
        used[(at_lo & (g > 0)) | (at_hi & (g < 0))] = 0.0
    best = f["nll"]
    n_at = int(sum(abs(v - best) < rules["start_tolerance"] for v in f.get("all_start_nll", [best])))
    names = param_names(f["model"])
    res = {"optimizer_success": bool(f["success"]),
           "max_abs_gradient": float(np.max(np.abs(used))),
           "starts_at_best": n_at,
           "at_bound": [names[i] for i in np.flatnonzero(at_lo | at_hi)]}
    res["gradient_ok"] = res["max_abs_gradient"] < rules["max_abs_gradient"]
    res["starts_ok"] = n_at >= rules["min_starts_at_best"]
    res["bound_ok"] = (not res["at_bound"]) if literal else True
    res["passed"] = bool(res["optimizer_success"] and res["gradient_ok"] and res["starts_ok"] and res["bound_ok"])
    return res


def nelder_mead_from(f: dict, d: dict) -> dict:
    """Nelder-Mead (with the same bounds) from the best point of fit f."""
    lik = H.Lik(f["model"], d, Q=f["Q"])
    r = minimize(lambda th: lik(th)[0], np.asarray(f["x"], float), method="Nelder-Mead",
                 bounds=[tuple(b) for b in f["bounds"]],
                 options={"maxiter": 20000, "maxfev": 40000, "xatol": 1e-7, "fatol": 1e-9, "adaptive": True})
    nll, g = lik(r.x)
    out = dict(f)
    out.update({"x": [float(v) for v in r.x], "nll": float(nll),
                "bic": float(2 * nll + f["k"] * np.log(f["n_obs"])), "success": bool(r.success),
                "grad": [float(v) for v in g], "max_abs_grad": float(np.max(np.abs(g))),
                "method": "Nelder-Mead", "all_start_nll": list(f["all_start_nll"]) + [float(nll)]})
    out["starts_within_0.01"] = int(sum(abs(v - nll) < 0.01 for v in out["all_start_nll"]))
    return out


def fit_with_checks(model: str, d: dict, rules: dict, seed: int = 0, starts=None, nodes=None) -> dict:
    """Registered procedure (Assumption Violation/Model Non-Convergence): fit with the
    registered starts and nodes; if a check fails, refit with rules["escalation_starts"]
    starts and rules["escalation_nodes"] nodes; if it still fails, run Nelder-Mead from
    the best point; if it still fails, keep the best result and mark the model as not
    converged (every H3 comparison involving it is then inconclusive)."""
    starts = int(starts or rules["starts"])
    nodes = int(nodes or rules["quadrature_nodes"])
    f = fit_model(model, d, n_starts=starts, Q=nodes, seed=seed)
    chk = convergence_checks(f, rules)
    stage = f"{starts} starts, {nodes} nodes"
    history = [dict(stage=stage, **chk)]
    if not chk["passed"]:
        es, en = int(rules["escalation_starts"]), int(rules["escalation_nodes"])
        f = fit_model(model, d, n_starts=es, Q=en, seed=seed + 1000)
        chk = convergence_checks(f, rules)
        stage = f"{es} starts, {en} nodes"
        history.append(dict(stage=stage, **chk))
        if not chk["passed"]:
            fn = nelder_mead_from(f, d)
            chk_n = convergence_checks(fn, rules)
            history.append(dict(stage="Nelder-Mead from the best point", **chk_n))
            if chk_n["passed"] or fn["nll"] < f["nll"]:
                f, chk, stage = fn, chk_n, "Nelder-Mead from the best point"
    f["convergence"] = {"converged": bool(chk["passed"]), "mode": rules["convergence_mode"],
                        "final_stage": stage, "final": chk, "history": history}
    return f


def converged(f: dict) -> bool:
    """Fits without a convergence record (robustness refits) count as converged."""
    return bool(f.get("convergence", {}).get("converged", True))


# ------------------------------------------------------------ step 16
def h3_decision(fits: dict, d: dict, cluster: str = "seq_id", crit: float = 1.645):
    """z_j = ((BIC_j - BIC_PC) / 2) / SE_j for every competitor j; SE_j from
    the cluster sums of the per-subject log-likelihood differences.
    Support if all z_j > crit; against if any z_j < -crit; else inconclusive.
    A comparison involving a model marked as not converged is inconclusive: it can
    neither pass nor make the competitor significantly better."""
    pc = dict(fits[PC], Li=subject_ll(fits[PC], d))
    rows = []
    for name, f in fits.items():
        if name == PC:
            continue
        z, G = H.zstat(pc, dict(f, Li=subject_ll(f, d)), d[cluster])
        ok = converged(fits[PC]) and converged(f)
        rows.append({"competitor": name, "dBIC": f["bic"] - pc["bic"], "z": z, "clusters": G,
                     "both_converged": ok, "passes": bool(ok and z > crit),
                     "competitor_better": bool(ok and z < -crit)})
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


def h3_without_each(d: dict, fits: dict, key: str = "paper", cluster: str = "seq_id",
                    crit: float = 1.645) -> pd.DataFrame:
    """Refit all models leaving out one paper (or treatment) at a time and redo H3.
    One row per left-out paper and competitor, so that the registered direction rule
    can be checked for every competitor."""
    rows = []
    for p in np.unique(d[key]):
        dd = subset(d, d[key] != p)
        f2 = {}
        for name, f in fits.items():
            f2[name] = fit_model(name, dd, Q=f["Q"], pooled=f["pooled"], x0_list=[f["x"]], n_starts=1)
            if "convergence" in f:
                f2[name]["convergence"] = {"converged": converged(f)}
        t, verdict = h3_decision(f2, dd, cluster, crit)
        for _, r in t.iterrows():
            rows.append({"left_out": p, "competitor": r["competitor"], "dBIC": r["dBIC"], "z": r["z"],
                         "clusters": r["clusters"], "verdict_without_it": verdict})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ registered conclusion
ROBUST_FILES = {   # file written by `robust` -> check name in the registration
    "robust_treatment_clusters.csv": "1. clustering by treatment",
    "robust_more_nodes.csv": "2. 1.5 times as many quadrature nodes",
    "robust_leave_one_paper_out.csv": "3. leave one paper out",
    "robust_cv_summary.csv": "4. leave-one-sequence-out cross-validation",
    "robust_pooled.csv": "5. no random intercept",
}


def conclude(out_dir: str, rules: dict) -> dict:
    """Apply the registered inference criteria and direction rule to the outputs of
    h1, h3 and robust. Writes conclusion.json and robust_direction_checks.csv."""
    p = lambda f: os.path.join(out_dir, f)
    h3 = pd.read_csv(p("h3.csv"))
    meta = json.load(open(p("h3_meta.json"), encoding="utf-8"))
    h1 = pd.read_csv(p("h1_h2.csv")).set_index("estimate").loc["H1: pooled"]
    main_sign = {c: int(np.sign(v)) for c, v in zip(h3["competitor"], h3["dBIC"])}
    checks, missing = [], []
    for fname, label in ROBUST_FILES.items():
        if not os.path.exists(p(fname)):
            missing.append(fname)
            continue
        t = pd.read_csv(p(fname))
        col = "sum_diff" if fname == "robust_cv_summary.csv" else "dBIC"
        for _, r in t.iterrows():
            where = f" without {r['left_out']}" if "left_out" in t.columns else ""
            s = int(np.sign(r[col]))
            checks.append({"check": label + where, "competitor": r["competitor"], "statistic": col,
                           "value": float(r[col]), "main_sign": main_sign[r["competitor"]],
                           "same_direction": s == main_sign[r["competitor"]]})
    checks = pd.DataFrame(checks, columns=["check", "competitor", "statistic", "value", "main_sign",
                                           "same_direction"])
    checks.to_csv(p("robust_direction_checks.csv"), index=False)
    reversed_ = checks[~checks["same_direction"].astype(bool)]
    verdict = meta["verdict"]
    h1_below = bool(h1["ci_high_pp"] < 0)
    better = list(h3.loc[h3["competitor_better"].astype(bool), "competitor"])
    if verdict == "support" and not h1_below:
        conclusion = "support"
        text = "Among these seven models, the prediction cache is the most parsimonious account of the data."
    elif verdict == "support":
        conclusion = "inconclusive"
        text = ("H3 support, but the H1 CI lies entirely below zero: the advantage in the model comparison "
                "does not come from the diagnostic signature.")
    elif verdict == "against":
        conclusion = "against"
        text = "Competitor(s) fitting significantly better than the prediction cache: " + ", ".join(better) + "."
    else:
        conclusion = "inconclusive"
        text = "H3 inconclusive: all estimates are reported."
    if len(reversed_):
        conclusion = "inconclusive"
        text += (" Direction inconsistency in the robustness checks (" +
                 "; ".join(f"{a}: {b}" for a, b in zip(reversed_["check"], reversed_["competitor"])) +
                 "), so the overall conclusion is inconclusive.")
    exploratory = meta["n_sessions"] < rules["n_min_sessions"]
    if exploratory:
        text = (f"Exploratory (the confirmatory sample has {meta['n_sessions']} sessions, fewer than the "
                f"registered {rules['n_min_sessions']}). " + text)
    not_conv = meta.get("not_converged", [])
    if not_conv:
        text += " Not converged (comparisons inconclusive): " + ", ".join(not_conv) + "."
    out = {"conclusion": conclusion, "statement": text, "h3_verdict": verdict, "exploratory": exploratory,
           "h1_slope_pp": float(h1["slope_pp"]), "h1_ci_pp": [float(h1["ci_low_pp"]), float(h1["ci_high_pp"])],
           "h1_reference_slope_pp": rules["h1_reference_slope_pp"], "h1_ci_entirely_below_zero": h1_below,
           "competitors_significantly_better": better, "direction_reversals": int(len(reversed_)),
           "robustness_files_missing": missing, "complete": not missing,
           "n_sessions": meta["n_sessions"], "n_sequences": meta["n_sequences"],
           "convergence_mode": meta.get("convergence_mode"), "not_converged": not_conv}
    json.dump(out, open(p("conclusion.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    return out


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
