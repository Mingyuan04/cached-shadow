"""Checks that the code does what the OSF registration says, for the parts added
after registration (before any choice data were read):
Missing data rules 1-3, the H1 robustness checks, the convergence procedure,
inconclusive comparisons for non-converged models, the direction rule and the
registered conclusions.
Run from the repo root: python -m pytest -q aim1/tests/test_registered_rules.py"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import aim1_tools as A       # noqa: E402
import fkr_package as F      # noqa: E402
import h3_recovery as H      # noqa: E402

RULES = A.load_rules()


# ------------------------------------------------------------------ helpers
def _rounds(session, n_subj, lengths, rng, per_pair=False):
    rows = []
    for m, L in enumerate(lengths, start=1):
        for i in range(n_subj):
            Li = L if not per_pair else int(rng.integers(1, 6))
            for t in range(1, Li + 1):
                rows.append({"session": session, "subject": f"{session}_{i}", "treatment": "t", "delta": 0.75,
                             "R": 40.0, "T": 50.0, "S": 12.0, "P": 25.0, "match": m, "round": t,
                             "coop": int(rng.random() < .5), "partner_coop": int(rng.random() < .5),
                             "paper": "P"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Missing data rule 2
def test_data_rules_drop_matches_and_sessions():
    rng = np.random.default_rng(0)
    s1 = _rounds("s1", 4, rng.integers(3, 6, 20), rng)          # >= 3 rounds: a missing round 2 keeps L
    s2 = _rounds("s2", 4, rng.integers(2, 6, 10), rng)
    # s1: subject s1_0 misses round 2 of match 5 (1 problem match of 20 = 5%)
    s1 = s1[~((s1["subject"] == "s1_0") & (s1["match"] == 5) & (s1["round"] == 2))]
    # s2: s2_1 plays one extra round in match 3 (lengths disagree) and s2_2 misses
    # round 1 of match 7: 2 problem matches of 10 = 20% > 10%
    extra = s2[(s2["subject"] == "s2_1") & (s2["match"] == 3)].tail(1).copy()
    extra["round"] += 1
    s2 = pd.concat([s2, extra])
    s2 = s2[~((s2["subject"] == "s2_2") & (s2["match"] == 7) & (s2["round"] == 1))]
    kept, problems = A.apply_data_rules(pd.concat([s1, s2], ignore_index=True), 0.10)
    assert "s2" not in set(kept["session"])
    assert ((problems["session"] == "s2") & (problems["action"] == "session dropped")).sum() == 1
    k1 = kept[kept["session"] == "s1"]
    assert not ((k1["subject"] == "s1_0") & (k1["match"] == 5)).any()          # dropped for that subject
    assert ((k1["subject"] == "s1_1") & (k1["match"] == 5)).any()              # kept for the others
    assert k1["match"].nunique() == 20
    row = problems[problems["session"] == "s1"].iloc[0]
    assert row["action"] == "match dropped for this subject" and row["problem"] == "rounds are not 1..L"


def test_disagreeing_length_drops_match_for_everyone():
    rng = np.random.default_rng(1)
    s = _rounds("s", 4, rng.integers(2, 6, 30), rng)
    extra = s[(s["subject"] == "s_1") & (s["match"] == 4)].tail(1).copy()
    extra["round"] += 1
    kept, problems = A.apply_data_rules(pd.concat([s, extra], ignore_index=True), 0.10)   # 1/30 < 10%
    assert not (kept["match"] == 4).any() and kept["match"].nunique() == 29
    assert list(problems["action"]) == ["match dropped for every subject"]


def test_sessions_clustered_by_session_are_exempt_and_separate():
    rng = np.random.default_rng(2)
    pair = _rounds("pp", 4, [3] * 12, rng, per_pair=True)                    # lengths drawn per subject
    kept, problems = A.apply_data_rules(pair, 0.10, session_only={"pp"})
    assert len(kept) == len(pair) and problems.empty
    kept2, problems2 = A.apply_data_rules(pair, 0.10)                         # without rule 3: dropped
    assert kept2.empty and (problems2["action"] == "session dropped").any()
    # two sessions with the same lengths share a sequence, unless one is clustered by session
    a = _rounds("a", 2, [2, 3, 1, 4, 2], rng)
    b = _rounds("b", 2, [2, 3, 1, 4, 2], rng)
    m = A.build_matches(pd.concat([a, b], ignore_index=True))
    _, t1, _ = A.assign_sequences(m)
    assert t1["seq_id"].nunique() == 1
    _, t2, _ = A.assign_sequences(m, session_only={"b"})
    assert t2["seq_id"].nunique() == 2
    assert t2.set_index("session").loc["b", "cluster"] == "session"


# ------------------------------------------------------------------ H1 robustness
@pytest.fixture(scope="module")
def small_pc():
    rng = np.random.default_rng(5)
    r = A.simulate_rounds("prediction_cache", H.GEN["prediction_cache"], 1.0, rng, A.table3_design(rng)[:12])
    m = A.assign_sequences(A.build_matches(r))[0]
    return m


def test_h1_robustness_three_registered_checks(small_pc):
    rb = A.h1_robustness(small_pc)
    main = A.h1_estimate(small_pc).set_index("estimate").loc["H1: pooled"]
    assert list(rb["estimate"]) == ["H1 + log(1 + matches remaining in the session)",
                                    "H1 + log(1 + rounds played before the match)",
                                    "H1 without each session's last three matches"]
    assert rb["n"].iloc[0] == rb["n"].iloc[1] == main["n"]
    assert rb["n"].iloc[2] < main["n"]
    assert np.isfinite(rb[["slope_pp", "ci_low_pp", "ci_high_pp"]].to_numpy()).all()
    pos = A.add_session_position(small_pc)
    last = pos.sort_values("match_index").groupby("subject").tail(1)
    assert (last["remaining"] == 0).all()
    first = pos.sort_values("match_index").groupby("subject").head(1)
    assert (first["rounds_before"] == 0).all()


# ------------------------------------------------------------------ convergence
def _fake_fit(x_eta, g_eta, starts_nll):
    x = [1.0, -0.4, 0.2, 0.4, x_eta, 1.0]
    return {"model": "prediction_cache", "pooled": False, "x": x, "grad": [0.001, 0.001, 0.001, 0.001, g_eta, 0.001],
            "bounds": H.MODELS["prediction_cache"][1] + [(0.0, 5.0)], "success": True,
            "nll": min(starts_nll), "all_start_nll": starts_nll}


def test_convergence_checks_literal_and_clarified():
    lit = dict(RULES, convergence_mode="literal")
    cla = dict(RULES, convergence_mode="clarified")
    f = _fake_fit(0.0, 0.5, [100.0, 100.001, 100.004, 101.0])      # eta at 0, gradient points out of the space
    c1, c2 = A.convergence_checks(f, lit), A.convergence_checks(f, cla)
    assert c1["at_bound"] == ["eta"] and c2["at_bound"] == ["eta"]
    assert not c1["passed"] and not c1["bound_ok"] and not c1["gradient_ok"]
    assert c2["passed"] and c2["max_abs_gradient"] < 0.1
    g = _fake_fit(0.0, -0.5, [100.0, 100.001, 100.004])             # at 0 but the gradient points inward
    assert not A.convergence_checks(g, cla)["passed"]
    h = _fake_fit(0.05, 0.001, [100.0, 100.5, 101.0])               # interior, only one start at the best value
    ch = A.convergence_checks(h, lit)
    assert ch["at_bound"] == [] and ch["starts_at_best"] == 1 and not ch["passed"]


def test_fit_with_checks_escalates_and_records(small_pc):
    d = A.to_model_arrays(small_pc)
    rules = dict(RULES, starts=2, quadrature_nodes=7, min_starts_at_best=3,     # 2 starts cannot give 3
                 escalation_starts=3, escalation_nodes=9)
    f = A.fit_with_checks("planner", d, rules, seed=1)
    hist = f["convergence"]["history"]
    assert not hist[0]["passed"] and hist[0]["stage"] == "2 starts, 7 nodes"
    assert hist[1]["stage"] == "3 starts, 9 nodes"
    assert f["convergence"]["final_stage"] in {h["stage"] for h in hist}
    assert isinstance(f["convergence"]["converged"], bool)


def test_nonconverged_model_makes_its_comparison_inconclusive(small_pc):
    d = A.to_model_arrays(small_pc)
    fits = {name: A.fit_model(name, d, n_starts=1, Q=9) for name in ["prediction_cache", "planner", "fkr_norm"]}
    t, v = A.h3_decision(fits, d)
    fits["fkr_norm"]["convergence"] = {"converged": False}
    t2, v2 = A.h3_decision(fits, d)
    row = t2.set_index("competitor").loc["fkr_norm"]
    assert not row["passes"] and not row["competitor_better"] and not row["both_converged"]
    assert v2 != "support"
    fits["prediction_cache"]["convergence"] = {"converged": False}
    t3, v3 = A.h3_decision(fits, d)
    assert v3 == "inconclusive" and not t3["passes"].any() and not t3["competitor_better"].any()


# ------------------------------------------------------------------ conclusion
def _write_outputs(tmp, verdict="support", h1_ci=(-0.1, 0.6), n_sessions=85, reverse=None, missing=(),
                   better=()):
    comps = ["planner", "value_cache", "value_plus", "fkr_norm", "fkr_rawT", "aspiration"]
    dbic = {c: (-30.0 if c in better else 40.0) for c in comps}
    pd.DataFrame([{"competitor": c, "dBIC": dbic[c], "z": dbic[c] / 10, "clusters": 80, "both_converged": True,
                   "passes": verdict == "support", "competitor_better": c in better} for c in comps]
                 ).to_csv(os.path.join(tmp, "h3.csv"), index=False)
    json.dump({"verdict": verdict, "n_sessions": n_sessions, "n_sequences": 80, "not_converged": [],
               "convergence_mode": "literal"}, open(os.path.join(tmp, "h3_meta.json"), "w"))
    pd.DataFrame([{"estimate": "H1: pooled", "slope_pp": sum(h1_ci) / 2, "ci_low_pp": h1_ci[0],
                   "ci_high_pp": h1_ci[1]}]).to_csv(os.path.join(tmp, "h1_h2.csv"), index=False)
    same = lambda c: dbic[c]
    files = {
        "robust_treatment_clusters.csv": pd.DataFrame({"competitor": comps, "dBIC": [same(c) for c in comps]}),
        "robust_more_nodes.csv": pd.DataFrame({"competitor": comps, "dBIC": [same(c) for c in comps]}),
        "robust_leave_one_paper_out.csv": pd.DataFrame(
            [{"left_out": p, "competitor": c,
              "dBIC": (-dbic[c] if reverse == (p, c) else dbic[c]), "z": 1.0, "verdict_without_it": "support"}
             for p in ["DBF2015", "KagelSchley2013"] for c in comps]),
        "robust_cv_summary.csv": pd.DataFrame({"competitor": comps, "sum_diff": [same(c) / 2 for c in comps]}),
        "robust_pooled.csv": pd.DataFrame({"competitor": comps, "dBIC": [same(c) for c in comps]}),
    }
    for name, df in files.items():
        if name not in missing:
            df.to_csv(os.path.join(tmp, name), index=False)


def test_conclusion_follows_registered_rules(tmp_path):
    cases = [
        (dict(), "support", False),
        (dict(h1_ci=(-0.9, -0.1)), "inconclusive", False),
        (dict(reverse=("DBF2015", "value_plus")), "inconclusive", False),
        (dict(verdict="against", better=("fkr_norm",)), "against", False),
        (dict(verdict="inconclusive"), "inconclusive", False),
        (dict(n_sessions=40), "support", True),
    ]
    for k, (kw, expected, exploratory) in enumerate(cases):
        tmp = os.path.join(tmp_path, f"c{k}")
        os.makedirs(tmp)
        _write_outputs(tmp, **kw)
        c = A.conclude(tmp, RULES)
        assert c["conclusion"] == expected, (kw, c)
        assert c["exploratory"] == exploratory and c["complete"]
    assert "value_plus" in json.load(open(os.path.join(tmp_path, "c2", "conclusion.json")))["statement"]
    tmp = os.path.join(tmp_path, "missing")
    os.makedirs(tmp)
    _write_outputs(tmp, missing=("robust_cv_summary.csv",))
    c = A.conclude(tmp, RULES)
    assert not c["complete"] and c["robustness_files_missing"] == ["robust_cv_summary.csv"]


# ------------------------------------------------------------------ frozen list: cluster column, session ids
def test_convert_passes_cluster_column_and_rejects_unknown_sessions(tmp_path):
    from test_fkr_package import LABELS, mock_rounds
    r = mock_rounds()
    path = os.path.join(tmp_path, "one_step_ahead_data.csv")
    F.to_fkr_format(r, LABELS).to_csv(path, index=False)
    rep = F.structure_report(path, os.path.join(tmp_path, "s"))
    fr = rep["draft"].copy()
    assert "cluster" in fr.columns
    s0 = str(fr["session"].iloc[0])
    fr["cluster"] = np.where(fr["session"].astype(str) == s0, "session", "")
    frozen = os.path.join(tmp_path, "inclusion_frozen.csv")
    fr.to_csv(frozen, index=False)
    out = F.convert(path, frozen, os.path.join(tmp_path, "s", "rounds.csv"))
    flag = out.groupby("session")["cluster_by_session"].first()
    assert flag[s0] == 1 and flag.drop(s0).eq(0).all()
    bad = fr.copy()
    bad["session"] = bad["session"].astype(str)
    bad.loc[bad.index[0], "session"] = "9.99E+05"                     # what Excel can do to an id
    bad_path = os.path.join(tmp_path, "frozen_bad.csv")
    bad.to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match="not in the data file"):
        F.convert(path, bad_path, os.path.join(tmp_path, "s", "rounds_bad.csv"))
