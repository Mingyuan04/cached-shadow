"""Checks for the Aim 1 pipeline. Run from the repo root: python -m pytest -q aim1/tests
The last two tests fit all seven models twice (about a minute)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import aim1_tools as A                                                    # noqa: E402
import h3_recovery as H                                                   # noqa: E402
from src.models import planner_probs, prediction_cache_probs, value_cache_probs   # noqa: E402
from src.extensions import value_cache_plus_probs                         # noqa: E402


def tiny_rounds():
    """Two subjects paired for two matches: lengths 3 and 1; R=40, T=50, S=12, P=25."""
    rows = []
    plays = {1: [(1, 1), (1, 1), (0, 1)], 2: [(0, 0)]}          # (own, partner) for subject a
    for match, rounds in plays.items():
        for t, (a, b) in enumerate(rounds, start=1):
            rows.append(("s1", "a", match, t, a, b))
            rows.append(("s1", "b", match, t, b, a))
    df = pd.DataFrame(rows, columns=["session", "subject", "match", "round", "coop", "partner_coop"])
    df["treatment"], df["paper"], df["delta"] = "t", "p", 0.75
    df["R"], df["T"], df["S"], df["P"] = 40.0, 50.0, 12.0, 25.0
    return df


def test_payoff_totals_exact():
    r = tiny_rounds()
    m = A.build_matches(r).set_index(["subject", "match"])
    g, l = (50 - 40) / (40 - 25), (25 - 12) / (40 - 25)
    # subject a, match 1: (C,C), (C,C), (D,C) -> 1 + 1 + (1 + g)
    assert m.loc[("a", 1), "V"] == pytest.approx(2 + 1 + g)
    assert m.loc[("a", 1), "Vr"] == pytest.approx((40 + 40 + 50) / 50)
    # subject b, match 1: (C,C), (C,C), (C,D) -> 1 + 1 - l
    assert m.loc[("b", 1), "V"] == pytest.approx(2 - l)
    assert m.loc[("b", 1), "Vr"] == pytest.approx((40 + 40 + 12) / 50)
    # match 2: mutual defection, one round
    assert m.loc[("a", 2), "V"] == pytest.approx(0.0)
    assert m.loc[("a", 2), "Vr"] == pytest.approx(25 / 50)
    assert m.loc[("a", 2), "L"] == 1 and m.loc[("a", 1), "L"] == 3


def test_sequences_prefix_and_sharing():
    m = pd.DataFrame({"session": ["x"] * 3 + ["y"] * 2 + ["z"] * 3,
                      "subject": ["x1"] * 3 + ["y1"] * 2 + ["z1"] * 3,
                      "match": [1, 2, 3, 1, 2, 1, 2, 3],
                      "L": [2, 5, 1, 2, 5, 4, 4, 4]})
    out, table, disagree = A.assign_sequences(m)
    ids = table.set_index("session")["seq_id"]
    assert ids["x"] == ids["y"]            # y is the start of x: same sequence
    assert ids["z"] != ids["x"]
    assert disagree.empty


def test_models_match_repo():
    rng = np.random.default_rng(0)
    d = A.to_model_arrays(A.assign_sequences(A.build_matches(
        A.simulate_rounds("prediction_cache", H.GEN["prediction_cache"], 1.0, rng,
                          A.table3_design(rng)[:20])))[0])
    for name, fn in [("planner", planner_probs), ("prediction_cache", prediction_cache_probs),
                     ("value_cache", value_cache_probs), ("value_plus", value_cache_plus_probs)]:
        mine = H.sigmoid(H.z_matrix(name, H.GEN[name], d))
        assert np.abs((mine - fn(H.GEN[name], dict(d, o_any=d["oany"]))) * d["mask"]).max() < 1e-9


def test_quadrature_with_sigma_zero_is_pooled():
    rng = np.random.default_rng(1)
    m = A.assign_sequences(A.build_matches(
        A.simulate_rounds("fkr_rawT", H.GEN["fkr_rawT"], 1.0, rng, A.table3_design(rng)[:20])))[0]
    d = A.to_model_arrays(m)
    for name in A.MODELS + A.EXPLORATORY:
        Z = H.z_matrix(name, H.GEN[name], d)
        pooled = -float((d["mask"] * (d["c1"] * Z - np.logaddexp(0, Z))).sum())
        assert -H.Lik(name, d, Q=15).subject_ll(list(H.GEN[name]) + [0.0]).sum() == pytest.approx(pooled)


def _verdict(gen, seed):
    rng = np.random.default_rng(seed)
    r = A.simulate_rounds(gen, H.GEN[gen], 1.0, rng, A.table3_design(rng))
    m = A.assign_sequences(A.build_matches(r))[0]
    d = A.to_model_arrays(m)
    fits = {name: A.fit_model(name, d, n_starts=2, Q=15) for name in A.MODELS}
    return A.h3_decision(fits, d, "seq_id")[1]


def test_pipeline_supports_pc_when_pc_generated():
    assert _verdict("prediction_cache", 11) == "support"


def test_pipeline_does_not_support_pc_when_matched_model_generated():
    assert _verdict("value_plus", 12) != "support"


def test_decreasing_rate_matches_repo():
    from src.extensions import prediction_cache_avg_probs
    rng = np.random.default_rng(2)
    d = A.to_model_arrays(A.assign_sequences(A.build_matches(
        A.simulate_rounds("planner", H.GEN["planner"], 1.0, rng, A.table3_design(rng)[:20])))[0])
    th = [1.0, -0.4, 0.2, 0.4, 7.0]
    mine = H.sigmoid(H.z_matrix("prediction_cache_avg", th, d))
    assert np.abs((mine - prediction_cache_avg_probs(th, d)) * d["mask"]).max() < 1e-9
