"""FKR (2024), Section IV.B worked example, run through the analysis code
(round data -> aim1_tools.build_matches -> to_model_arrays -> h3_recovery.z_matrix).

g = l = 2 and delta = 0.8, so Delta_RD = 0. The first supergame lasts 5 rounds.
  i: CC in all 5 rounds           -> normalized payoff V = 5, own first move C
  j: DC in round 1, DD in rounds 2-5 -> V = 3 ("gets a payoff of 3"), own first move D
FKR report first-round cooperation of 43.3% in the first supergame and, in the next
one, 65.6% for i and 30.6% for j, with the Table 4 averages alpha = -0.268,
beta = 1.291, lambda = 0.182.

With those three-decimal estimates the formula gives 43.3%, 65.5% and 30.7%. No pair
(alpha, lambda) that rounds to (-0.268, 0.182) gives both 65.6% and 30.6%, so the
text example must use unrounded estimates; alpha = -0.2691, lambda = 0.1825 gives all
three reported numbers. The tests check both.
Run from the repo root: python -m pytest -q aim1/tests/test_fkr_example.py
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import aim1_tools as A       # noqa: E402
import h3_recovery as H      # noqa: E402

# raw payoffs with g = (T - R)/(R - P) = 2 and l = (P - S)/(R - P) = 2
RAW = {"R": 30.0, "T": 50.0, "S": 0.0, "P": 20.0}


def example_rounds():
    """i-k play CC for 5 rounds; j defects on a cooperating m in round 1, then both
    defect. A second one-round supergame follows (its choices do not matter)."""
    plays = {  # (own, partner) per round, match 1
        "i": [(1, 1)] * 5, "k": [(1, 1)] * 5,
        "j": [(0, 1)] + [(0, 0)] * 4, "m": [(1, 0)] + [(0, 0)] * 4,
    }
    rows = []
    for s, seq in plays.items():
        for t, (a, b) in enumerate(seq, start=1):
            rows.append(("sess", s, 1, t, a, b))
        rows.append(("sess", s, 2, 1, 1, 1))
    df = pd.DataFrame(rows, columns=["session", "subject", "match", "round", "coop", "partner_coop"])
    df["treatment"], df["paper"], df["delta"] = "g2l2d08", "FKR_example", 0.8
    for k, v in RAW.items():
        df[k] = v
    return df


def next_first_round_probs(theta):
    m = A.build_matches(example_rounds())
    d = A.to_model_arrays(A.assign_sequences(m)[0])
    P = H.sigmoid(H.z_matrix("fkr_norm", theta, d))
    row = {s: i for i, s in enumerate(d["subject"])}
    return m, d, P, row


def test_payoffs_and_delta_rd():
    m, d, P, row = next_first_round_probs(H.GEN["fkr_norm"])
    mi = m.set_index(["subject", "match"])
    assert mi.loc[("i", 1), "V"] == pytest.approx(5.0)
    assert mi.loc[("j", 1), "V"] == pytest.approx(3.0)
    assert mi.loc[("i", 1), "L"] == 5 and mi.loc[("j", 1), "c1"] == 0
    assert np.allclose(d["drd"], 0.0)                      # delta = delta_RD = 0.8


def test_table4_estimates_reproduce_example_to_rounding():
    theta = H.GEN["fkr_norm"]
    assert theta == [-0.268, 1.291, 0.182]
    _, _, P, row = next_first_round_probs(theta)
    p0, pi, pj = P[row["i"], 0], P[row["i"], 1], P[row["j"], 1]
    assert round(p0, 3) == 0.433                           # 43.3% in the first supergame
    assert abs(pi - 0.656) < 0.001                         # 65.5% vs 65.6% reported
    assert abs(pj - 0.306) < 0.0015                        # 30.7% vs 30.6% reported
    assert P[row["k"], 1] == pytest.approx(pi)             # k had the same experience as i


def test_unrounded_estimates_give_all_three_reported_numbers():
    _, _, P, row = next_first_round_probs([-0.2691, 1.291, 0.1825])
    assert round(P[row["i"], 0], 3) == 0.433
    assert round(P[row["i"], 1], 3) == 0.656
    assert round(P[row["j"], 1], 3) == 0.306
