"""Checks for fkr_package.py on mock data laid out like the FKR codebook.
Run from the repo root: python -m pytest -q aim1/tests/test_fkr_package.py"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import aim1_tools as A       # noqa: E402
import fkr_package as F      # noqa: E402
import h3_recovery as H      # noqa: E402

LABELS = {"DF11": "Dal Bo and Frechette (2011)", "BOS11": "Blonski, Ockenfels and Spagnolo (2011)",
          "DBF15": "Dal Bo and Frechette (2015)", "DBF19": "Dal Bo and Frechette (2019)",
          "ARE18": "Arechar, Kouchaki and Rand (2018)", "GS22": "Ghidoni and Suetens (2022)"}
PAY = {"R": 40.0, "T": 50.0, "S": 12.0, "P": 25.0}


def _sess(paper, name, treatment, n, delta, L):
    return dict(PAY, paper=paper, session=name, treatment=treatment, n=n, delta=delta,
                L=np.asarray(L, dtype=float))


def mock_rounds(seed=3):
    rng = np.random.default_rng(seed)
    geo = lambda d, m: rng.geometric(1 - d, size=m)
    L_dbf = geo(0.75, 12)
    L_bos = geo(0.875, 8)
    design = [
        _sess("DF11", "df11_a", "d75R40", 8, 0.75, geo(0.75, 10)),
        _sess("DF11", "df11_b", "d75R40", 8, 0.75, geo(0.75, 10)),
        _sess("BOS11", "bos_a", "d875", 10, 0.875, L_bos),
        _sess("BOS11", "bos_b", "d875", 10, 0.875, L_bos),          # shares a pre-drawn sequence
        _sess("DBF15", "dbf15_a", "d75", 10, 0.75, L_dbf),
        _sess("DBF19", "dbf19_a", "d75", 10, 0.75, L_dbf),          # same session, second copy
        _sess("GS22", "gs_sim", "simultaneous", 8, 0.75, geo(0.75, 9)),
        _sess("GS22", "gs_seq", "sequential", 8, 0.75, geo(0.75, 9)),
    ]
    parts = [A.simulate_rounds("prediction_cache", H.GEN["prediction_cache"], 1.0, rng, design)]
    # Arechar et al.: delta changes after six supergames, same subjects
    b1 = A.simulate_rounds("prediction_cache", H.GEN["prediction_cache"], 1.0, rng,
                           [_sess("ARE18", "are_a", "long", 8, 0.9, geo(0.9, 6))])
    b2 = A.simulate_rounds("prediction_cache", H.GEN["prediction_cache"], 1.0, rng,
                           [_sess("ARE18", "are_a", "short", 8, 0.5, geo(0.5, 6))])
    ids1, ids2 = list(pd.unique(b1["subject"])), list(pd.unique(b2["subject"]))
    b2["subject"] = b2["subject"].map(dict(zip(ids2, ids1)))
    b2["match"] += 6
    parts += [b1, b2]
    r = pd.concat(parts, ignore_index=True)
    # subject ids must be unique across sessions
    r["subject"] = r["session"] + "_" + r["subject"]
    return r


def write_mock(tmp_path, rounds, garbage_choices=False):
    f = F.to_fkr_format(rounds, LABELS)
    if garbage_choices:
        for col in ["c", "opp_c", "hist", "self_n_C", "opp_n_C", "avg_payoff", "reinforce", "belief"]:
            f[col] = "not-readable"
    path = os.path.join(tmp_path, "one_step_ahead_data.csv")
    f.to_csv(path, index=False)
    return path


def write_mock_dbf(tmp_path, rounds):
    """DBF (2019) package layout: the DBF15 session with phases 1/2/3 over
    supergames 1-4/5-8/9-12, plus the two DF2011 sessions with original = 1."""
    rows = []
    for k, (sess, orig) in enumerate([("dbf15_a", 0), ("df11_a", 1), ("df11_b", 1)]):
        g = rounds[rounds["session"] == sess]
        subj = {s: i + 1 for i, s in enumerate(pd.unique(g["subject"]))}
        for (s, m), gg in g.groupby(["subject", "match"]):
            phase = 1 if orig else (1 if m <= 4 else 2 if m <= 8 else 3)
            for rd in gg["round"]:
                rows.append({"treatment": 1 + k, "date": "2014-03-0%d" % (k + 1), "session": 1,
                             "id": 100 * (k + 1) + subj[s], "delta": float(gg["delta"].iloc[0]),
                             "match": int(m), "round": int(rd), "r": 40.0, "phase": phase,
                             "original": orig, "coop": 1, "ocoop": 1})
    path = os.path.join(tmp_path, "dat_strat_oac.dta")
    pd.DataFrame(rows).to_stata(path, write_index=False)
    return path


def _session_of(rounds):
    sid = {s: str(i + 1) for i, s in enumerate(pd.unique(rounds["session"]))}
    return sid


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fkr")
    r = mock_rounds()
    return r, str(tmp)


def test_structure_never_reads_choices(data):
    r, tmp = data
    path = write_mock(tmp, r, garbage_choices=True)
    rep = F.structure_report(path, os.path.join(tmp, "s1"))
    assert rep["manifest"]["columns_read"] == F.DESIGN_COLS
    assert set(F.read_design(path).columns) == set(F.DESIGN_COLS)
    assert rep["manifest"]["sessions"] == r["session"].nunique()


def test_structure_flags_without_dbf(data):
    r, tmp = data
    path = write_mock(tmp, r)
    rep = F.structure_report(path, os.path.join(tmp, "s2"))
    sid = _session_of(r)
    dr = rep["draft"].assign(session=lambda x: x["session"].astype(str)).set_index("session")
    # DF2011 recognised by label, Blonski et al. (2011) not
    for s in ("df11_a", "df11_b"):
        assert dr.loc[sid[s], "paper_code"] == "DF2011" and dr.loc[sid[s], "role"] == "pooled_only"
    assert dr.loc[sid["bos_a"], "paper_code"] != "DF2011"
    # Arechar: delta changes at supergame 7 -> first block only
    assert dr.loc[sid["are_a"], "last_inter"] == 6
    # DBF sessions excluded when the DBF package is not given (phase 1 unknown)
    assert dr.loc[sid["dbf15_a"], "include"] == 0 and dr.loc[sid["dbf19_a"], "include"] == 0
    # the two DBF copies are reported as one session
    dups = rep["duplicates"]
    pair = {str(dups.iloc[0]["session_a"]), str(dups.iloc[0]["session_b"])}
    assert len(dups) == 1 and pair == {sid["dbf15_a"], sid["dbf19_a"]}
    # Ghidoni & Suetens: the person freezing the list is told what to check
    assert "simultaneous" in dr.loc[sid["gs_seq"], "check_before_freezing"]
    # sessions of one paper sharing a sequence are one cluster, not duplicates
    assert dr.loc[sid["bos_a"], "include"] == 1 and dr.loc[sid["bos_b"], "include"] == 1
    # independent sequences: the DBF copies share one, the two Blonski sessions share one
    assert rep["manifest"]["independent_sequences"] == r["session"].nunique() - 2
    # payoffs are raw and consistent with g, l
    ses = rep["sessions"]
    assert (ses["payoff_scale"] == "raw").all() and ses["g_l_match_payoffs"].all()


def test_dbf_package_cuts_phase_one_and_finds_df2011(data):
    r, tmp = data
    path = write_mock(tmp, r)
    dbf = write_mock_dbf(tmp, r)
    rep = F.structure_report(path, os.path.join(tmp, "s3"), dbf_path=dbf)
    sid = _session_of(r)
    dr = rep["draft"].assign(session=lambda x: x["session"].astype(str)).set_index("session")
    assert dr.loc[sid["dbf15_a"], "include"] == 1 and dr.loc[sid["dbf15_a"], "last_inter"] == 4
    assert dr.loc[sid["dbf19_a"], "include"] == 0                         # duplicate copy
    assert "duplicate" in dr.loc[sid["dbf19_a"], "reason"]
    for s in ("df11_a", "df11_b"):
        assert dr.loc[sid[s], "paper_code"] == "DF2011"
        assert "original = 1" in dr.loc[sid[s], "reason"]
    # the DBF reader never touched the choice columns of the .dta
    assert "coop" not in F.DBF_DESIGN_COLS and "ocoop" not in F.DBF_DESIGN_COLS


def _frozen(tmp, rep, name="inclusion_frozen.csv"):
    fr = rep["draft"].copy()
    gs_seq = fr["treatments_in_session"].str.contains("sequential")
    fr.loc[gs_seq, "include"] = 0                       # what the person would decide
    p = os.path.join(tmp, name)
    fr.to_csv(p, index=False)
    return p, fr


def test_convert_round_trip(data):
    r, tmp = data
    path = write_mock(tmp, r)
    dbf = write_mock_dbf(tmp, r)
    rep = F.structure_report(path, os.path.join(tmp, "s4"), dbf_path=dbf)
    frozen, fr = _frozen(tmp, rep)
    out = F.convert(path, frozen, os.path.join(tmp, "s4", "rounds.csv"))
    # expected: the same rows from the original rounds, cut as frozen
    sid = _session_of(r)
    exp = r.assign(session=r["session"].map(sid))
    keep = fr[fr["include"] == 1].assign(session=lambda x: x["session"].astype(str))
    exp = exp.merge(keep[["session", "last_inter"]], on="session")
    exp = exp[exp["last_inter"].isna() | (exp["match"] <= exp["last_inter"])]
    assert len(out) == len(exp)
    assert set(out["session"]) == set(exp["session"])
    key = ["session", "match", "round"]
    a = out.sort_values(key + ["subject"]).groupby(key)[["coop", "partner_coop"]].sum()
    b = exp.sort_values(key + ["subject"]).groupby(key)[["coop", "partner_coop"]].sum()
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    assert np.allclose(out[["R", "T", "S", "P"]].to_numpy(dtype=float),
                       np.tile([40, 50, 12, 25], (len(out), 1)))
    # the rest of the pipeline runs on it
    m = A.build_matches(out)
    m, seqs, disagree = A.assign_sequences(m)
    q = A.quality_report(out, m)
    assert disagree.empty and int(q["flags"].iloc[0]["value"]) == 0
    assert set(out["paper"]) >= {"DF2011"}
    assert (out[out["paper"] == "DF2011"]["session"].nunique()) == 2
    man = json.load(open(os.path.join(tmp, "s4", "rounds_manifest.json")))
    assert man["frozen_sha256"] == F.sha256(frozen)


def test_normalized_payoffs_warn_and_override(data, capsys):
    r, tmp = data
    f = F.to_fkr_format(r, LABELS)
    norm = f["paper"] == LABELS["BOS11"]
    f.loc[norm, "r"], f.loc[norm, "p"] = 1.0, 0.0
    f.loc[norm, "t"], f.loc[norm, "s"] = 1 + f.loc[norm, "g"], -f.loc[norm, "l"]
    path = os.path.join(tmp, "norm.csv")
    f.to_csv(path, index=False)
    rep = F.structure_report(path, os.path.join(tmp, "s5"))
    ses = rep["sessions"]
    assert (ses.loc[ses["paper"] == LABELS["BOS11"], "payoff_scale"] == "normalized").all()
    assert (ses.loc[ses["paper"] != LABELS["BOS11"], "payoff_scale"] == "raw").all()
    frozen, _ = _frozen(tmp, rep, "frozen_norm.csv")
    F.convert(path, frozen, os.path.join(tmp, "s5", "rounds.csv"))
    assert "normalized" in capsys.readouterr().out
    pt = f.loc[norm, "paper_treat"].iloc[0]
    pay = os.path.join(tmp, "payoffs.csv")
    pd.DataFrame([{"paper_treat": pt, "R": 40, "T": 50, "S": 12, "P": 25}]).to_csv(pay, index=False)
    out = F.convert(path, frozen, os.path.join(tmp, "s5", "rounds2.csv"), payoffs_path=pay)
    sub = out[out["treatment"] == pt]
    assert len(sub) and np.allclose(sub[["R", "T", "S", "P"]].to_numpy(dtype=float), [40, 50, 12, 25])


def test_convert_rejects_other_coding(data):
    r, tmp = data
    f = F.to_fkr_format(r, LABELS)
    f["c"] = (f["c"] == 1).astype(int)                     # 1 / 0 instead of 1 / -1
    path = os.path.join(tmp, "bad.csv")
    f.to_csv(path, index=False)
    rep = F.structure_report(path, os.path.join(tmp, "s6"))
    frozen, _ = _frozen(tmp, rep, "frozen_bad.csv")
    with pytest.raises(ValueError, match="not coded 1 / -1"):
        F.convert(path, frozen, os.path.join(tmp, "s6", "rounds.csv"))
