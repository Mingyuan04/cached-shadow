"""Exploratory, not registered: where does the prediction cache's advantage come from?

At the full-sample fits (OUT/fits.json), the per-subject log-likelihood difference
(prediction cache minus each competitor) is summed by paper and by length sequence.
Positive = the prediction cache fits better. Nothing is refitted.

Two questions:
  1. Is the advantage spread over many papers, or does it come from one or two?
  2. Does the advantage per first-round choice grow with the number of matches per
     subject (the "learning accumulates in long sessions" explanation)? Tested across
     length sequences, with and without Proto2019; 95% CIs from a bootstrap over sequences.

Reads OUT/matches.csv and OUT/fits.json. Writes
  OUT/explore_contrib_by_paper.csv
  OUT/explore_contrib_by_sequence.csv
  OUT/explore_length_gradient.csv

Usage (from the repo root):
  python aim1/explore_contrib.py --out out
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aim1_tools as A  # noqa: E402


def wls_slope(x, y, w):
    """Weighted least-squares slope of y on x."""
    X = np.column_stack([np.ones_like(x), x])
    sw = np.sqrt(w / w.sum())
    beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return float(beta[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--focus-paper", default="Proto")
    a = ap.parse_args()
    p = lambda f: os.path.join(a.out, f)

    m = pd.read_csv(p("matches.csv"), dtype={"session": str})
    fits = json.load(open(p("fits.json")))
    d = A.to_model_arrays(m)
    li = {name: A.subject_ll(f, d) for name, f in fits.items()}
    comps = [n for n in fits if n != A.PC]

    s = pd.DataFrame({"subject": d["subject"], "paper": d["paper"], "seq_id": d["seq_id"],
                      "session": d["session"], "choices": d["mask"].sum(axis=1)})
    for n in comps:
        s[n] = li[A.PC] - li[n]

    # 1. by paper
    agg = {"sessions": ("session", "nunique"), "subjects": ("subject", "size"),
           "choices": ("choices", "sum"), "matches_per_subject": ("choices", "mean")}
    agg.update({n: (n, "sum") for n in comps})
    bp = s.groupby("paper").agg(**agg).reset_index()
    for n in comps:
        bp[f"{n}_per1000"] = 1000 * bp[n] / bp["choices"]
    bp = bp.sort_values("choices", ascending=False)
    bp.to_csv(p("explore_contrib_by_paper.csv"), index=False)

    print("Log-likelihood advantage of the prediction cache per 1,000 first-round choices, by paper")
    print("(positive = prediction cache better; full-sample fits, nothing refitted)\n")
    cols = ["paper", "sessions", "choices", "matches_per_subject"] + [f"{n}_per1000" for n in comps]
    print(bp[cols].round(2).to_string(index=False))
    print("\nPapers in which the prediction cache fits better, per competitor:")
    for n in comps:
        pos = bp[n].clip(lower=0)
        top = bp.loc[bp[n].idxmax()]
        share = top[n] / pos.sum() if pos.sum() > 0 else float("nan")
        print(f"  {n:13s} {int((bp[n] > 0).sum())}/{len(bp)} papers; largest contributor: "
              f"{top['paper']} ({share:.0%} of the summed positive contributions)")

    # 2. by length sequence, and the length gradient
    sq = (s.groupby("seq_id")
            .agg(paper=("paper", "first"), choices=("choices", "sum"),
                 matches=("choices", "mean"), **{n: (n, "sum") for n in comps})
            .reset_index())
    sq.to_csv(p("explore_contrib_by_sequence.csv"), index=False)

    rng = np.random.default_rng(a.seed)
    rows = []
    focus = sq.paper.astype(str).str.contains(a.focus_paper, case=False, regex=False)
    for label, sub in [("all sequences", sq), (f"without {a.focus_paper}", sq[~focus])]:
        x, w = np.log(sub["matches"].to_numpy(float)), sub["choices"].to_numpy(float)
        idx = np.arange(len(sub))
        for n in comps:
            y = 1000 * sub[n].to_numpy(float) / w
            b = wls_slope(x, y, w)
            boots = []
            for _ in range(a.boot):
                k = rng.choice(idx, size=len(idx), replace=True)
                if np.ptp(x[k]) > 0:
                    boots.append(wls_slope(x[k], y[k], w[k]))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append({"sample": label, "competitor": n, "sequences": len(sub),
                         "slope_per_log_match": b, "ci_low": lo, "ci_high": hi})
    g = pd.DataFrame(rows)
    g.to_csv(p("explore_length_gradient.csv"), index=False)
    print("\nDoes the advantage per 1,000 choices grow with log(matches per subject)?")
    print("(weighted by choices; 95% CI from a bootstrap over sequences)\n")
    print(g.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
