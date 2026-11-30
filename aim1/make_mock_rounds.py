"""Make a round-level mock data set in the repo's standard schema, so the whole
Aim 1 pipeline can be built and tested before the real data are opened.

Columns: session, subject, treatment, delta, R, T, S, P, match, round, coop,
partner_coop (as REQUIRED in src/prep.py), plus paper. The design is the
delta > 0 part of DBF (2018) Table 3 without DF2011 (h3_recovery.ROWS);
raw payoffs are stylized (T = 50, P = 25; R and S chosen so that g and l match
Table 3). Round 1 comes from the generating model with a subject random
intercept; later rounds follow FKR's semi-grim rule for both partners;
partners are re-matched at random every match.

Usage (from the repo root):
  python aim1/make_mock_rounds.py OUT_CSV [--gen prediction_cache] [--sigma 1.0]
                                  [--share session|row] [--seed 1] [--exclude-papers P1,P2]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aim1_tools as A   # noqa: E402
import h3_recovery as H  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--gen", default="prediction_cache", choices=list(H.MODELS))
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--share", choices=["session", "row"], default="session")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--exclude-papers", default="")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    exclude = tuple(p for p in a.exclude_papers.split(",") if p)
    design = A.table3_design(rng, a.share, exclude)
    df = A.simulate_rounds(a.gen, H.GEN[a.gen], a.sigma, rng, design)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    first = df[df["round"] == 1]
    print(f"{a.out}: {len(df):,} rounds, {len(first):,} first-round choices, "
          f"{df.subject.nunique():,} subjects, {df.session.nunique()} sessions; "
          f"first-round cooperation {first.coop.mean():.3f}; generator {a.gen}")


if __name__ == "__main__":
    main()
