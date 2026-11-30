"""Aim 1 pipeline, one subcommand per step of the manual. Every step reads the
previous step's files from OUT and writes its own there.

  python aim1/run_aim1.py fkr-structure --fkr FILE --out OUT [--dbf2019 FILE.dta] # step 10, stage 1:
                                  # design columns only -> structure_*.csv, inclusion_draft.csv
  python aim1/run_aim1.py fkr-convert --fkr FILE --frozen OUT/inclusion_frozen.csv --out OUT \
                                  [--payoffs FILE]                               # step 11 (FKR package)
  python aim1/run_aim1.py combine --configs aim1/configs.json --out OUT          # step 11 (other files)
  python aim1/run_aim1.py prep    --rounds OUT/rounds.csv --out OUT \\
                                  [--exclude-papers DF2011]                       # steps 12-13
  python aim1/run_aim1.py h1      --out OUT                                       # step 14
  python aim1/run_aim1.py fit     --out OUT [--starts 10 --nodes 40]              # step 15
  python aim1/run_aim1.py h3      --out OUT                                       # step 16
  python aim1/run_aim1.py robust  --out OUT [--cv] [--by-paper] [--pooled] [--nodes-check]  # step 17
  python aim1/run_aim1.py ppc     --out OUT [--sims 100]                          # step 18
  python aim1/run_aim1.py explore --out OUT                                       # step 19 (H4)

Run from the root of the cached-shadow repo.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aim1_tools as A   # noqa: E402
import fkr_package as F  # noqa: E402


def _arrays(out):
    m = pd.read_csv(os.path.join(out, "matches.csv"))
    return m, A.to_model_arrays(m)


def _fits(out, name="fits.json"):
    return json.load(open(os.path.join(out, name)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fkr-structure", "fkr-convert", "combine", "prep", "h1", "fit",
                                     "h3", "robust", "ppc", "explore"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs")
    ap.add_argument("--fkr", help="clean_data/one_step_ahead_data.csv from the FKR package")
    ap.add_argument("--dbf2019", help="dat_strat_oac.dta from the DBF (2019) package (design columns only)")
    ap.add_argument("--frozen", help="inclusion_frozen.csv (posted on OSF before fkr-convert)")
    ap.add_argument("--payoffs", help="optional CSV paper_treat,R,T,S,P (raw payoffs from the papers)")
    ap.add_argument("--rounds")
    ap.add_argument("--exclude-papers", default="")
    ap.add_argument("--models", default=",".join(A.MODELS))
    ap.add_argument("--starts", type=int, default=10)
    ap.add_argument("--nodes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--by-paper", action="store_true")
    ap.add_argument("--pooled", action="store_true")
    ap.add_argument("--nodes-check", action="store_true")
    ap.add_argument("--sims", type=int, default=100, help="simulated data sets per model (ppc)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    p = lambda f: os.path.join(a.out, f)
    t0 = time.time()

    if a.step == "fkr-structure":
        rep = F.structure_report(a.fkr, a.out, a.dbf2019)
        print(rep["papers"].to_string(index=False))
        man = rep["manifest"]
        print(f"\n{man['sessions']} sessions, {man['independent_sequences']} independent length sequences, "
              f"{len(rep['duplicates'])} possible duplicate session pairs")
        dr = rep["draft"]
        print(f"draft: {int(dr['include'].sum())} sessions included, {int((dr['include'] == 0).sum())} excluded, "
              f"{int(dr['last_inter'].notna().sum())} cut; "
              f"{int((dr['check_before_freezing'] != '').sum())} rows to check against the papers")
        print("Next: check inclusion_draft.csv, save it as inclusion_frozen.csv, post it on OSF, then fkr-convert.")

    elif a.step == "fkr-convert":
        r = F.convert(a.fkr, a.frozen, p("rounds.csv"), a.payoffs)
        print(f"rounds.csv: {len(r):,} rounds, {r.session.nunique()} sessions, {r.subject.nunique():,} subjects, "
              f"papers: {', '.join(sorted(r.paper.unique()))}")

    elif a.step == "combine":
        r = A.combine_papers(a.configs)
        r.to_csv(p("rounds.csv"), index=False)
        print(f"rounds.csv: {len(r):,} rounds from {r.paper.nunique()} papers")

    elif a.step == "prep":
        r = pd.read_csv(a.rounds)
        excl = [x for x in a.exclude_papers.split(",") if x]
        if excl:
            r = r[~r["paper"].isin(excl)]
        m = A.build_matches(r)
        m, seqs, disagree = A.assign_sequences(m)
        m.to_csv(p("matches.csv"), index=False)
        seqs.to_csv(p("sequences.csv"), index=False)
        disagree.to_csv(p("length_disagreements.csv"), index=False)
        q = A.quality_report(r, m)
        for k, v in q.items():
            v.to_csv(p(f"quality_{k}.csv"), index=False)
        print(q["flags"].to_string(index=False))
        print(f"sessions {m.session.nunique()}, independent length sequences {m.seq_id.nunique()}, "
              f"sessions whose subjects disagree on a length: {disagree.session.nunique()}")
        print(f"excluded papers: {excl or 'none'}")

    elif a.step == "h1":
        m = pd.read_csv(p("matches.csv"))
        t = A.h1_estimate(m)
        t.to_csv(p("h1_h2.csv"), index=False)
        print(t.round(3).to_string(index=False))

    elif a.step == "fit":
        m, d = _arrays(a.out)
        fits = {}
        for k, name in enumerate(a.models.split(",")):
            fits[name] = A.fit_model(name, d, n_starts=a.starts, Q=a.nodes, seed=a.seed + k)
            f = fits[name]
            print(f"{name:17s} nll {f['nll']:.2f}  bic {f['bic']:.2f}  converged {f['success']}  "
                  f"max|grad| {f['max_abs_grad']:.1e}  starts at best {f['starts_within_0.01']}/{f['starts']}",
                  flush=True)
        json.dump(fits, open(p("fits.json"), "w"), indent=1)
        A.fitted_params_json(fits, p("fitted_params.json"))

    elif a.step == "h3":
        m, d = _arrays(a.out)
        fits = _fits(a.out)
        t, verdict = A.h3_decision(fits, d, "seq_id")
        t.to_csv(p("h3.csv"), index=False)
        print(t.round(3).to_string(index=False))
        print(f"\nH3 verdict (clusters = length sequences): {verdict.upper()}")

    elif a.step == "robust":
        m, d = _arrays(a.out)
        fits = _fits(a.out)
        t, v = A.h3_decision(fits, d, "treatment")
        t.to_csv(p("robust_treatment_clusters.csv"), index=False)
        print(f"treatment clusters: {v}  (min z {t.z.min():.2f})")
        if a.pooled:
            pf = {name: A.fit_model(name, d, n_starts=a.starts, pooled=True, seed=a.seed + k)
                  for k, name in enumerate(fits)}
            json.dump(pf, open(p("fits_pooled.json"), "w"), indent=1)
            t, v = A.h3_decision(pf, d, "seq_id")
            t.to_csv(p("robust_pooled.csv"), index=False)
            print(f"no random intercept: {v}  (min z {t.z.min():.2f})")
        if a.nodes_check:
            q2 = {name: A.fit_model(name, d, Q=int(1.5 * f["Q"]), x0_list=[f["x"]], n_starts=1)
                  for name, f in fits.items()}
            t, v = A.h3_decision(q2, d, "seq_id")
            t.to_csv(p("robust_more_nodes.csv"), index=False)
            print(f"{int(1.5 * next(iter(fits.values()))['Q'])} nodes: {v}  (min z {t.z.min():.2f})")
        if a.by_paper:
            t = A.h3_without_each(d, fits, "paper")
            t.to_csv(p("robust_leave_one_paper_out.csv"), index=False)
            print(t.round(2).to_string(index=False))
        if a.cv:
            cv = A.cv_leave_one_cluster(d, fits, "seq_id", a.max_folds)
            cv.to_csv(p("robust_cv_folds.csv"), index=False)
            s = A.cv_summary(cv)
            s.to_csv(p("robust_cv_summary.csv"), index=False)
            print(s.round(2).to_string(index=False))

    elif a.step == "ppc":
        m = pd.read_csv(p("matches.csv"))
        fits = _fits(a.out)
        sims = A.ppc_simulated(fits, m, n_sims=a.sims, seed=a.seed)
        sims.to_csv(p("ppc_simulations.csv"), index=False)
        s = A.ppc_summary(sims, A.h1_estimate(m))
        s.to_csv(p("ppc_summary.csv"), index=False)
        print(s.round(3).to_string(index=False))

    elif a.step == "explore":
        m, d = _arrays(a.out)
        fits = _fits(a.out)
        f4 = A.fit_model("prediction_cache_avg", d, n_starts=a.starts, Q=fits[A.PC]["Q"], seed=a.seed)
        json.dump({"prediction_cache_avg": f4}, open(p("fits_h4.json"), "w"), indent=1)
        z, G = A.H.zstat(dict(fits[A.PC], Li=A.subject_ll(fits[A.PC], d)), dict(f4, Li=A.subject_ll(f4, d)), d["seq_id"])
        print(f"H4 (exploratory): BIC constant rate {fits[A.PC]['bic']:.2f}, decreasing rate {f4['bic']:.2f}; "
              f"z (positive = constant rate better) {z:.2f}; n0 = {f4['x'][4]:.2f}")

    print(f"[{a.step}] done in {time.time() - t0:.0f} s; files in {a.out}")


if __name__ == "__main__":
    main()
