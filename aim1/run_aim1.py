"""Aim 1 pipeline, one subcommand per step of the manual. Every step reads the
previous step's files from OUT and writes its own there.

  python aim1/run_aim1.py fkr-structure --fkr FILE --out OUT [--dbf2019 FILE.dta] # step 10, stage 1:
                                  # design columns only -> structure_*.csv, inclusion_draft.csv
  python aim1/run_aim1.py fkr-convert --fkr FILE --frozen OUT/inclusion_frozen.csv --out OUT \
                                  [--payoffs FILE]                               # step 11 (FKR package)
  python aim1/run_aim1.py combine --configs aim1/configs.json --out OUT          # step 11 (other files)
  python aim1/run_aim1.py prep    --rounds OUT/rounds.csv --out OUT \\
                                  [--exclude-papers DF2011]                       # steps 12-13
  python aim1/run_aim1.py h1      --out OUT                                       # step 14 (+ H1 robustness)
  python aim1/run_aim1.py fit     --out OUT                                       # step 15 (+ convergence checks)
  python aim1/run_aim1.py h3      --out OUT                                       # step 16
  python aim1/run_aim1.py robust  --out OUT [--cv] [--by-paper] [--pooled] [--nodes-check]  # step 17
  python aim1/run_aim1.py conclude --out OUT                                      # registered conclusion
  python aim1/run_aim1.py ppc     --out OUT [--sims 100]                          # step 18
  python aim1/run_aim1.py explore --out OUT                                       # step 19 (H4)

Registered constants (starts, nodes, convergence checks, N_min, ...) are read from
aim1/registered_rules.json (--rules to point elsewhere, e.g. for quick mock runs).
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
    m = pd.read_csv(os.path.join(out, "matches.csv"), dtype={"session": str})
    return m, A.to_model_arrays(m)


def _fits(out, name="fits.json"):
    return json.load(open(os.path.join(out, name)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fkr-structure", "fkr-convert", "combine", "prep", "h1", "fit",
                                     "h3", "robust", "conclude", "ppc", "explore"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs")
    ap.add_argument("--fkr", help="clean_data/one_step_ahead_data.csv from the FKR package")
    ap.add_argument("--dbf2019", help="dat_strat_oac.dta from the DBF (2019) package (design columns only)")
    ap.add_argument("--frozen", help="inclusion_frozen.csv (posted on OSF before fkr-convert)")
    ap.add_argument("--payoffs", help="optional CSV paper_treat,R,T,S,P (raw payoffs from the papers)")
    ap.add_argument("--rounds")
    ap.add_argument("--exclude-papers", default="")
    ap.add_argument("--models", default=",".join(A.MODELS))
    ap.add_argument("--rules", default=None, help="registered constants (default aim1/registered_rules.json)")
    ap.add_argument("--starts", type=int, default=None, help="default: registered value")
    ap.add_argument("--nodes", type=int, default=None, help="default: registered value")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--by-paper", action="store_true")
    ap.add_argument("--pooled", action="store_true")
    ap.add_argument("--nodes-check", action="store_true")
    ap.add_argument("--sims", type=int, default=100, help="simulated data sets per model (ppc)")
    a = ap.parse_args()
    rules = A.load_rules(a.rules)
    a.starts = a.starts or rules["starts"]
    a.nodes = a.nodes or rules["quadrature_nodes"]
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
        r = pd.read_csv(a.rounds, dtype={"session": str})
        excl = [x for x in a.exclude_papers.split(",") if x]
        if excl:
            r = r[~r["paper"].isin(excl)]
        session_only = (set(r.loc[r["cluster_by_session"] == 1, "session"].astype(str))
                        if "cluster_by_session" in r.columns else set())
        n_before = (r["session"].nunique(), len(r))
        # registered Missing data rule 2 (rule 3: sessions with cluster = session are exempt
        # from the length-agreement check and form their own cluster)
        r, problems = A.apply_data_rules(r, rules["problem_match_share_to_drop_session"], session_only)
        problems.to_csv(p("data_problems.csv"), index=False)
        m = A.build_matches(r)
        m, seqs, disagree = A.assign_sequences(m, session_only)
        m.to_csv(p("matches.csv"), index=False)
        seqs.to_csv(p("sequences.csv"), index=False)
        disagree.to_csv(p("length_disagreements.csv"), index=False)
        q = A.quality_report(r, m)
        for k, v in q.items():
            v.to_csv(p(f"quality_{k}.csv"), index=False)
        print(q["flags"].to_string(index=False))
        n_drop_s = int((problems["action"] == "session dropped").sum()) if len(problems) else 0
        print(f"\nMissing data rule 2: {len(problems)} entries in data_problems.csv "
              f"({n_drop_s} sessions dropped); sessions {n_before[0]} -> {m.session.nunique()}")
        print(f"sessions {m.session.nunique()}, independent clusters {m.seq_id.nunique()} "
              f"({len(session_only & set(m.session.astype(str)))} sessions clustered by session), "
              f"subjects {m.subject.nunique()}, first-round choices {len(m)}")
        print(f"excluded papers: {excl or 'none'}")

    elif a.step == "h1":
        m = pd.read_csv(p("matches.csv"), dtype={"session": str})
        t = A.h1_estimate(m)
        t.to_csv(p("h1_h2.csv"), index=False)
        print(t.round(3).to_string(index=False))
        rb = A.h1_robustness(m)
        rb.to_csv(p("h1_robustness.csv"), index=False)
        print("\nH1 robustness checks (estimates only):")
        print(rb.round(3).to_string(index=False))
        print(f"\nreference slope of the prediction cache on these designs: "
              f"{rules['h1_reference_slope_pp']} percentage points per round (simulation)")

    elif a.step == "fit":
        m, d = _arrays(a.out)
        fits, rows = {}, []
        for k, name in enumerate(a.models.split(",")):
            f = A.fit_with_checks(name, d, rules, seed=a.seed + k, starts=a.starts, nodes=a.nodes)
            fits[name] = f
            c = f["convergence"]
            fin = c["final"]
            rows.append({"model": name, "converged": c["converged"], "stages_run": len(c["history"]),
                         "kept_stage": c["final_stage"],
                         "nodes": f["Q"], "starts": f["starts"], "method": f["method"], "nll": f["nll"],
                         "bic": f["bic"], "max_abs_gradient": fin["max_abs_gradient"],
                         "starts_at_best": fin["starts_at_best"], "at_bound": "|".join(fin["at_bound"]),
                         **dict(zip(A.param_names(name), f["x"]))})
            print(f"{name:17s} nll {f['nll']:.2f}  bic {f['bic']:.2f}  converged {c['converged']}  "
                  f"max|grad| {fin['max_abs_gradient']:.1e}  runs at best {fin['starts_at_best']}/{len(f['all_start_nll'])}  "
                  f"at bound: {', '.join(fin['at_bound']) or 'none'}  ({len(c['history'])} stage(s))", flush=True)
        json.dump(fits, open(p("fits.json"), "w"), indent=1)
        pd.DataFrame(rows).to_csv(p("convergence.csv"), index=False)
        A.fitted_params_json(fits, p("fitted_params.json"))
        bad = [r["model"] for r in rows if not r["converged"]]
        print(f"\nconvergence mode: {rules['convergence_mode']}; not converged: {', '.join(bad) or 'none'}")

    elif a.step == "h3":
        m, d = _arrays(a.out)
        fits = _fits(a.out)
        crit = rules["h3_z_critical"]
        t, verdict = A.h3_decision(fits, d, "seq_id", crit)
        t.to_csv(p("h3.csv"), index=False)
        n_sess = int(m["session"].nunique())
        meta = {"verdict": verdict, "z_critical": crit, "cluster": "length sequence",
                "n_sessions": n_sess, "n_sequences": int(m["seq_id"].nunique()),
                "n_subjects": int(m["subject"].nunique()), "n_first_round_choices": int(len(m)),
                "n_min_sessions": rules["n_min_sessions"], "exploratory": n_sess < rules["n_min_sessions"],
                "not_converged": [n for n, f in fits.items() if not A.converged(f)],
                "convergence_mode": rules["convergence_mode"]}
        json.dump(meta, open(p("h3_meta.json"), "w"), indent=2)
        print(t.round(3).to_string(index=False))
        print(f"\nH3 verdict (clusters = length sequences): {verdict.upper()}")
        if meta["exploratory"]:
            print(f"NOTE: {n_sess} sessions < registered minimum {rules['n_min_sessions']}: H3 is exploratory.")
        if meta["not_converged"]:
            print("NOTE: not converged, comparisons inconclusive:", ", ".join(meta["not_converged"]))

    elif a.step == "robust":
        m, d = _arrays(a.out)
        fits = _fits(a.out)
        crit = rules["h3_z_critical"]
        t, v = A.h3_decision(fits, d, "treatment", crit)
        t.to_csv(p("robust_treatment_clusters.csv"), index=False)
        print(f"1. treatment clusters: {v}  (min z {t.z.min():.2f})")
        if a.nodes_check:
            fac = rules["robust_nodes_factor"]
            q2 = {}
            for name, f in fits.items():
                q2[name] = A.fit_model(name, d, Q=int(round(fac * f["Q"])), x0_list=[f["x"]], n_starts=1)
                q2[name]["convergence"] = {"converged": A.converged(f)}
            t, v = A.h3_decision(q2, d, "seq_id", crit)
            t.to_csv(p("robust_more_nodes.csv"), index=False)
            print(f"2. {fac} x nodes: {v}  (min z {t.z.min():.2f})")
        if a.by_paper:
            t = A.h3_without_each(d, fits, "paper", "seq_id", crit)
            t.to_csv(p("robust_leave_one_paper_out.csv"), index=False)
            print("3. leave one paper out:")
            print(t.groupby("left_out").agg(verdict=("verdict_without_it", "first"), min_z=("z", "min"),
                                            min_dBIC=("dBIC", "min")).round(2).to_string())
        if a.cv:
            cv = A.cv_leave_one_cluster(d, fits, "seq_id", a.max_folds)
            cv.to_csv(p("robust_cv_folds.csv"), index=False)
            s = A.cv_summary(cv)
            s.to_csv(p("robust_cv_summary.csv"), index=False)
            print("4. leave-one-sequence-out cross-validation:")
            print(s.round(2).to_string(index=False))
        if a.pooled:
            pf = {name: A.fit_model(name, d, n_starts=a.starts, pooled=True, seed=a.seed + k)
                  for k, name in enumerate(fits)}
            json.dump(pf, open(p("fits_pooled.json"), "w"), indent=1)
            t, v = A.h3_decision(pf, d, "seq_id", crit)
            t.to_csv(p("robust_pooled.csv"), index=False)
            print(f"5. no random intercept: {v}  (min z {t.z.min():.2f})")

    elif a.step == "conclude":
        c = A.conclude(a.out, rules)
        print(json.dumps(c, indent=2, ensure_ascii=False))
        if not c["complete"]:
            print("\nNOT FINAL: run the missing robustness checks first:", ", ".join(c["robustness_files_missing"]))

    elif a.step == "ppc":
        m = pd.read_csv(p("matches.csv"), dtype={"session": str})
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
