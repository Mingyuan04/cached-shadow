"""Exploratory, not registered: three follow-up analyses after the Aim 1 results.

  params   the fitted parameters of every model (from OUT/fits.json), sigma included
  noproto  refit the prediction cache and its three closest competitors without one
           paper (default Proto), with the registered number of starts and nodes,
           and redo the H3 statistic: does leaving the paper out change eta, and why
           does the matched comparison fall?
  gamma    the prediction cache plus one parameter, gamma, a separate weight on the
           cached horizon:  logit = beta * dU(p, H) + b + gamma * (H - ET).
           gamma = 0 is the registered model. Fitted on the confirmatory sample, then
           simulated on the real design to see whether it closes the effect-size gap
           (H1 slope 0.19 predicted vs 0.80 observed). Post hoc: its result may inform
           the Aim 2 preregistration, never the Aim 1 conclusion.

Reads OUT/matches.csv and OUT/fits.json. Writes OUT/explore_params.csv,
OUT/explore_noproto.csv, OUT/explore_gamma.json and OUT/explore_gamma_ppc.csv.

Usage (from the repo root):
  python aim1/explore_more.py --out out                    # all three parts
  python aim1/explore_more.py --out out --parts gamma --sims 100
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aim1_tools as A  # noqa: E402

H = A.H
GAMMA = "prediction_cache_gamma"


def _pc_gamma():
    def init(th, ctx):
        return {"p": np.full(ctx["n"], th[3]), "H": ctx["ET"].astype(float).copy()}

    def logit(th, st, ctx):
        return th[0] * H._dU(st["p"], st["H"], ctx) + th[1] + th[5] * (st["H"] - ctx["ET"])

    def update(th, st, ob, ctx):
        return {"p": st["p"] + th[2] * (ob["o"] - st["p"]), "H": st["H"] + th[4] * (ob["L"] - st["H"])}
    return init, logit, update


H.MODELS[GAMMA] = (_pc_gamma(), [(0, 10), (-10, 10), (0, 1), (.01, .99), (0, 1), (-5, 5)])
H.GEN[GAMMA] = list(H.GEN[A.PC]) + [0.0]
H.NEUTRAL[GAMMA] = list(H.NEUTRAL[A.PC]) + [0.0]
A.START_RANGES[GAMMA] = list(A.START_RANGES[A.PC]) + [(-1.0, 1.0)]
A.PARAM_NAMES[GAMMA] = list(A.PARAM_NAMES[A.PC]) + ["gamma"]


def params_table(fits):
    rows = []
    for name, f in fits.items():
        row = {"model": name, "nll": f["nll"], "bic": f["bic"], "sigma": f["x"][-1]}
        row.update(dict(zip(A.param_names(name), f["x"][:-1])))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="params,noproto,gamma")
    ap.add_argument("--focus-paper", default="Proto")
    ap.add_argument("--sims", type=int, default=50, help="simulated data sets for the gamma model")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    p = lambda f: os.path.join(a.out, f)
    parts = a.parts.split(",")
    rules = A.load_rules(None)
    starts, nodes = rules["starts"], rules["quadrature_nodes"]

    m = pd.read_csv(p("matches.csv"), dtype={"session": str})
    fits = json.load(open(p("fits.json")))
    d = A.to_model_arrays(m)

    if "params" in parts:
        t = params_table(fits)
        t.to_csv(p("explore_params.csv"), index=False)
        print("== Fitted parameters (confirmatory sample)")
        print(t.round(4).to_string(index=False))

    if "noproto" in parts:
        t0 = time.time()
        keep = np.array([a.focus_paper.lower() not in str(x).lower() for x in d["paper"]])
        if keep.all():
            print(f"\n== noproto: no paper matches '{a.focus_paper}', skipped")
        else:
            dd = A.subset(d, keep)
            names = [A.PC, "value_plus", "value_cache", "planner"]
            sub = {}
            for k, name in enumerate(names):
                f = fits[name]
                sub[name] = A.fit_model(name, dd, n_starts=starts, Q=f["Q"], seed=a.seed + k, x0_list=[f["x"]])
            t, verdict = A.h3_decision(sub, dd, "seq_id", rules["h3_z_critical"])
            rows = []
            for name in names:
                full, part = fits[name], sub[name]
                for pn, v_full, v_part in zip(A.param_names(name) + ["sigma"], full["x"], part["x"]):
                    rows.append({"model": name, "parameter": pn, "full_sample": v_full,
                                 f"without_{a.focus_paper}": v_part})
            pt = pd.DataFrame(rows)
            pt.to_csv(p("explore_noproto.csv"), index=False)
            print(f"\n== Refit without {a.focus_paper} ({int(keep.sum())} of {len(keep)} subjects; "
                  f"{starts} starts, {nodes} nodes; {time.time() - t0:.0f} s)")
            print(pt.round(4).to_string(index=False))
            print("\nH3 statistic without it (prediction cache vs each refitted competitor):")
            print(t.round(3).to_string(index=False))

    if "gamma" in parts:
        t0 = time.time()
        pc = fits[A.PC]
        x0 = list(pc["x"][:-1]) + [0.0] + [pc["x"][-1]]
        fg = A.fit_model(GAMMA, d, n_starts=starts, Q=pc["Q"], seed=a.seed, x0_list=[x0])
        lr = 2 * (pc["nll"] - fg["nll"])
        info = {"theta": dict(zip(A.param_names(GAMMA), fg["x"][:-1])), "sigma": fg["x"][-1],
                "nll": fg["nll"], "bic": fg["bic"], "nll_pc": pc["nll"], "bic_pc": pc["bic"],
                "dBIC_pc_minus_gamma": pc["bic"] - fg["bic"], "LR": lr}
        json.dump({**info, "x": fg["x"]}, open(p("explore_gamma.json"), "w"), indent=1)
        print(f"\n== Prediction cache + gamma ({time.time() - t0:.0f} s)")
        print("parameters:", {k: round(v, 4) for k, v in info["theta"].items()}, " sigma", round(info["sigma"], 3))
        print(f"BIC {fg['bic']:.2f} vs prediction cache {pc['bic']:.2f}  "
              f"(dBIC = {info['dBIC_pc_minus_gamma']:.2f}, positive = gamma model better); LR = {lr:.2f}")
        sims = A.ppc_simulated({GAMMA: fg, A.PC: pc}, m, n_sims=a.sims, seed=a.seed)
        sims.to_csv(p("explore_gamma_ppc.csv"), index=False)
        s = A.ppc_summary(sims, A.h1_estimate(m))
        print(f"\nSimulated H1/H2 slopes ({a.sims} data sets each) against the observed ones:")
        print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
