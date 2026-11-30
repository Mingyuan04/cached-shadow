"""Registered exploratory analysis (Aim 1 preregistration, "Exploratory analysis"):
an aspiration model whose aspiration level is updated after each match from the
average payoff per round, after Karandikar, Mookherjee, Ray & Vega-Redondo (1998).

Model "aspiration_updating" (theta = alpha, beta, lambda, A0, nu; plus sigma):
    z_m       = alpha + beta * (delta - delta_RD) + e_m              (+ random intercept)
    e_{m+1}   = e_m + lambda * (2 c_m - 1) * (V_m - A_m * L_m)
    A_{m+1}   = A_m + nu * (V_m / L_m - A_m),       A_1 = A0
nu = 0 is the registered aspiration model (model 7). V is the total normalized
payoff of the match (mutual C = 1, mutual D = 0 per round), as in model 7.
The registration fixes no bounds for this model; we use model 7's bounds plus
nu in [0, 1].

Estimation follows the registered procedure (fit_with_checks: 10 starts, 40 nodes,
escalation if a check fails). Starts: the model-7 fit with nu = 0, 0.1 and 0.5,
then random starts. We report
  * the fit and its convergence checks,
  * BIC against model 7 and the likelihood-ratio statistic (nu = 0 is on the boundary,
    so the chi-square(1) p value is conservative; halve it for the usual mixture),
  * the H3 statistic of the prediction cache against this model (positive z favours PC),
  * simulated H1/H2 slopes on the real design (same check as the registered PPC).
Exploratory: nothing here changes the H3 conclusion.

Reads OUT/matches.csv and OUT/fits.json. Writes OUT/explore_aspupd.json,
OUT/explore_aspupd_h3.csv and OUT/explore_aspupd_ppc.csv (aggregate numbers only).

Usage (from the repo root):
  python aim1/explore_aspiration_update.py --out out
  python aim1/explore_aspiration_update.py --out out --sims 100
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
NEW = "aspiration_updating"
BASE = "aspiration"


def _aspiration_updating():
    def init(th, ctx):
        return {"e": np.zeros(ctx["n"]), "A": np.full(ctx["n"], float(th[3]))}

    def logit(th, st, ctx):
        return th[0] + th[1] * ctx["drd"] + st["e"]

    def update(th, st, ob, ctx):
        e = st["e"] + th[2] * (2 * ob["c"] - 1) * (ob["V"] - st["A"] * ob["L"])
        A_new = st["A"] + th[4] * (ob["V"] / ob["L"] - st["A"])
        return {"e": e, "A": A_new}
    return init, logit, update


H.MODELS[NEW] = (_aspiration_updating(), list(H.MODELS[BASE][1]) + [(0, 1)])
H.GEN[NEW] = list(H.GEN[BASE]) + [0.1]
H.NEUTRAL[NEW] = list(H.NEUTRAL[BASE]) + [0.1]
A.START_RANGES[NEW] = list(A.START_RANGES[BASE]) + [(0.0, 0.5)]
A.PARAM_NAMES[NEW] = list(A.PARAM_NAMES[BASE][:3]) + ["A0", "nu"]


def fit_new(d, base_fit, rules, seed):
    """Registered procedure, but with warm starts from the model-7 fit."""
    xb = list(base_fit["x"][:-1])
    sig = base_fit["x"][-1]
    x0 = [xb + [nu, sig] for nu in (0.0, 0.1, 0.5)]
    f = A.fit_model(NEW, d, n_starts=rules["starts"], Q=rules["quadrature_nodes"], seed=seed, x0_list=x0)
    chk = A.convergence_checks(f, rules)
    stage = f"{rules['starts']} starts, {rules['quadrature_nodes']} nodes"
    if not chk["passed"]:                       # registered escalation
        f2 = A.fit_model(NEW, d, n_starts=rules["escalation_starts"], Q=rules["escalation_nodes"],
                         seed=seed + 1000, x0_list=x0 + [list(f["x"])])
        chk2 = A.convergence_checks(f2, rules)
        f, chk, stage = f2, chk2, f"{rules['escalation_starts']} starts, {rules['escalation_nodes']} nodes"
        if not chk["passed"]:
            fn = A.nelder_mead_from(f, d)
            chk_n = A.convergence_checks(fn, rules)
            if chk_n["passed"] or fn["nll"] < f["nll"]:
                f, chk, stage = fn, chk_n, "Nelder-Mead from the best point"
    f["convergence"] = {"converged": bool(chk["passed"]), "mode": rules["convergence_mode"],
                        "final_stage": stage, "final": chk}
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rules", default=None, help="registered_rules.json (default: the one in aim1/)")
    ap.add_argument("--sims", type=int, default=50, help="simulated data sets for the H1/H2 check")
    ap.add_argument("--seed", type=int, default=23)
    a = ap.parse_args()
    p = lambda f: os.path.join(a.out, f)
    rules = A.load_rules(a.rules)

    m = pd.read_csv(p("matches.csv"), dtype={"session": str})
    fits = json.load(open(p("fits.json")))
    d = A.to_model_arrays(m)

    t0 = time.time()
    f = fit_new(d, fits[BASE], rules, a.seed)
    base, pc = fits[BASE], fits[A.PC]
    lr = 2 * (base["nll"] - f["nll"])
    from scipy.stats import chi2
    p_chi = float(chi2.sf(max(lr, 0.0), 1))
    info = {"model": NEW, "theta": dict(zip(A.param_names(NEW), f["x"][:-1])), "sigma": f["x"][-1],
            "nll": f["nll"], "bic": f["bic"], "k": f["k"], "n_obs": f["n_obs"],
            "convergence": f["convergence"], "starts_within_0.01": f["starts_within_0.01"],
            "bic_aspiration": base["bic"], "dBIC_aspiration_minus_new": base["bic"] - f["bic"],
            "LR_vs_aspiration": lr, "p_chi2_1": p_chi, "p_boundary_mixture": p_chi / 2,
            "bic_pc": pc["bic"], "dBIC_new_minus_pc": f["bic"] - pc["bic"], "x": f["x"]}
    print(f"== {NEW} ({time.time() - t0:.0f} s)")
    print("parameters:", {k: round(v, 4) for k, v in info["theta"].items()}, " sigma", round(info["sigma"], 3))
    print("converged:", f["convergence"]["converged"], "| stage:", f["convergence"]["final_stage"],
          "| at bound:", f["convergence"]["final"]["at_bound"],
          "| starts at best:", f["convergence"]["final"]["starts_at_best"])
    print(f"BIC {f['bic']:.2f}; model 7 (aspiration) {base['bic']:.2f}  "
          f"(dBIC = {info['dBIC_aspiration_minus_new']:.2f}, positive = updating better); "
          f"LR = {lr:.2f}, p (chi2_1) = {p_chi:.3g}, boundary-mixture p = {p_chi / 2:.3g}")

    t, _ = A.h3_decision({A.PC: pc, NEW: f}, d, "seq_id", rules["h3_z_critical"])
    t.to_csv(p("explore_aspupd_h3.csv"), index=False)
    print("\nH3 statistic, prediction cache vs this model (exploratory; positive z favours PC):")
    print(t.round(3).to_string(index=False))
    info["h3_z"] = float(t["z"].iloc[0])

    if a.sims > 0:
        t1 = time.time()
        sims = A.ppc_simulated({NEW: f}, m, n_sims=a.sims, seed=a.seed)
        s = A.ppc_summary(sims, A.h1_estimate(m))
        s.to_csv(p("explore_aspupd_ppc.csv"), index=False)
        print(f"\nSimulated H1/H2 slopes ({a.sims} data sets, {time.time() - t1:.0f} s) against the observed ones:")
        print(s.round(3).to_string(index=False))
    json.dump(info, open(p("explore_aspupd.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
