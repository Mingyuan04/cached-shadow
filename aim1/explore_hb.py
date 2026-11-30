"""Registered exploratory analysis (Aim 1 preregistration, "Exploratory analysis"):
hierarchical Bayesian versions of the models with participant-level learning
rates, after a parameter-recovery check. If they disagree with the main analysis,
the disagreement is reported. Nothing here changes the H3 conclusion.

What is hierarchical (participant level) in each model
  planner            kappa_i (belief learning rate)
  prediction_cache   kappa_i and eta_i (horizon learning rate)
  value_plus         kappa_i
  value_cache        alpha_i (weight on the realized length)
  fkr_norm/fkr_rawT  lambda_i (reinforcement rate)
  aspiration         lambda_i
Rates in [0, 1] are logit-normal, logit(r_i) = mu + sd * z_i; reinforcement rates are
log-normal, log(lambda_i) = mu + sd * z_i (non-centred). Every model keeps the participant
random intercept, b_i = sigma * u_i, u_i ~ N(0, 1). The other parameters are population
level. The likelihood is exactly the one of the main analysis (first-round choices only),
with the participant intercept sampled instead of integrated by quadrature.

Priors (weakly informative, fixed here before fitting the real data):
  beta ~ HalfNormal(3), b ~ N(0, 3), p0 ~ Beta(2, 2), lambda (value_plus) ~ HalfNormal(0.5)
  a0 ~ N(0, 3), lambda (value_cache) ~ HalfNormal(1)
  alpha ~ N(0, 3), beta (FKR) ~ N(0, 5), A ~ N(0.25, 1)
  sigma ~ HalfNormal(3); mu of a [0, 1] rate ~ N(logit of the ML estimate's ballpark, 1.5);
  mu of a reinforcement rate ~ N(-3.5, 1.5); sd of any rate ~ HalfNormal(1)

Parts
  recovery  Simulate the prediction cache with participant-level kappa_i and eta_i on the
            real design (sessions, sizes, payoffs and length sequences), at values close
            to the ML fit, refit it, and report how well the population parameters and
            the eta_i are recovered. Run this first; the registration asks for it.
  fit       Fit the chosen models to the confirmatory sample and compare them with
            PSIS-LOO over participants (leave one participant out). Each participant is
            scored by the predictive density of a new participant: the participant-level
            intercept and rates are integrated out by Monte Carlo (--mc-draws) at thinned
            posterior draws of the population parameters (--loo-draws). Scoring with the
            participant's own sampled parameters instead makes PSIS unreliable (most
            Pareto k above 0.7 in our tests), so it is not used. The comparison with
            the prediction cache is also given as a registered-style z: participant-level
            elpd differences summed within length sequences, with the same cluster-robust
            SE as H3 (positive z favours the prediction cache).

Outputs (aggregate numbers only; nothing per participant is written):
  OUT/hb_recovery.json, OUT/hb_recovery.csv
  OUT/hb_<model>_summary.csv   population parameters: mean, sd, 5%, 95%, r_hat, ess
  OUT/hb_rates.csv             quantiles of participants' posterior-mean rates
  OUT/hb_compare.csv           elpd_loo, SE, Pareto-k counts, difference from PC, z
  OUT/hb_diagnostics.json      divergences, max r_hat, min ess, run times
  OUT/hb_rhat_participants.csv how many participants have participant-level sites with a
                               high r_hat, and how they differ (aggregate only)
  (all file names take the --tag suffix)

Sensitivity variant (not in the registration's wording, labelled as such):
  --pop-rates kappa   fits the belief learning rate at the population level, keeping the
                      participant-level horizon rate eta. Use when participant-level kappa
                      is multimodal (chains settle in different modes; r_hat >> 1).
  OUT/hb_<model>_popdraws.npz  posterior draws of the population parameters (for --reuse)

Requires: pip install numpyro jax arviz   (CPU is fine)

Usage (from the repo root):
  python aim1/explore_hb.py --out out --parts recovery
  python aim1/explore_hb.py --out out --parts fit
  python aim1/explore_hb.py --out out --parts fit --models prediction_cache,value_plus,planner
  python aim1/explore_hb.py --out out --parts recovery --quick     # smoke test, minutes
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import numpyro
numpyro.set_host_device_count(min(4, os.cpu_count() or 1))
import jax                                  # noqa: E402
import jax.numpy as jnp                     # noqa: E402
import numpyro.distributions as dist        # noqa: E402
from numpyro.diagnostics import summary as np_summary     # noqa: E402
from numpyro.infer import MCMC, NUTS, init_to_median     # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aim1_tools as A  # noqa: E402

PC = A.PC
ALL = ["prediction_cache", "planner", "value_plus", "value_cache", "fkr_norm", "fkr_rawT", "aspiration"]
HIER = {"planner": ["kappa"], "prediction_cache": ["kappa", "eta"], "value_plus": ["kappa"],
        "value_cache": ["alpha"], "fkr_norm": ["lambda"], "fkr_rawT": ["lambda"], "aspiration": ["lambda"]}
MU_LOC = {"kappa": -1.7, "eta": -2.7, "alpha": 0.0, "lambda": -3.5}     # prior centres of mu
LOGNORMAL = {"lambda"}                       # reinforcement rates are log-normal; the rest logit-normal


# ------------------------------------------------------------------ data
def jax_data(d):
    f = lambda x: jnp.asarray(np.asarray(x, dtype=np.float32))
    return {"c": f(d["c1"].T), "o": f(d["o1"].T), "L": f(d["L"].T), "V": f(d["V"].T),
            "Vr": f(d["Vr"].T), "mask": f(d["mask"].T),
            "ET": f(d["ET"]), "g": f(d["g"]), "l": f(d["l"]), "drd": f(d["drd"])}


# ------------------------------------------------------------------ models
POP = {   # population-level sites of each model (besides sigma and the mu_/sd_ of its rates)
    "planner": ["beta", "b", "p0"], "prediction_cache": ["beta", "b", "p0"],
    "value_plus": ["beta", "b", "p0", "lambda"], "value_cache": ["a0", "lambda"],
    "fkr_norm": ["alpha", "beta"], "fkr_rawT": ["alpha", "beta"], "aspiration": ["alpha", "beta", "A"]}


def _to_rate(name, mu, sd, z):
    x = mu + sd * z
    return jnp.exp(x) if name in LOGNORMAL else jax.nn.sigmoid(x)


def core_ll(model, th, sj, D):
    """Participant log-likelihoods (N,). th: population values (scalars), including
    sigma, mu_<rate>, sd_<rate>; sj: participant-level standard-normal draws u and z_<rate>."""
    ET, g, l = D["ET"], D["g"], D["l"]
    N = ET.shape[0]
    rint = th["sigma"] * sj["u"]
    r = {n: _to_rate(n, th[f"mu_{n}"], th[f"sd_{n}"], sj[f"z_{n}"]) for n in HIER[model]}
    r.update({n: th[n] for n in RATE_NAMES if n in th})          # population-level rates
    xs = (D["c"], D["o"], D["L"], D["V"], D["Vr"], D["mask"])

    if model in ("planner", "prediction_cache", "value_plus"):
        beta, b, p0 = th["beta"], th["b"], th["p0"]
        kappa, eta = r["kappa"], r.get("eta")
        lam = th["lambda"] if model == "value_plus" else 0.0

        def step(st, x):
            p, Hh, S = st
            c, o, L, V, Vr, mk = x
            Huse = Hh if model == PC else ET
            z = beta * (p * (Huse - 1 - g) - (1 - p) * l) + b + rint + lam * S
            ll = mk * (c * z - jax.nn.softplus(z))
            p2 = p + kappa * (o - p)
            H2 = Hh + eta * (L - Hh) if model == PC else Hh
            S2 = S + (o == 1) * (L - ET) if model == "value_plus" else S
            return (p2, H2, S2), ll
        init = (jnp.ones(N) * p0, ET, jnp.zeros(N))

    elif model == "value_cache":
        a0, lam, alpha = th["a0"], th["lambda"], r["alpha"]

        def step(st, x):
            (Dv,) = st
            c, o, L, V, Vr, mk = x
            z = a0 + lam * Dv + rint
            ll = mk * (c * z - jax.nn.softplus(z))
            pc = o == 1
            dl = jnp.where(pc, L - 1 - g, -l)
            de = jnp.where(pc, ET - 1 - g, -l)
            return (Dv + alpha * dl + (1 - alpha) * de,), ll
        init = (jnp.zeros(N),)

    else:                                       # fkr_norm, fkr_rawT, aspiration
        alpha, beta, lam = th["alpha"], th["beta"], r["lambda"]
        Asp = th["A"] if model == "aspiration" else 0.0
        drd = D["drd"]

        def step(st, x):
            (e,) = st
            c, o, L, V, Vr, mk = x
            z = alpha + beta * drd + e + rint
            ll = mk * (c * z - jax.nn.softplus(z))
            pay = Vr if model == "fkr_rawT" else V - Asp * L
            return (e + mk * lam * (2 * c - 1) * pay,), ll
        init = (jnp.zeros(N),)

    _, ll = jax.lax.scan(step, init, xs)
    return ll.sum(0)


PRIORS = {"beta": dist.HalfNormal(3.0), "b": dist.Normal(0.0, 3.0), "p0": dist.Beta(2.0, 2.0),
          "a0": dist.Normal(0.0, 3.0), "alpha": dist.Normal(0.0, 3.0), "A": dist.Normal(0.25, 1.0)}


RATE_NAMES = ("kappa", "eta")


def apply_pop_rates(names):
    """--pop-rates: move these rates from the participant to the population level."""
    for n in names:
        if n not in RATE_NAMES:
            raise SystemExit(f"--pop-rates accepts {RATE_NAMES}, not {n}")
        for model in HIER:
            if n in HIER[model]:
                HIER[model] = [x for x in HIER[model] if x != n]
                POP[model] = POP[model] + [n]


def _prior(model, name):
    if name in RATE_NAMES:
        return dist.Beta(1.0, 1.0)
    if name == "lambda":
        return dist.HalfNormal(0.5 if model == "value_plus" else 1.0)
    if name == "beta" and model in ("fkr_norm", "fkr_rawT", "aspiration"):
        return dist.Normal(0.0, 5.0)
    return PRIORS[name]


def make_model(model):
    def fn(D):
        N = D["ET"].shape[0]
        th = {"sigma": numpyro.sample("sigma", dist.HalfNormal(3.0))}
        for name in POP[model]:
            th[name] = numpyro.sample(name, _prior(model, name))
        sj = {"u": numpyro.sample("u", dist.Normal(0.0, 1.0).expand([N]))}
        for n in HIER[model]:
            th[f"mu_{n}"] = numpyro.sample(f"mu_{n}", dist.Normal(MU_LOC[n], 1.5))
            th[f"sd_{n}"] = numpyro.sample(f"sd_{n}", dist.HalfNormal(1.0))
            sj[f"z_{n}"] = numpyro.sample(f"z_{n}", dist.Normal(0.0, 1.0).expand([N]))
        ll_subj = core_ll(model, th, sj, D)
        numpyro.factor("loglik", ll_subj.sum())
    return fn


def integrated_ll(model, s, D, n_draws, K, seed):
    """Participant log-likelihoods with the participant-level quantities integrated out
    (Monte Carlo, K draws from the population distribution), at n_draws thinned posterior
    draws of the population parameters: (n_draws, N). This is the predictive density of a
    held-out participant, the quantity leave-one-participant-out should score."""
    pop_names = ["sigma"] + POP[model] + [f"{a}_{n}" for n in HIER[model] for a in ("mu", "sd")]
    flat = {k: np.asarray(s[k]).reshape(-1) for k in pop_names}
    S = len(flat["sigma"])
    idx = np.linspace(0, S - 1, min(n_draws, S)).astype(int)
    th_all = {k: jnp.asarray(v[idx], dtype=jnp.float32) for k, v in flat.items()}
    N = D["ET"].shape[0]
    keys = ["u"] + [f"z_{n}" for n in HIER[model]]

    def one(args):
        th, key = args
        draws = jax.random.normal(key, (len(keys), K, N))
        sjK = {k: draws[j] for j, k in enumerate(keys)}
        llK = jax.vmap(lambda sj: core_ll(model, th, sj, D))(sjK)       # (K, N)
        return jax.scipy.special.logsumexp(llK, axis=0) - jnp.log(K)

    ks = jax.random.split(jax.random.PRNGKey(seed), len(idx))
    out = jax.lax.map(one, (th_all, ks))
    return np.asarray(out, float)


def run_mcmc(model, D, a, seed):
    kern = NUTS(make_model(model), target_accept_prob=a.target_accept, init_strategy=init_to_median(num_samples=15))
    mc = MCMC(kern, num_warmup=a.warmup, num_samples=a.samples, num_chains=a.chains,
              chain_method="parallel" if jax.local_device_count() >= a.chains else "sequential",
              progress_bar=not a.no_progress)
    t0 = time.time()
    mc.run(jax.random.PRNGKey(seed), D)
    s = jax.device_get(mc.get_samples(group_by_chain=True))
    secs = time.time() - t0
    div = int(np.asarray(mc.get_extra_fields(group_by_chain=True)["diverging"]).sum())
    return s, div, secs


def population_summary(s):
    keep = {k: np.asarray(v) for k, v in s.items() if np.asarray(v).ndim == 2}   # (chain, draw) scalars
    sm = np_summary(keep, prob=0.90, group_by_chain=True)
    rows = []
    for k, v in sm.items():
        rows.append({"parameter": k, "mean": float(v["mean"]), "sd": float(v["std"]),
                     "q5": float(v["5.0%"]), "q95": float(v["95.0%"]),
                     "r_hat": float(v["r_hat"]), "ess": float(v["n_eff"])})
    for k in list(keep):                     # population medians of the rates on their own scale
        if k.startswith("mu_"):
            name = k[3:]
            mu = keep[k].ravel()
            r = np.exp(mu) if name in LOGNORMAL else 1 / (1 + np.exp(-mu))
            rows.append({"parameter": f"median_{name}", "mean": float(r.mean()), "sd": float(r.std()),
                         "q5": float(np.quantile(r, .05)), "q95": float(np.quantile(r, .95)),
                         "r_hat": np.nan, "ess": np.nan})
    return pd.DataFrame(rows)


def subject_rate_means(s, name):
    mu, sd, z = (np.asarray(s[f"mu_{name}"]), np.asarray(s[f"sd_{name}"]), np.asarray(s[f"z_{name}"]))
    x = mu[..., None] + sd[..., None] * z
    r = np.exp(x) if name in LOGNORMAL else 1 / (1 + np.exp(-x))
    return r.reshape(-1, r.shape[-1]).mean(0), r.reshape(-1, r.shape[-1])


def max_rhat_min_ess(s, D=None, model=""):
    """Max r_hat and min ess over all sites. With D: also an aggregate table of how many
    participants have a participant-level site with a high r_hat, and how the flagged
    participants differ (cooperation rate, matches, posterior mean of the rate)."""
    sites = {k: np.asarray(v) for k, v in s.items() if k != "ll_subj"}
    sm = np_summary(sites, group_by_chain=True)
    rh = [np.nanmax(np.asarray(v["r_hat"])) for v in sm.values()]
    es = [np.nanmin(np.asarray(v["n_eff"])) for v in sm.values()]
    rows = []
    if D is not None:
        c, mk = np.asarray(D["c"]), np.asarray(D["mask"])
        coop = (c * mk).sum(0) / np.maximum(mk.sum(0), 1)
        nm = mk.sum(0)
        for k, v in sm.items():
            r = np.asarray(v["r_hat"])
            if r.ndim != 1 or len(r) != len(coop):
                continue
            for thr in (1.01, 1.05, 1.1):
                f = r > thr
                row = {"model": model, "site": k, "threshold": thr, "n_flagged": int(f.sum()),
                       "n_participants": len(r),
                       "coop_flagged": float(coop[f].mean()) if f.any() else np.nan,
                       "coop_others": float(coop[~f].mean()),
                       "matches_flagged": float(nm[f].mean()) if f.any() else np.nan,
                       "matches_others": float(nm[~f].mean()),
                       "share_flagged_all_C_or_all_D": float(np.mean((coop[f] == 0) | (coop[f] == 1))) if f.any() else np.nan}
                name = k[2:] if k.startswith("z_") else None
                if name and f"mu_{name}" in s and f.any():
                    x = (np.asarray(s[f"mu_{name}"])[..., None] + np.asarray(s[f"sd_{name}"])[..., None] * np.asarray(s[k]))
                    rate = np.exp(x) if name in LOGNORMAL else 1 / (1 + np.exp(-x))
                    per_chain = rate.mean(1)[:, f]                   # (chain, flagged)
                    row["rate_chain_spread_median"] = float(np.median(per_chain.max(0) - per_chain.min(0)))
                rows.append(row)
    return float(np.nanmax(rh)), float(np.nanmin(es)), pd.DataFrame(rows)


# ------------------------------------------------------------------ LOO
def loo_pointwise(ll_cdn):
    """PSIS-LOO over participants. ll_cdn: (chain, draw, N) participant log-likelihoods."""
    import arviz as az
    post = {"dummy": np.zeros(ll_cdn.shape[:2])}
    if int(az.__version__.split(".")[0]) >= 1:            # arviz 1.x: one dict of groups
        idata = az.from_dict({"posterior": post, "log_likelihood": {"subj": ll_cdn}})
    else:                                                 # arviz 0.x: groups as keywords
        idata = az.from_dict(posterior=post, log_likelihood={"subj": ll_cdn})
    r = az.loo(idata, pointwise=True)
    elpd_i = getattr(r, "elpd_i", None)
    if elpd_i is None:
        elpd_i = r.loo_i
    return np.asarray(elpd_i, float).ravel(), np.asarray(r.pareto_k, float).ravel()


def waic_pointwise(ll_cdn):
    ll = ll_cdn.reshape(-1, ll_cdn.shape[-1]).astype(float)
    mx = ll.max(0)
    lppd = mx + np.log(np.exp(ll - mx).mean(0))
    return lppd - ll.var(0, ddof=1)


def cluster_z(diff_i, cluster):
    """Registered H3 form: sum of differences / cluster-robust SE of the sum."""
    Dg = pd.Series(diff_i).groupby(np.asarray(cluster)).sum().to_numpy()
    G = len(Dg)
    se = np.sqrt(G / (G - 1) * ((Dg - Dg.mean()) ** 2).sum())
    return float(diff_i.sum() / se), G


# ------------------------------------------------------------------ recovery
TRUE = {"beta": 1.376, "b": -0.681, "p0": 0.298, "sigma": 2.986,
        "mu_kappa": float(np.log(0.133 / 0.867)), "sd_kappa": 0.5,
        "mu_eta": float(np.log(0.0682 / 0.9318)), "sd_eta": 0.8}


def simulate_pc_hier(m, rng):
    """Prediction cache with participant-level kappa_i and eta_i on the real design."""
    frames, truth = [], {}
    for s in A.design_from_matches(m):
        n = int(s["n"]) + int(s["n"]) % 2
        kap = 1 / (1 + np.exp(-(TRUE["mu_kappa"] + TRUE["sd_kappa"] * rng.standard_normal(n))))
        eta = 1 / (1 + np.exp(-(TRUE["mu_eta"] + TRUE["sd_eta"] * rng.standard_normal(n))))
        th = [TRUE["beta"], TRUE["b"], kap, TRUE["p0"], eta]
        r = A.simulate_rounds(PC, th, TRUE["sigma"], rng, [s])
        idx = r["subject"].str[1:].astype(int)
        r["subject"] = str(s["session"]) + "_" + r["subject"]
        for sid, i in zip(r["subject"], idx):
            truth[sid] = (kap[i], eta[i])
        frames.append(r)
    mm, _, _ = A.assign_sequences(A.build_matches(pd.concat(frames, ignore_index=True)))
    return mm, truth


def part_recovery(m, a, p):
    rng = np.random.default_rng(a.seed)
    rows, keep = [], {}
    for rep in range(a.reps):
        mm, truth = simulate_pc_hier(m, rng)
        d = A.to_model_arrays(mm)
        s, div, secs = run_mcmc(PC, jax_data(d), a, a.seed + rep)
        pop = population_summary(s).set_index("parameter")
        for k, v in TRUE.items():
            rows.append({"rep": rep, "parameter": k, "true": v, "mean": pop.loc[k, "mean"],
                         "q5": pop.loc[k, "q5"], "q95": pop.loc[k, "q95"],
                         "covered": bool(pop.loc[k, "q5"] <= v <= pop.loc[k, "q95"]), "r_hat": pop.loc[k, "r_hat"]})
        res = {"divergences": div, "seconds": secs}
        for j, name in enumerate(["kappa", "eta"]):
            tru = np.array([truth[sid][j] for sid in d["subject"]])
            mean_i, draws = subject_rate_means(s, name)
            lo, hi = np.quantile(draws, .05, axis=0), np.quantile(draws, .95, axis=0)
            res[f"{name}_corr_true_vs_postmean"] = float(np.corrcoef(tru, mean_i)[0, 1])
            res[f"{name}_spearman"] = float(pd.Series(tru).corr(pd.Series(mean_i), method="spearman"))
            res[f"{name}_coverage90"] = float(np.mean((tru >= lo) & (tru <= hi)))
            res[f"{name}_shrinkage_sd_ratio"] = float(np.std(mean_i) / np.std(tru))
        keep[rep] = res
        print(f"\n== recovery rep {rep}: {secs:.0f} s, {div} divergences")
        print(pd.DataFrame([r for r in rows if r["rep"] == rep]).round(3).to_string(index=False))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()})
    pd.DataFrame(rows).to_csv(p("hb_recovery.csv"), index=False)
    json.dump({"true": TRUE, "reps": keep, "settings": vars(a)}, open(p("hb_recovery.json"), "w"), indent=1, default=str)


# ------------------------------------------------------------------ real fit
def part_fit(m, a, p):
    d = A.to_model_arrays(m)
    D = jax_data(d)
    models = [x for x in a.models.split(",") if x]
    if PC not in models:
        models = [PC] + models
    loo, waic, diag, rates, summaries, rhat_tables = {}, {}, {}, [], [], []
    for k, model in enumerate(models):
        cache = p(f"hb_{model}_popdraws{a.tag}.npz")
        if a.reuse and os.path.exists(cache):
            z = np.load(cache, allow_pickle=True)
            s = {kk: z[kk] for kk in z.files if kk != "_meta"}
            div, secs = int(z["_meta"][0]), float(z["_meta"][1])
            print(f"\n(reusing {cache})")
        else:
            s, div, secs = run_mcmc(model, D, a, a.seed + 100 + k)
            np.savez(cache, _meta=np.array([div, secs]),
                     **{kk: np.asarray(v) for kk, v in s.items() if np.asarray(v).ndim == 2})
        pop = population_summary(s)
        pop.insert(0, "model", model)
        pop.to_csv(p(f"hb_{model}_summary{a.tag}.csv"), index=False)
        summaries.append(pop)
        rh, es, rt = max_rhat_min_ess(s, D, model)     # with --reuse: population parameters only
        rhat_tables.append(rt)
        ll = integrated_ll(model, s, D, a.loo_draws, a.mc_draws, a.seed + 500 + k)[None]   # (1, draws, N)
        loo[model] = loo_pointwise(ll)
        waic[model] = waic_pointwise(ll)
        diag[model] = {"divergences": div, "max_r_hat": rh, "min_ess": es, "seconds": secs}
        for name in HIER[model]:
            if f"z_{name}" not in s:
                continue
            mean_i, _ = subject_rate_means(s, name)
            q = np.quantile(mean_i, [.05, .25, .5, .75, .95])
            rates.append({"model": model, "rate": name, "q05": q[0], "q25": q[1], "median": q[2],
                          "q75": q[3], "q95": q[4], "share_below_0.01": float(np.mean(mean_i < 0.01))})
        print(f"\n== {model}: {secs:.0f} s, {div} divergences, max r_hat {rh:.3f}, min ess {es:.0f}")
        print(pop.drop(columns="model").round(4).to_string(index=False))
        del s
    rows = []
    for model in models:
        e, kk = loo[model]
        row = {"model": model, "elpd_loo": float(e.sum()), "se": float(np.sqrt(len(e) * e.var())),
               "pareto_k_gt_0.7": int((kk > 0.7).sum()), "pareto_k_gt_1": int((kk > 1).sum()),
               "elpd_waic": float(waic[model].sum())}
        if model != PC:
            diff = loo[PC][0] - e
            row["diff_pc_minus_model"] = float(diff.sum())
            row["se_diff_participants"] = float(np.sqrt(len(diff) * diff.var()))
            row["z_by_sequence"], row["clusters"] = cluster_z(diff, d["seq_id"])
            wd = waic[PC] - waic[model]
            row["diff_waic"] = float(wd.sum())
            row["z_by_sequence_waic"] = cluster_z(wd, d["seq_id"])[0]
        rows.append(row)
    cmp_ = pd.DataFrame(rows)
    cmp_.to_csv(p(f"hb_compare{a.tag}.csv"), index=False)
    pd.DataFrame(rates).to_csv(p(f"hb_rates{a.tag}.csv"), index=False)
    rt = pd.concat(rhat_tables, ignore_index=True) if rhat_tables else pd.DataFrame()
    rt.to_csv(p(f"hb_rhat_participants{a.tag}.csv"), index=False)
    if len(rt):
        print("\n== Participant-level sites with r_hat above 1.05 (aggregate)")
        print(rt[rt["threshold"] == 1.05].round(3).to_string(index=False))
    json.dump({"diagnostics": diag, "settings": vars(a)}, open(p(f"hb_diagnostics{a.tag}.json"), "w"), indent=1, default=str)
    print("\n== Participant-level rates (quantiles of posterior means across participants)")
    print(pd.DataFrame(rates).round(4).to_string(index=False))
    print("\n== Model comparison (positive diff and z favour the prediction cache)")
    print(cmp_.round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="recovery")
    ap.add_argument("--models", default=",".join(ALL))
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--target-accept", type=float, default=0.9)
    ap.add_argument("--loo-draws", type=int, default=400, help="thinned posterior draws used for LOO")
    ap.add_argument("--mc-draws", type=int, default=256, help="Monte Carlo draws per participant to integrate out participant-level quantities")
    ap.add_argument("--reps", type=int, default=1, help="simulated data sets in the recovery check")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--quick", action="store_true", help="2 chains, 200 + 200 draws: smoke test only")
    ap.add_argument("--no-progress", action="store_true")
    ap.add_argument("--pop-rates", default="", help="comma list of rates (kappa, eta) to fit at population level")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _kappapop")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse saved population draws (hb_<model>_popdraws.npz) instead of refitting")
    a = ap.parse_args()
    if a.pop_rates:
        apply_pop_rates([x for x in a.pop_rates.split(",") if x])
        print("population-level rates:", a.pop_rates, "| participant-level:", HIER)
    if a.quick:
        a.chains, a.warmup, a.samples, a.loo_draws, a.mc_draws = 2, 200, 200, 100, 64
    p = lambda f: os.path.join(a.out, f)
    m = pd.read_csv(p("matches.csv"), dtype={"session": str})
    print(f"JAX devices: {jax.local_device_count()}; chains {a.chains}, warmup {a.warmup}, draws {a.samples}")
    if "recovery" in a.parts:
        part_recovery(m, a, p)
    if "fit" in a.parts:
        part_fit(m, a, p)


if __name__ == "__main__":
    main()
