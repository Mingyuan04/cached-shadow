"""H3 operating characteristics on the meta design (DBF 2018 Table 3, delta > 0,
without DF2011): 7 generating models x 7 fitted models.

Generators add a subject random intercept b_i ~ N(0, SIGMA^2) to the logit of
the first-round choice. Rounds 2..L are played by both partners with FKR's
semi-grim rule (P(C | CC) = .995, P(C | CD or DC) = .355, P(C | DD) = .012),
so total match payoffs, which FKR and aspiration learning need, are realistic.
Partners are re-matched at random every match; each session has its own
sequence of match lengths.

Every fitted model also has a subject random intercept, integrated with
Gauss-Hermite quadrature (analytic gradient for the quadrature part, forward
differences for the model's logits). With --pooled the intercept is fixed at 0.

H3 statistic, prediction cache (PC) against competitor j:
    z_j = (Delta BIC_j / 2) / SE_j,      Delta BIC_j = BIC_j - BIC_PC
SE_j is the cluster-robust SE of the summed log-likelihood difference.
z_session clusters by length sequence (one per session here); z_row clusters
by treatment row (fewer, coarser clusters: conservative).
Rule: support if min_j z_j > 1.645; refute if some z_j < -1.645; else uncertain.

With --share row, all sessions of a treatment row share one length sequence
(then z_session and z_row coincide: the clusters are the rows).

Usage:
  python h3_recovery.py N_PER_GEN OUT_CSV [--sigma S] [--workers W] [--share session|row]
                        [--gens a,b,...] [--fits a,b,...] [--pooled] [--seed K] [--pc-eta E]
                        [--exclude-papers P1,P2] [--params-json fitted.json]
check_h3_models.py compares these model implementations with the repo's.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# ---------------------------------------------------------------- design
ROWS = [  # paper, sessions, subjects, delta, g, l, supergames (DBF 2018 Table 3)
    ("DalBo2005", 1, 42, .75, 1.17, .83, 7), ("DalBo2005", 1, 60, .75, .83, 1.17, 10),
    ("Dreber2008", 1, 28, .75, 2, 2, 21), ("Dreber2008", 1, 22, .75, 1, 1, 27),
    ("AoyagiFrechette2009", 2, 38, .9, .33, .11, 10), ("DuffyOchs2009", 9, 102, .9, 1, 1, 13),
    ("Blonski2011", 1, 20, .5, 2, 2, 11), ("Blonski2011", 2, 40, .75, 2, 2, 11),
    ("Blonski2011", 1, 20, .75, 1, 8, 11), ("Blonski2011", 1, 20, .75, 1, 1, 11),
    ("Blonski2011", 1, 20, .75, .83, .5, 11), ("Blonski2011", 1, 20, .75, .75, 1.25, 11),
    ("Blonski2011", 1, 20, .75, .5, 3.5, 11), ("Blonski2011", 1, 20, .875, 2, 2, 8),
    ("Blonski2011", 1, 20, .875, .5, 3.5, 8), ("FRD2012", 3, 48, .875, .33, .33, 9),
    ("BruttelKamecke2012", 3, 36, .8, 1.17, .83, 20), ("Sherstyuk2013", 4, 56, .75, 1, .25, 29),
    ("KagelSchley2013", 6, 114, .75, 1, .5, 39), ("FrechetteYuksel2014", 3, 60, .75, .4, .4, 12),
    ("DBF2015", 3, 50, .5, 2.57, 1.86, 37), ("DBF2015", 8, 140, .5, .09, .57, 46),
    ("DBF2015", 8, 114, .75, 2.57, 1.86, 25), ("DBF2015", 10, 164, .75, .09, .57, 24),
    ("DBF2015", 10, 168, .9, 2.57, 1.86, 21), ("DBF2015", 2, 36, .95, 2.57, 1.86, 7),
]
T_RAW, P_RAW = 50.0, 25.0            # raw scale for the FKR raw-points version (stylized)
SG_CC, SG_MIX, SG_DD = 0.995, 0.355, 0.012

# ---------------------------------------------------------------- models
# Each model: init(theta, ctx) -> state; logit(theta, st, ctx) -> z (without the
# random intercept); update(theta, st, obs, ctx) -> st. obs: c own first move,
# o partner first move, L length, V total normalized payoff (R = 1, P = 0),
# Vr total raw payoff / T. The same code is used to simulate and to fit.


def _dU(p, H, ctx):
    return p * (H - 1 - ctx["g"]) - (1 - p) * ctx["l"]


def _planner_like(eta=False, lam=False):
    def init(th, ctx):
        st = {"p": np.full(ctx["n"], th[3])}
        if eta:
            st["H"] = ctx["ET"].astype(float).copy()
        if lam:
            st["S"] = np.zeros(ctx["n"])
        return st

    def logit(th, st, ctx):
        H = st["H"] if eta else ctx["ET"]
        z = th[0] * _dU(st["p"], H, ctx) + th[1]
        return z + th[4] * st["S"] if lam else z

    def update(th, st, ob, ctx):
        new = {"p": st["p"] + th[2] * (ob["o"] - st["p"])}
        if eta:
            new["H"] = st["H"] + th[4] * (ob["L"] - st["H"])
        if lam:
            new["S"] = st["S"] + (ob["o"] == 1) * (ob["L"] - ctx["ET"])
        return new
    return init, logit, update


def _value_cache():
    def init(th, ctx):
        return {"D": np.zeros(ctx["n"])}

    def logit(th, st, ctx):
        return th[0] + th[1] * st["D"]

    def update(th, st, ob, ctx):
        pc = ob["o"] == 1
        dl = np.where(pc, ob["L"] - 1 - ctx["g"], -ctx["l"])
        de = np.where(pc, ctx["ET"] - 1 - ctx["g"], -ctx["l"])
        return {"D": st["D"] + th[2] * dl + (1 - th[2]) * de}
    return init, logit, update


def _reinforcement(pay="V", aspiration=False):
    def init(th, ctx):
        return {"e": np.zeros(ctx["n"])}

    def logit(th, st, ctx):
        return th[0] + th[1] * ctx["drd"] + st["e"]

    def update(th, st, ob, ctx):
        v = ob[pay] - (th[3] * ob["L"] if aspiration else 0.0)
        return {"e": st["e"] + th[2] * (2 * ob["c"] - 1) * v}
    return init, logit, update


MODELS = {
    "planner": (_planner_like(), [(0, 10), (-10, 10), (0, 1), (.01, .99)]),
    "prediction_cache": (_planner_like(eta=True), [(0, 10), (-10, 10), (0, 1), (.01, .99), (0, 1)]),
    "value_cache": (_value_cache(), [(-10, 10), (0, 5), (0, 1)]),
    "value_plus": (_planner_like(lam=True), [(0, 10), (-10, 10), (0, 1), (.01, .99), (0, 2)]),
    "fkr_norm": (_reinforcement("V"), [(-10, 10), (-20, 20), (0, 5)]),
    "fkr_rawT": (_reinforcement("Vr"), [(-10, 10), (-20, 20), (0, 5)]),
    "aspiration": (_reinforcement("V", aspiration=True), [(-10, 10), (-20, 20), (0, 5), (-1, 2)]),
}
GEN = {  # CBB fits (planner, PC, value cache, planner + cached value); FKR averages
    "planner": [1.081, -0.453, 0.194, 0.405],
    "prediction_cache": [1.085, -0.442, 0.161, 0.399, 0.063],
    "value_cache": [-0.317, 0.041, 0.737],
    "value_plus": [1.079, -0.428, 0.186, 0.388, 0.021],
    "fkr_norm": [-0.268, 1.291, 0.182],
    "fkr_rawT": [-0.268, 1.291, 0.182],
    "aspiration": [-0.268, 1.291, 0.182, 0.25],
}
NEUTRAL = {
    "planner": [0.5, 0.0, 0.3, 0.5], "prediction_cache": [0.5, 0.0, 0.3, 0.5, 0.2],
    "value_cache": [0.0, 0.1, 0.5], "value_plus": [0.5, 0.0, 0.3, 0.5, 0.05],
    "fkr_norm": [0.0, 0.5, 0.05], "fkr_rawT": [0.0, 0.5, 0.05], "aspiration": [0.0, 0.5, 0.05, 0.5],
}


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


# ---------------------------------------------------------------- simulation
def simulate(gen, theta, sigma, rng, share="session", exclude=()):
    """share = "session": every session has its own length sequence;
    share = "row": all sessions of a treatment row share one sequence.
    exclude: paper codes (first column of ROWS) to leave out."""
    init, logit, update = MODELS[gen][0]
    subj = []        # per-subject dicts of match arrays
    sess_id = 0
    for row_id, (paper, n_sess, n_subj, delta, g, l, M) in enumerate(ROWS):
        if paper in exclude:
            continue
        row_Ls = rng.geometric(1 - delta, size=M).astype(float)
        n = max(2, int(round(n_subj / n_sess)))
        n -= n % 2
        ET = 1 / (1 - delta)
        drd = delta - (g + l) / (1 + g + l)
        R = (T_RAW + g * P_RAW) / (1 + g)
        S = P_RAW - l * (R - P_RAW)
        raw = {(1, 1): R / T_RAW, (1, 0): S / T_RAW, (0, 1): 1.0, (0, 0): P_RAW / T_RAW}
        nrm = {(1, 1): 1.0, (1, 0): -l, (0, 1): 1 + g, (0, 0): 0.0}
        for _ in range(n_sess):
            ctx = {"n": n, "ET": np.full(n, ET), "g": np.full(n, g), "l": np.full(n, l),
                   "drd": np.full(n, drd)}
            Ls = row_Ls if share == "row" else rng.geometric(1 - delta, size=M).astype(float)
            b = rng.normal(0, sigma, n)
            st = init(theta, ctx)
            rec = {k: np.zeros((n, M)) for k in ["c1", "o1", "oany", "L", "V", "Vr"]}
            for m in range(M):
                c = (rng.random(n) < sigmoid(logit(theta, st, ctx) + b)).astype(float)
                perm = rng.permutation(n)
                partner = np.empty(n, int)
                partner[perm[0::2]], partner[perm[1::2]] = perm[1::2], perm[0::2]
                own = c.copy()
                V, Vr, oany = np.zeros(n), np.zeros(n), own[partner].copy()
                for t in range(int(Ls[m])):
                    if t > 0:
                        oth = own[partner]
                        pc = np.where((own == 1) & (oth == 1), SG_CC,
                                      np.where(own != oth, SG_MIX, SG_DD))
                        own = (rng.random(n) < pc).astype(float)
                        oany = np.maximum(oany, own[partner])
                    oth = own[partner]
                    for (a, o), v in nrm.items():
                        hit = (own == a) & (oth == o)
                        V += hit * v
                        Vr += hit * raw[(a, o)]
                ob = {"c": c, "o": c[partner], "L": np.full(n, Ls[m]), "V": V, "Vr": Vr}
                for k, v in [("c1", c), ("o1", ob["o"]), ("oany", oany), ("L", ob["L"]), ("V", V), ("Vr", Vr)]:
                    rec[k][:, m] = v
                st = update(theta, st, ob, ctx)
            for i in range(n):
                subj.append(dict({k: v[i] for k, v in rec.items()}, M=M, ET=ET, g=g, l=l, drd=drd,
                                 session=row_id if share == "row" else sess_id, row=row_id))
            sess_id += 1
    return pack(subj)


def pack(subj):
    N, Mmax = len(subj), max(s["M"] for s in subj)
    d = {k: np.zeros((N, Mmax)) for k in ["c1", "o1", "oany", "L", "V", "Vr", "mask"]}
    for i, s in enumerate(subj):
        M = s["M"]
        for k in ["c1", "o1", "oany", "L", "V", "Vr"]:
            d[k][i, :M] = s[k]
        d["L"][i, M:] = 1.0
        d["mask"][i, :M] = 1.0
    for k in ["ET", "g", "l", "drd", "session", "row"]:
        d[k] = np.array([s[k] for s in subj], dtype=float)
    d["n"] = N
    return d


# ---------------------------------------------------------------- likelihood
def z_matrix(model, theta, d):
    init, logit, update = MODELS[model][0]
    ctx = {k: d[k] for k in ["n", "ET", "g", "l", "drd"]}
    st = init(theta, ctx)
    N, M = d["c1"].shape
    Z = np.empty((N, M))
    for m in range(M):
        Z[:, m] = logit(theta, st, ctx)
        ob = {"c": d["c1"][:, m], "o": d["o1"][:, m], "L": d["L"][:, m],
              "V": d["V"][:, m], "Vr": d["Vr"][:, m]}
        st = update(theta, st, ob, ctx)
    return Z


class Lik:
    def __init__(self, model, d, Q=15):
        self.model, self.d = model, d
        valid = d["mask"].astype(bool)
        self.valid = valid
        self.cv = d["c1"][valid]
        counts = valid.sum(1).astype(int)
        self.starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.subj_of_cell = np.repeat(np.arange(d["n"]), counts)
        x, w = np.polynomial.hermite.hermgauss(Q)
        self.x, self.logw = x, np.log(w / np.sqrt(np.pi))
        self.n_obs = int(valid.sum())

    def subject_ll(self, theta_full, grad=False):
        th, sig = np.asarray(theta_full[:-1], float), float(theta_full[-1])
        zv = z_matrix(self.model, th, self.d)[self.valid]
        bq = np.sqrt(2) * sig * self.x
        zq = zv[None, :] + bq[:, None]
        sp = np.logaddexp(0, zq)
        lli = np.add.reduceat(self.cv[None, :] * zq - sp, self.starts, axis=1)
        a = self.logw[:, None] + lli
        amax = a.max(0)
        Li = amax + np.log(np.exp(a - amax).sum(0))
        if not grad:
            return Li
        post = np.exp(a - Li)[:, self.subj_of_cell]
        pr = post * (self.cv[None, :] - np.exp(zq - sp))
        dz = pr.sum(0)
        g = np.empty(len(theta_full))
        for k in range(len(th)):
            h = 1e-6 * max(1.0, abs(th[k]))
            tk = th.copy()
            tk[k] += h
            zk = z_matrix(self.model, tk, self.d)[self.valid]
            g[k] = -np.dot(dz, (zk - zv) / h)
        g[-1] = -(pr.sum(1) * np.sqrt(2) * self.x).sum()
        return Li, g

    def __call__(self, theta_full):
        Li, g = self.subject_ll(theta_full, grad=True)
        return -Li.sum(), g


def fit(model, d, pooled=False, Q=15):
    lik = Lik(model, d, Q=1 if pooled else Q)
    bounds = MODELS[model][1] + [(0.0, 0.0) if pooled else (0.0, 5.0)]
    best = None
    for start in (GEN[model], NEUTRAL[model]):
        x0 = list(start) + [0.0 if pooled else 0.8]
        r = minimize(lik, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 1000})
        if best is None or r.fun < best.fun:
            best = r
    Li = lik.subject_ll(best.x)
    k = len(MODELS[model][1]) + (0 if pooled else 1)
    return {"x": best.x, "nll": float(best.fun), "k": k, "Li": Li, "n_obs": lik.n_obs,
            "bic": 2 * best.fun + k * np.log(lik.n_obs), "ok": bool(best.success)}


def zstat(fpc, fj, cluster):
    D = fpc["Li"] - fj["Li"]
    Dc = pd.Series(D).groupby(cluster).sum().values
    G = len(Dc)
    se = np.sqrt(G / (G - 1) * ((Dc - Dc.mean()) ** 2).sum())
    num = (fj["bic"] - fpc["bic"]) / 2
    return num / se, G


# ---------------------------------------------------------------- driver
def one_dataset(args):
    gen, k, sigma, seed, fits, pooled, share, theta, exclude = args
    rng = np.random.default_rng([seed, list(MODELS).index(gen), k])
    t0 = time.time()
    d = simulate(gen, theta, sigma, rng, share, exclude)
    res = {m: fit(m, d, pooled=pooled) for m in fits}
    row = {"gen": gen, "k": k, "sigma": sigma, "pooled": pooled, "share": share,
           "gen_theta": " ".join(f"{v:.4g}" for v in theta), "excluded": ",".join(exclude),
           "n_obs": res[fits[0]]["n_obs"],
           "coop": float(d["c1"][d["mask"] == 1].mean()),
           "winner_bic": min(res, key=lambda m: res[m]["bic"])}
    for m in fits:
        row[f"bic_{m}"] = res[m]["bic"]
        row[f"ok_{m}"] = res[m]["ok"]
        row[f"sigma_{m}"] = res[m]["x"][-1]
    row["eta_hat"] = res["prediction_cache"]["x"][4] if "prediction_cache" in res else np.nan
    if "prediction_cache" in res:
        for m in fits:
            if m == "prediction_cache":
                continue
            row[f"z_{m}"], row["G_session"] = zstat(res["prediction_cache"], res[m], d["session"])
            row[f"zrow_{m}"], row["G_row"] = zstat(res["prediction_cache"], res[m], d["row"])
    row["secs"] = time.time() - t0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int); ap.add_argument("out")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--gens", default=",".join(MODELS))
    ap.add_argument("--fits", default=",".join(MODELS))
    ap.add_argument("--pooled", action="store_true")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--share", choices=["session", "row"], default="session")
    ap.add_argument("--pc-eta", type=float, default=None,
                    help="override the prediction cache's generating eta (sensitivity)")
    ap.add_argument("--exclude-papers", default="",
                    help="comma-separated paper codes from ROWS to leave out (minimum-data checks)")
    ap.add_argument("--params-json", default=None,
                    help='generating parameters, e.g. fitted values: {"model": {"theta": [...], "sigma": 1.0}}')
    a = ap.parse_args()
    gens, fits = a.gens.split(","), a.fits.split(",")
    theta = {g: list(GEN[g]) for g in gens}
    sig = {g: a.sigma for g in gens}
    if a.pc_eta is not None and "prediction_cache" in theta:
        theta["prediction_cache"][4] = a.pc_eta
    if a.params_json:
        import json
        for g, v in json.load(open(a.params_json)).items():
            if g in theta:
                theta[g], sig[g] = list(v["theta"]), float(v.get("sigma", a.sigma))
    exclude = tuple(p for p in a.exclude_papers.split(",") if p)
    jobs = [(g, k, sig[g], a.seed, fits, a.pooled, a.share, theta[g], exclude) for k in range(a.n) for g in gens]
    rows = []
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(one_dataset, jobs):
                rows.append(r)
                pd.DataFrame(rows).to_csv(a.out, index=False)
                print(r["gen"], r["k"], r["winner_bic"], round(r["secs"], 1), flush=True)
    else:
        for j in jobs:
            r = one_dataset(j)
            rows.append(r)
            pd.DataFrame(rows).to_csv(a.out, index=False)
            print(r["gen"], r["k"], r["winner_bic"], round(r["secs"], 1), flush=True)


if __name__ == "__main__":
    main()
