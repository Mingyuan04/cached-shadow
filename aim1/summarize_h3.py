"""Summarize h3_recovery.py output.

Usage: python summarize_h3.py H3_CSV [H3_CSV ...]
"""
import sys

import numpy as np
import pandas as pd

ORDER = ["prediction_cache", "planner", "value_plus", "value_cache", "fkr_norm", "fkr_rawT", "aspiration"]
CRIT = 1.645

for path in sys.argv[1:]:
    df = pd.read_csv(path)
    gens = [g for g in ORDER if g in set(df.gen)]
    fits = [c[4:] for c in df.columns if c.startswith("bic_")]
    comps = [m for m in fits if m != "prediction_cache"]
    label = f"{path}: sigma={df.sigma.iloc[0]}, pooled={df.pooled.iloc[0]}, share={df.get('share', pd.Series(['session'])).iloc[0]}"
    print("=" * len(label)); print(label); print("=" * len(label))
    conf = pd.crosstab(df.gen, df.winner_bic).reindex(index=gens, columns=[m for m in ORDER if m in fits], fill_value=0)
    print("BIC winner (rows: generating model)"); print(conf.to_string()); print()
    out = []
    for g in gens:
        s = df[df.gen == g]
        r = {"gen": g, "n": len(s), "coop": s.coop.mean()}
        for tag, pre in [("session", "z_"), ("row", "zrow_")]:
            Z = s[[pre + m for m in comps]].values
            r[f"support_{tag}"] = np.mean(Z.min(1) > CRIT)
            r[f"refute_{tag}"] = np.mean(Z.min(1) < -CRIT)
        Z = s[["z_" + m for m in comps]]
        r["min_z_median"] = Z.min(axis=1).median()
        r["argmin_z_mode"] = Z.idxmin(axis=1).str[2:].mode().iat[0]
        if g != "prediction_cache" and f"z_{g}" in s:
            r["z_vs_gen_median"] = s[f"z_{g}"].median()
        r["all_converged"] = bool(s[[f"ok_{m}" for m in fits]].all().all())
        r["sigma_hat_PC_median"] = s["sigma_prediction_cache"].median()
        out.append(r)
    res = pd.DataFrame(out).set_index("gen")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(res.round(3).to_string()); print()
        pc = df[df.gen == "prediction_cache"]
        if len(pc):
            print("PC generating: median z (session clusters) against each competitor")
            print(pc[["z_" + m for m in comps]].median().round(1).to_string()); print()
            print("PC generating: share of datasets with z > 1.645, per competitor")
            print((pc[["z_" + m for m in comps]] > CRIT).mean().round(3).to_string()); print()
            print("PC generating: eta_hat median", round(pc.eta_hat.median(), 4),
                  "95% range", np.round(pc.eta_hat.quantile([.025, .975]).values, 4))
