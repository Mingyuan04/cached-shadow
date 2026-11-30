"""Collect everything the Aim 1 manuscript needs into one zip, with no choice data.

What goes in
  results/      every aggregate .csv/.json in OUT (model fits, H3, H1/H2, robustness,
                PPC summaries, recovery, exploratory and HB results)
  descriptives/ tables computed here from OUT/matches.csv, aggregated to paper,
                treatment or bin level (no row refers to a participant)
  code/         aim1/*.py, registered_rules.json, README/CHANGES files
  registration/ inclusion_frozen.csv, inclusion_draft.csv, structure_manifest.json,
                data_access.md, data_exposure.md and any registration text files found
                in the repo (or passed with --extra)
  MANIFEST.md   file list with SHA-256, git commit and tags, package versions

What never goes in
  rounds.csv, matches.csv, ppc_simulations.csv, anything under data/raw, .npz draws,
  and any table with a participant column (data_problems.csv is replaced by a count
  table). Files above --max-mb are skipped and listed.

Usage (from the repo root):
  python aim1/pack_for_manuscript.py --out out
  python aim1/pack_for_manuscript.py --out out --extra osf/prereg.txt osf/frozen_summary.txt
Writes aim1_manuscript_pack_<date>.zip in the repo root.
"""
import argparse
import datetime as dt
import glob
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

NEVER = {"rounds.csv", "matches.csv", "ppc_simulations.csv", "one_step_ahead_data.csv", "dat_strat_oac.dta"}
SUBJECT_COLS = {"subject", "subject_id", "participant"}
REG_NAMES = ["inclusion_frozen.csv", "inclusion_draft.csv", "structure_manifest.json",
             "data_access.md", "data_exposure.md", "CHANGES_v2.md", "deviations.csv"]
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", "node_modules", "raw", "out"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def has_subject_column(path):
    try:
        if path.endswith(".csv"):
            cols = set(pd.read_csv(path, nrows=0).columns.str.lower())
            return bool(cols & SUBJECT_COLS)
    except Exception:
        return False
    return False


# ------------------------------------------------------------------ descriptives
def descriptives(m):
    """Aggregate tables only: by paper, by treatment, H1 subset, binned curves."""
    out = {}
    m = m.copy()
    m["consec_h1"] = (m["consecutive"] == 1) & (m["o_any_prev"] == 0)
    by = m.groupby("paper")
    t = by.agg(sessions=("session", "nunique"), subjects=("subject", "nunique"),
               treatments=("treatment", "nunique"), sequences=("seq_id", "nunique"),
               first_round_choices=("c1", "size"), coop_first_round=("c1", "mean"),
               mean_L=("L", "mean"), delta_min=("delta", "min"), delta_max=("delta", "max"),
               g_min=("g", "min"), g_max=("g", "max"), l_min=("l", "min"), l_max=("l", "max"),
               h1_obs=("consec_h1", "sum"))
    mps = m.groupby(["paper", "subject"]).size().groupby("paper")
    t["matches_per_subject_min"], t["matches_per_subject_max"] = mps.min(), mps.max()
    total = pd.DataFrame([{
        "sessions": m["session"].nunique(), "subjects": m["subject"].nunique(),
        "treatments": m["treatment"].nunique(), "sequences": m["seq_id"].nunique(),
        "first_round_choices": len(m), "coop_first_round": m["c1"].mean(), "mean_L": m["L"].mean(),
        "delta_min": m["delta"].min(), "delta_max": m["delta"].max(), "g_min": m["g"].min(),
        "g_max": m["g"].max(), "l_min": m["l"].min(), "l_max": m["l"].max(),
        "h1_obs": int(m["consec_h1"].sum()),
        "matches_per_subject_min": m.groupby("subject").size().min(),
        "matches_per_subject_max": m.groupby("subject").size().max()}], index=["Total"])
    out["desc_by_paper.csv"] = pd.concat([t, total]).reset_index().rename(columns={"index": "paper"})

    tr = m.groupby(["paper", "treatment"]).agg(
        sessions=("session", "nunique"), subjects=("subject", "nunique"), delta=("delta", "first"),
        g=("g", "first"), l=("l", "first"), R=("R", "first"), T=("T", "first"), S=("S", "first"),
        P=("P", "first"), first_round_choices=("c1", "size"), coop_first_round=("c1", "mean"),
        mean_L=("L", "mean"), ET=("ET", "first"), drd=("drd", "first")).reset_index()
    out["desc_by_treatment.csv"] = tr

    # first-round cooperation by match index (bins), by paper and overall
    mi = m["match_index"].clip(upper=60)
    m["match_bin"] = pd.cut(mi, [0, 1, 2, 3, 5, 10, 20, 40, 60], labels=["1", "2", "3", "4-5", "6-10",
                                                                     "11-20", "21-40", "41+"])
    out["desc_coop_by_match_bin.csv"] = (m.groupby(["paper", "match_bin"], observed=True)["c1"]
                                          .agg(["mean", "size"]).reset_index())
    out["desc_coop_by_match_bin_overall.csv"] = (m.groupby("match_bin", observed=True)["c1"]
                                                  .agg(["mean", "size"]).reset_index())

    # H1 subset: cooperation by binned relative previous length, split by own previous first move
    h = m[m["consec_h1"]].copy()
    h["Lrel_bin"] = pd.cut(h["Lrel_prev"], [-np.inf, -6, -3, -1, 0, 2, 5, 10, 20, np.inf])
    g = (h.groupby(["Lrel_bin", "c1_prev"], observed=True)
           .agg(coop=("c1", "mean"), n=("c1", "size"), Lrel_mean=("Lrel_prev", "mean")).reset_index())
    g["Lrel_bin"] = g["Lrel_bin"].astype(str)
    out["desc_h1_binned.csv"] = g
    out["desc_h1_subset.csv"] = pd.DataFrame([{
        "obs": len(h), "subjects": h["subject"].nunique(), "sequences": h["seq_id"].nunique(),
        "coop": h["c1"].mean(), "share_after_own_C": h["c1_prev"].mean(),
        "Lrel_mean": h["Lrel_prev"].mean(), "Lrel_sd": h["Lrel_prev"].std(),
        "Lrel_min": h["Lrel_prev"].min(), "Lrel_max": h["Lrel_prev"].max()}])

    # partner behaviour that defines the H1 subset, by paper
    out["desc_partner_never_coop_share.csv"] = (m.groupby("paper")["o_any"]
                                                 .agg(share_partner_coop_any="mean").reset_index())
    return out


def data_problem_counts(path):
    d = pd.read_csv(path)
    keys = [c for c in ["session", "match", "problem", "action"] if c in d.columns]
    return d.groupby(keys).size().rename("rows").reset_index()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="results directory (e.g. out)")
    ap.add_argument("--extra", nargs="*", default=[], help="more files to include under registration/")
    ap.add_argument("--max-mb", type=float, default=8.0)
    ap.add_argument("--zip", default=None)
    a = ap.parse_args()
    root = os.getcwd()
    today = dt.date.today().isoformat()
    zpath = a.zip or os.path.join(root, f"aim1_manuscript_pack_{today}.zip")
    entries, skipped = [], []

    def add(z, arc, data, note=""):
        if isinstance(data, str):
            data = data.encode()
        z.writestr(arc, data)
        entries.append((arc, len(data), sha(data), note))

    def add_file(z, arc, path, note=""):
        base = os.path.basename(path)
        if base in NEVER or path.endswith(".npz") or f"{os.sep}raw{os.sep}" in path:
            skipped.append((path, "never packed (choice data or draws)"))
            return
        if os.path.getsize(path) > a.max_mb * 1e6:
            skipped.append((path, f"larger than {a.max_mb} MB"))
            return
        if has_subject_column(path):
            skipped.append((path, "has a participant column"))
            return
        add(z, arc, open(path, "rb").read(), note)

    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        # results
        for path in sorted(glob.glob(os.path.join(a.out, "*"))):
            if not os.path.isfile(path):
                continue
            base = os.path.basename(path)
            if base == "data_problems.csv":
                buf = io.StringIO()
                data_problem_counts(path).to_csv(buf, index=False)
                add(z, "results/data_problems_counts.csv", buf.getvalue(), "data_problems.csv aggregated")
                continue
            if base.endswith((".csv", ".json", ".txt", ".md")):
                add_file(z, f"results/{base}", path)
            else:
                skipped.append((path, "not a table or text file"))
        # descriptives
        mp = os.path.join(a.out, "matches.csv")
        if os.path.exists(mp):
            m = pd.read_csv(mp, dtype={"session": str})
            for name, t in descriptives(m).items():
                buf = io.StringIO()
                t.to_csv(buf, index=False)
                add(z, f"descriptives/{name}", buf.getvalue(), "aggregate, computed by this script")
        else:
            skipped.append((mp, "missing: descriptives not computed"))
        # code
        here = os.path.dirname(os.path.abspath(__file__))
        for path in sorted(glob.glob(os.path.join(here, "*.py")) + glob.glob(os.path.join(here, "*.json"))
                           + glob.glob(os.path.join(here, "*.md"))):
            add_file(z, f"code/aim1/{os.path.basename(path)}", path)
        for path in sorted(glob.glob(os.path.join(here, "tests", "*.py"))):
            add_file(z, f"code/aim1/tests/{os.path.basename(path)}", path)
        # registration files found anywhere in the repo (outside .venv, out, data/raw)
        found = {}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for f in filenames:
                if f in REG_NAMES and f not in found:
                    found[f] = os.path.join(dirpath, f)
        for f, path in sorted(found.items()):
            add_file(z, f"registration/{f}", path, os.path.relpath(path, root))
        for path in a.extra:
            if os.path.isfile(path):
                add_file(z, f"registration/{os.path.basename(path)}", path, "passed with --extra")
            else:
                skipped.append((path, "not found"))

        # manifest
        vers = {}
        for mod in ["numpy", "pandas", "scipy", "numpyro", "jax", "arviz"]:
            try:
                vers[mod] = __import__(mod).__version__
            except Exception:
                pass
        lines = [f"# Aim 1 manuscript pack ({today})", "",
                 "No choice data: rounds/matches files, raw data, simulation draws and any table "
                 "with a participant column are excluded.", "",
                 f"- git HEAD: `{git('rev-parse', 'HEAD') or 'not a git repo'}`",
                 f"- git tags at HEAD: `{git('tag', '--points-at', 'HEAD') or 'none'}`",
                 f"- all tags: `{' '.join(git('tag').split()) or 'none'}`",
                 f"- uncommitted changes: `{len(git('status', '--short').splitlines())} files`",
                 f"- python {platform.python_version()} on {platform.platform()}",
                 f"- packages: {json.dumps(vers)}", "",
                 "| file | bytes | sha256 | note |", "|---|---|---|---|"]
        lines += [f"| {arc} | {n} | `{h[:16]}…` | {note} |" for arc, n, h, note in entries]
        if skipped:
            lines += ["", "## Not packed", ""] + [f"- {p}: {why}" for p, why in skipped]
        z.writestr("MANIFEST.md", "\n".join(lines) + "\n")

    print(f"wrote {zpath}: {len(entries)} files")
    for p, why in skipped:
        print(f"  not packed: {p} ({why})")


if __name__ == "__main__":
    main()
