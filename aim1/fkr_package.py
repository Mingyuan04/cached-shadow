"""Read the FKR (2024) replication package for Aim 1 without seeing choices early.

The package (README, "Codebooks") ships the individual data as
clean_data/one_step_ahead_data.csv: one row per subject x round, with
  design columns  paper, treatment, paper_treat, session, id, inter (supergame),
                  round, delta, g, l, r, s, t, p
  choices         c, opp_c (cooperate = 1, defect = -1)
  and many columns derived from choices (hist, CC..DD, self_*, opp_*, avg_payoff,
  reinforce*, belief*, share_*, grim*, ...), which this module never reads.

Two stages (manual, steps 10-11):

  stage 1  structure_report(): reads ONLY the design columns. Writes the papers,
           sessions, realized length sequences, possible duplicate sessions and a
           draft inclusion list. You check the draft against the original papers,
           save it as inclusion_frozen.csv and post it on OSF (timestamped) before
           stage 2.
  stage 2  convert(): reads c and opp_c for the sessions the frozen list keeps, cuts
           each session where the list says, and writes rounds.csv in the repo
           schema (src/prep.py REQUIRED) plus `paper`.

dbf2019_phases() reads the design columns of the Dal Bo & Frechette (2019)
package (dat_strat_oac.dta: treatment, date, session, id, delta, match, round,
phase, original) and matches its sessions to FKR sessions by realized length
sequence, so that DBF sessions can be cut at the end of phase 1 (play before any
strategy elicitation) and DF2011 sessions (original = 1) can be recognised.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

DESIGN_COLS = ["paper", "treatment", "paper_treat", "session", "id", "inter", "round",
               "delta", "g", "l", "r", "s", "t", "p"]
CHOICE_COLS = ["c", "opp_c"]
DBF_DESIGN_COLS = ["treatment", "date", "session", "id", "delta", "match", "round",
                   "phase", "original"]
MIN_MATCH = 5          # shortest common run of supergames that counts as "same session"

# label patterns -> what the person freezing the list must check (paper labels are
# whatever FKR used; the patterns only pre-fill the draft)
CHECKS = [
    (r"ghidoni", "keep simultaneous-move treatments only"),
    (r"aoyagi.*bhaskar|bhaskar", "keep perfect-monitoring treatment only"),
    (r"honhon", "keep the standard PD treatment only"),
    (r"proto", "confirm every treatment is a standard PD"),
    (r"arechar", "first block only (delta changes within the session)"),
]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _slug(label: str) -> str:
    """'Blonski, Ockenfels and Spagnolo (2011)' -> 'Blonski2011'."""
    lab = str(label)
    first = re.split(r",| and | & | et al", lab, maxsplit=1)[0]
    name = re.sub(r"[^A-Za-z]+", "", re.sub(r"\(.*", "", first)) or "paper"
    year = re.findall(r"(19\d\d|20\d\d)", lab)
    return name + (year[0] if year else "")


def _is_df2011(label: str) -> bool:
    lab = str(label)
    return "2011" in lab and re.search(r"(?i)dal\s*b|fr[eé]chette|\bDF", lab) is not None


def _is_dbf_strategy(label: str) -> bool:
    """Dal Bo & Frechette 2015 working paper / 2019 AER (strategy choice)."""
    lab = str(label)
    return re.search(r"(?i)dal\s*b|fr[eé]chette|\bDBF|\bDF", lab) is not None and \
        re.search(r"2015|2019", lab) is not None


def _year(label: str) -> int:
    ys = re.findall(r"(19\d\d|20\d\d)", str(label))
    return int(ys[0]) if ys else 9999


def _prefix_equal(a: tuple, b: tuple, k: int = MIN_MATCH) -> bool:
    n = min(len(a), len(b))
    return n >= k and a[:n] == b[:n]


# ----------------------------------------------------------------- stage 1
def read_design(path: str) -> pd.DataFrame:
    """The design columns and nothing else."""
    header = list(pd.read_csv(path, nrows=0).columns)
    missing = [c for c in DESIGN_COLS if c not in header]
    if missing:
        raise ValueError(f"{os.path.basename(path)} lacks design columns {missing}; "
                         f"columns present: {header}")
    d = pd.read_csv(path, usecols=DESIGN_COLS, low_memory=False)
    assert set(d.columns) == set(DESIGN_COLS)
    return d


def _session_table(d: pd.DataFrame):
    """One row per session, plus the per-supergame length table and disagreements."""
    per = (d.groupby(["session", "inter", "id"])["round"].agg(["max", "size", "min"])
             .reset_index())
    bad_rounds = per[(per["min"] != 1) | (per["size"] != per["max"])]
    lens = per.groupby(["session", "inter"])["max"].agg(["nunique", "first"]).reset_index()
    disagree = lens[lens["nunique"] > 1]
    first_rows = (d.sort_values(["session", "inter", "round"])
                    .groupby(["session", "inter"]).first().reset_index())
    nsub = d.groupby("session")["id"].nunique()
    rows = []
    for s, g in first_rows.groupby("session", sort=True):
        g = g.sort_values("inter")
        L = tuple(int(x) for x in lens.loc[lens["session"] == s].sort_values("inter")["first"])
        key0 = (g["paper_treat"].iloc[0], round(float(g["delta"].iloc[0]), 6))
        change = [int(i) for i, pt, de in zip(g["inter"], g["paper_treat"], g["delta"])
                  if (pt, round(float(de), 6)) != key0]
        r, s_, t, p = (float(g[k].iloc[0]) for k in ("r", "s", "t", "p"))
        gg, ll = float(g["g"].iloc[0]), float(g["l"].iloc[0])
        consistent = (r != p) and abs(gg - (t - r) / (r - p)) < 1e-6 and abs(ll - (p - s_) / (r - p)) < 1e-6
        delta = float(g["delta"].iloc[0])
        rows.append({
            "session": s, "paper": g["paper"].iloc[0],
            "papers_in_session": "|".join(map(str, pd.unique(g["paper"]))),
            "treatment": g["treatment"].iloc[0], "paper_treat": g["paper_treat"].iloc[0],
            "treatments_in_session": "|".join(map(str, pd.unique(g["paper_treat"]))),
            "deltas_in_session": "|".join(f"{x:g}" for x in pd.unique(g["delta"])),
            "first_change_inter": change[0] if change else np.nan,
            "delta": delta, "g": gg, "l": ll, "r": r, "s": s_, "t": t, "p": p,
            "payoff_scale": "normalized" if (abs(r - 1) < 1e-9 and abs(p) < 1e-9) else "raw",
            "g_l_match_payoffs": bool(consistent),
            "n_subjects": int(nsub[s]),
            "n_supergames": len(L), "first_inter": int(g["inter"].min()),
            "last_inter": int(g["inter"].max()),
            "mean_L": float(np.mean(L)) if L else np.nan, "ET": 1 / (1 - delta) if delta < 1 else np.inf,
            "lengths": "-".join(map(str, L)),
        })
    return pd.DataFrame(rows), disagree, bad_rounds


def _sequences(sessions: pd.DataFrame) -> pd.DataFrame:
    """Same rule as aim1_tools.assign_sequences: equal or prefix -> same sequence."""
    vecs = {s: tuple(int(x) for x in str(v).split("-") if x) for s, v in
            zip(sessions["session"], sessions["lengths"])}
    heads, seq_of = [], {}
    for s in sorted(vecs, key=lambda k: -len(vecs[k])):
        v = vecs[s]
        for k, h in enumerate(heads):
            if h[:len(v)] == v:
                seq_of[s] = k
                break
        else:
            seq_of[s] = len(heads)
            heads.append(v)
    out = sessions[["session", "paper", "n_supergames"]].copy()
    out["seq_id"] = out["session"].map(seq_of)
    out["sessions_sharing"] = out.groupby("seq_id")["session"].transform("size")
    return out


def _duplicates(sessions: pd.DataFrame) -> pd.DataFrame:
    """Session pairs from DIFFERENT papers with the same delta, g, l and number of
    subjects whose length sequences agree over the shorter one (at least MIN_MATCH
    supergames). Sessions of one paper that share a pre-drawn sequence are not
    duplicates (they are one cluster, see _sequences)."""
    vec = {s: tuple(int(x) for x in str(v).split("-") if x)
           for s, v in zip(sessions["session"], sessions["lengths"])}
    key = sessions.assign(k=list(zip(sessions["delta"].round(4), sessions["g"].round(3),
                                      sessions["l"].round(3), sessions["n_subjects"])))
    out = []
    for _, grp in key.groupby("k"):
        ss = list(grp["session"])
        for i in range(len(ss)):
            for j in range(i + 1, len(ss)):
                a, b = ss[i], ss[j]
                pa = grp.loc[grp["session"] == a, "paper"].iloc[0]
                pb = grp.loc[grp["session"] == b, "paper"].iloc[0]
                if pa != pb and _prefix_equal(vec[a], vec[b]):
                    out.append({"session_a": a, "paper_a": pa, "session_b": b, "paper_b": pb,
                                "common_supergames": min(len(vec[a]), len(vec[b]))})
    return pd.DataFrame(out, columns=["session_a", "paper_a", "session_b", "paper_b",
                                      "common_supergames"])


def dbf2019_phases(dbf_path: str, sessions: pd.DataFrame) -> pd.DataFrame:
    """Match FKR sessions to sessions of the DBF (2019) package, design columns only.

    Returns one row per FKR session with a unique match: dbf_session key, number of
    phase-1 supergames, the FKR `inter` value of the last phase-1 supergame, and the
    DBF `original` flag (1 = Dal Bo & Frechette 2011)."""
    if dbf_path.lower().endswith(".dta"):
        with pd.read_stata(dbf_path, convert_categoricals=False, iterator=True) as reader:
            avail = list(reader.variable_labels().keys())      # header only
        cols = [c for c in DBF_DESIGN_COLS if c in avail]
        db = pd.read_stata(dbf_path, columns=cols, convert_categoricals=False)
    else:
        header = list(pd.read_csv(dbf_path, nrows=0).columns)
        db = pd.read_csv(dbf_path, usecols=[c for c in DBF_DESIGN_COLS if c in header])
    need = {"session", "id", "delta", "match", "round", "phase"}
    if not need <= set(db.columns):
        raise ValueError(f"DBF file lacks {sorted(need - set(db.columns))}")
    keycols = [c for c in ("original", "treatment", "date", "session") if c in db.columns]
    db["_key"] = db[keycols].astype(str).agg("/".join, axis=1)
    # (phase, match) order is right whether match numbers run on across phases or restart
    per = (db.groupby(["_key", "phase", "match"])
             .agg(L=("round", "max"), delta=("delta", "first"))
             .reset_index().sort_values(["_key", "phase", "match"]))
    nsub = db.groupby("_key")["id"].nunique()
    orig = db.groupby("_key")["original"].first() if "original" in db.columns else None
    dbf = {k: {"L": tuple(int(x) for x in g["L"]), "phase": list(g["phase"]),
               "delta": float(g["delta"].iloc[0]), "n": int(nsub[k]),
               "original": (int(orig[k]) if orig is not None else np.nan)}
           for k, g in per.groupby("_key")}
    rows = []
    for _, s in sessions.iterrows():
        v = tuple(int(x) for x in str(s["lengths"]).split("-") if x)
        same_len = [k for k, info in dbf.items()
                    if abs(info["delta"] - s["delta"]) < 1e-6 and _prefix_equal(v, info["L"])]
        hits = [k for k in same_len if dbf[k]["n"] == s["n_subjects"]]
        if len(hits) != 1:
            if same_len:
                rows.append({"session": s["session"], "dbf_session": "", "phase1_supergames": np.nan,
                             "phase1_last_inter": np.nan, "original": np.nan,
                             "note": "no unique match; same lengths but size differs: " + "|".join(same_len)})
            continue
        info = dbf[hits[0]]
        n1 = 0
        for ph in info["phase"]:
            if ph != 1:
                break
            n1 += 1
        last = int(s["first_inter"]) + n1 - 1 if n1 else np.nan
        rows.append({"session": s["session"], "dbf_session": hits[0], "phase1_supergames": n1,
                     "phase1_last_inter": last, "original": info["original"], "note": ""})
    return pd.DataFrame(rows, columns=["session", "dbf_session", "phase1_supergames",
                                       "phase1_last_inter", "original", "note"])


def _draft(sessions: pd.DataFrame, dups: pd.DataFrame, phases: pd.DataFrame | None,
           disagree: pd.DataFrame | None = None) -> pd.DataFrame:
    dr = sessions[["session", "paper", "treatments_in_session", "deltas_in_session",
                   "n_subjects", "n_supergames"]].copy()
    dr["paper_code"] = [("DF2011" if _is_df2011(p) else _slug(p)) for p in dr["paper"]]
    dr["role"] = np.where(dr["paper_code"] == "DF2011", "pooled_only", "confirmatory")
    dr["include"] = 1
    dr["last_inter"] = np.nan
    dr["cluster"] = ""
    notes = {s: [] for s in dr["session"]}
    check = {s: [] for s in dr["session"]}
    # subjects of one session disagree on supergame lengths: either data problems
    # (Missing data rule 2) or lengths drawn per pair (rule 3: cluster = session)
    if disagree is not None and len(disagree):
        n_dis = disagree.groupby("session")["inter"].nunique()
        for s, n_sg in zip(sessions["session"], sessions["n_supergames"]):
            if s in n_dis.index:
                check[s].append(f"subjects disagree on the length of {int(n_dis[s])} of {int(n_sg)} supergames: "
                                "if the paper drew lengths per pair, set cluster = session; otherwise these "
                                "supergames are dropped under Missing data rule 2")
    # within-session change of delta or treatment: first block only
    for s, ch in zip(sessions["session"], sessions["first_change_inter"]):
        if pd.notna(ch):
            dr.loc[dr["session"] == s, "last_inter"] = int(ch) - 1
            notes[s].append(f"treatment or delta changes at supergame {int(ch)}: first block only")
    # DBF 2015/2019: phase 1 only, from the DBF package
    ph = (phases[phases["dbf_session"] != ""].set_index("session")
          if phases is not None and len(phases) else None)
    for s, p in zip(dr["session"], dr["paper"]):
        if ph is not None and s in ph.index:
            row = ph.loc[s]
            is_orig = pd.notna(row["original"]) and int(row["original"]) == 1
            if is_orig:
                dr.loc[dr["session"] == s, ["paper_code", "role"]] = ["DF2011", "pooled_only"]
                notes[s].append(f"matched DBF package session {row['dbf_session']} with original = 1 (DF2011)")
            elif pd.isna(row["phase1_last_inter"]):
                dr.loc[dr["session"] == s, "include"] = 0
                notes[s].append("no phase-1 supergames")
            else:
                # a unique match on delta, size and length sequence: cut at the end of
                # phase 1 whatever the paper label says
                cur = dr.loc[dr["session"] == s, "last_inter"].iloc[0]
                cut = row["phase1_last_inter"] if pd.isna(cur) else min(cur, row["phase1_last_inter"])
                dr.loc[dr["session"] == s, "last_inter"] = cut
                notes[s].append(f"phase 1 = supergames up to {int(cut)} "
                                f"(DBF package session {row['dbf_session']})")
                if not _is_dbf_strategy(p):
                    check[s].append("matched a DBF (2019) session although the label does not say so; confirm")
        elif _is_dbf_strategy(p):
            dr.loc[dr["session"] == s, "include"] = 0
            notes[s].append("DBF strategy-choice session without a unique match in the DBF package: "
                            "phase 1 unknown, excluded")
    # duplicates: DBF (2015) and DBF (2019) are one study, keep the copy whose label
    # has the earlier year; any other pair is only flagged (it may be two sessions
    # that used the same pre-drawn length sequence)
    for _, r in dups.iterrows():
        a, b, pa, pb = r["session_a"], r["session_b"], r["paper_a"], r["paper_b"]
        if _is_dbf_strategy(pa) and _is_dbf_strategy(pb):
            drop = b if _year(pb) >= _year(pa) else a
            keep = a if drop == b else b
            dr.loc[dr["session"] == drop, "include"] = 0
            notes[drop].append(f"duplicate of session {keep} ({r['common_supergames']} supergames agree)")
            check[keep].append(f"has a duplicate ({drop}); confirm it is the same session")
        else:
            for x, y, py in ((a, b, pb), (b, a, pa)):
                check[x].append(f"same design and length sequence as session {y} ({py}): the same session "
                                "listed twice, or a shared pre-drawn sequence? check the papers")
    for s, p in zip(dr["session"], dr["paper"]):
        for pat, msg in CHECKS:
            if re.search(pat, str(p), flags=re.I):
                check[s].append(msg)
        if dr.loc[dr["session"] == s, "paper_code"].iloc[0] == "DF2011":
            check[s].append("confirm this is a DF2011 session (not confirmatory)")
    dr["reason"] = [" ; ".join(notes[s]) for s in dr["session"]]
    dr["check_before_freezing"] = [" ; ".join(check[s]) for s in dr["session"]]
    cols = ["session", "paper", "paper_code", "role", "include", "last_inter", "cluster", "reason",
            "check_before_freezing", "treatments_in_session", "deltas_in_session",
            "n_subjects", "n_supergames"]
    return dr[cols]


def structure_report(path: str, out_dir: str, dbf_path: str | None = None) -> dict:
    """Stage 1. Writes structure_*.csv, inclusion_draft.csv and structure_manifest.json."""
    os.makedirs(out_dir, exist_ok=True)
    d = read_design(path)
    sessions, disagree, bad_rounds = _session_table(d)
    seqs = _sequences(sessions)
    dups = _duplicates(sessions)
    phases = dbf2019_phases(dbf_path, sessions) if dbf_path else None
    papers = (sessions.groupby("paper")
                      .agg(sessions=("session", "nunique"), subjects=("n_subjects", "sum"),
                           supergames=("n_supergames", "sum"),
                           treatments=("treatments_in_session",
                                       lambda x: "|".join(dict.fromkeys(t for v in x for t in str(v).split("|")))),
                           deltas=("deltas_in_session", lambda x: "|".join(pd.unique(x))),
                           payoff_scale=("payoff_scale", lambda x: "|".join(pd.unique(x))))
                      .reset_index())
    papers["first_round_decisions"] = (sessions.assign(fr=sessions["n_subjects"] * sessions["n_supergames"])
                                       .groupby("paper")["fr"].sum().values)
    draft = _draft(sessions, dups, phases, disagree)
    out = {"structure_papers.csv": papers, "structure_sessions.csv": sessions,
           "structure_sequences.csv": seqs, "structure_duplicates.csv": dups,
           "structure_length_disagreements.csv": disagree,
           "structure_round_anomalies.csv": bad_rounds, "inclusion_draft.csv": draft}
    if phases is not None:
        out["structure_dbf_matches.csv"] = phases
    for name, df in out.items():
        df.to_csv(os.path.join(out_dir, name), index=False)
    manifest = {
        "stage": "1 (structure only)", "file": os.path.abspath(path), "sha256": sha256(path),
        "columns_read": DESIGN_COLS, "dbf_file": os.path.abspath(dbf_path) if dbf_path else None,
        "dbf_sha256": sha256(dbf_path) if dbf_path else None,
        "dbf_columns_read": DBF_DESIGN_COLS if dbf_path else None,
        "rows": int(len(d)), "papers": int(sessions["paper"].nunique()),
        "sessions": int(len(sessions)), "independent_sequences": int(seqs["seq_id"].nunique()),
        "written": _dt.datetime.now().isoformat(timespec="seconds"),
        "note": "choices (c, opp_c) and every column derived from them were not read",
    }
    json.dump(manifest, open(os.path.join(out_dir, "structure_manifest.json"), "w"), indent=2)
    return {"papers": papers, "sessions": sessions, "duplicates": dups, "draft": draft,
            "sequences": seqs, "manifest": manifest, "phases": phases}


# ----------------------------------------------------------------- stage 2
def convert(path: str, frozen_path: str, out_csv: str, payoffs_path: str | None = None) -> pd.DataFrame:
    """Stage 2. rounds.csv in the repo schema + paper, for the frozen sessions only.

    frozen list columns: session, include (1/0), paper_code, last_inter (blank = all),
    optional cluster ("session" = cluster this session by itself, registered Missing
    data rule 3; anything else or blank = cluster by length sequence).
    payoffs (optional CSV): paper_treat, R, T, S, P - raw stage-game payoffs from the
    original papers, used when the package stores normalized payoffs (r = 1, p = 0)."""
    fr = pd.read_csv(frozen_path, dtype={"session": str})
    need = {"session", "include", "paper_code", "last_inter"}
    if not need <= set(fr.columns):
        raise ValueError(f"frozen list lacks {sorted(need - set(fr.columns))}")
    if "cluster" not in fr.columns:
        fr["cluster"] = ""
    fr["cluster_by_session"] = (fr["cluster"].fillna("").astype(str).str.strip().str.lower() == "session").astype(int)
    keep = fr[fr["include"] == 1]
    d = pd.read_csv(path, usecols=DESIGN_COLS + CHOICE_COLS, low_memory=False)
    d["session"] = d["session"].astype(str)
    keep = keep.assign(session=keep["session"].astype(str))
    absent = sorted(set(keep["session"]) - set(d["session"]))
    if absent:
        raise ValueError(f"{len(absent)} sessions of the frozen list are not in the data file "
                         f"(were the session ids changed when the list was edited?): {absent[:10]}")
    d = d.merge(keep[["session", "paper_code", "last_inter", "cluster_by_session"]], on="session", how="inner")
    d = d[d["last_inter"].isna() | (d["inter"] <= d["last_inter"])]
    for col in CHOICE_COLS:
        bad = ~d[col].isin([1, -1])
        if bad.any():
            raise ValueError(f"{col}: {int(bad.sum())} rows not coded 1 / -1")
    pay = {k: d[c].astype(float) for k, c in (("R", "r"), ("T", "t"), ("S", "s"), ("P", "p"))}
    warn = []
    if payoffs_path:
        tab = pd.read_csv(payoffs_path).astype({"paper_treat": str}).set_index("paper_treat")
        pt = d["paper_treat"].astype(str)
        has = pt.isin(tab.index)
        for k in pay:
            pay[k] = pay[k].where(~has, pt.map(tab[k]))
    R, T, S, P = pay["R"], pay["T"], pay["S"], pay["P"]
    norm = (R.sub(1).abs() < 1e-9) & (P.abs() < 1e-9)
    if norm.any():
        warn = sorted(map(str, pd.unique(d.loc[norm, "paper_treat"])))
    out = pd.DataFrame({
        "session": d["session"], "subject": d["session"] + "_" + d["id"].astype(str),
        "treatment": d["paper_treat"].astype(str), "delta": d["delta"].astype(float),
        "R": R, "T": T, "S": S, "P": P,
        "match": d["inter"].astype(int), "round": d["round"].astype(int),
        "coop": (d["c"] == 1).astype(int), "partner_coop": (d["opp_c"] == 1).astype(int),
        "paper": d["paper_code"].astype(str),
        "cluster_by_session": d["cluster_by_session"].astype(int),
    }).sort_values(["session", "subject", "match", "round"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    out.to_csv(out_csv, index=False)
    man = {"stage": "2 (choices read)", "file": os.path.abspath(path), "sha256": sha256(path),
           "frozen_list": os.path.abspath(frozen_path), "frozen_sha256": sha256(frozen_path),
           "payoffs": os.path.abspath(payoffs_path) if payoffs_path else None,
           "normalized_payoffs_in": warn,
           "sessions_clustered_by_session": sorted(map(str, pd.unique(out.loc[out["cluster_by_session"] == 1,
                                                                                "session"]))),
           "rows": int(len(out)), "sessions": int(out["session"].nunique()),
           "subjects": int(out["subject"].nunique()),
           "written": _dt.datetime.now().isoformat(timespec="seconds")}
    json.dump(man, open(os.path.splitext(out_csv)[0] + "_manifest.json", "w"), indent=2)
    if warn:
        print("WARNING: payoffs look normalized (r = 1, p = 0) in", ", ".join(warn),
              "- the raw-points FKR competitor needs raw payoffs: pass --payoffs "
              "(paper_treat, R, T, S, P from the original papers).")
    return out


# ----------------------------------------------------------------- testing aid
def to_fkr_format(rounds: pd.DataFrame, paper_labels: dict | None = None) -> pd.DataFrame:
    """Write repo-schema rounds (+ paper) in the layout of one_step_ahead_data.csv,
    with a few choice-derived columns, so the reader can be tested before the real
    file exists. Normalized g, l; raw r, s, t, p."""
    r = rounds.copy()
    lab = r["paper"].map(paper_labels) if paper_labels else r["paper"]
    sid = {s: i + 1 for i, s in enumerate(pd.unique(r["session"]))}
    pid = {s: i + 1 for i, s in enumerate(pd.unique(r["subject"]))}
    g = (r["T"] - r["R"]) / (r["R"] - r["P"])
    l = (r["P"] - r["S"]) / (r["R"] - r["P"])
    c = np.where(r["coop"] == 1, 1, -1)
    o = np.where(r["partner_coop"] == 1, 1, -1)
    out = pd.DataFrame({
        "id": r["subject"].map(pid), "session": r["session"].map(sid), "inter": r["match"],
        "round": r["round"], "paper": lab, "treatment": r["treatment"],
        "paper_treat": lab.astype(str) + "_" + r["treatment"].astype(str),
        "delta": r["delta"], "g": g, "l": l, "gl": g / l, "c": c, "opp_c": o,
        "hist": "initial", "initial": (r["round"] == 1).astype(int),
        "self_n_C": 0, "opp_n_C": 0, "avg_payoff": 0.0, "reinforce": 0.0, "belief": 0.0,
        "p": r["P"], "r": r["R"], "s": r["S"], "t": r["T"],
        "prev_inter_diff_len": 0.0, "sizeRD": 0.0,
    })
    return out
