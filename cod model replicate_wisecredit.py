#!/usr/bin/env python3
"""
WiseCredit replication pipeline
================================

Reproduces the locked data curation, analysis tables, inferential results,
and figures used in the behavioural-economics manuscript.

The script starts from the original raw CSV exports used for the manuscript.
It DOES NOT use analysis_participant.csv or analysis_monthly.csv as inputs.

Usage
-----
python replicate_wisecredit.py --raw /path/to/raw_exports --out replication_output

Expected raw files
------------------
Prague:
  PRAGA SESSION LENGTH & DEMOGRAPHICS.csv
  PRAGA SUMMARIES.csv
  PRAGA DECIZII.csv
  PRAGA PSYCHOMETRIC PRE.csv
  PRAGA PSYCHOMETRIC POST.csv

Prolific pre-Docker:
  participant_sessions_rows (3)(3).csv
  month_results_rows (5)(3).csv
  session_summaries_rows (5)(3).csv
  psychometric_pre_answers_rows (1)(3).csv
  psychometric_post_answers_rows (2)(2).csv
  quality_checks_rows (1)(3).csv

Prolific post-Docker:
  participant_sessions_rows (8).csv
  month_results_rows (10).csv
  session_summaries_rows (11).csv
  psychometric_pre_answers_rows (6) (1).csv
  psychometric_post_answers_rows (7).csv
  quality_checks_rows (6).csv

Python >= 3.10 recommended.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt


VERSION = "2.2.0"

# ---------------------------------------------------------------------
# LOCKED DESIGN CONSTANTS
# ---------------------------------------------------------------------

PRAGUE_DATES = {"2026-06-16", "2026-06-17", "2026-06-18"}
PROLIFIC_W1_DATES = {"2026-08-15", "2026-08-16", "2026-08-17", "2026-08-18"}
PROLIFIC_W2_DATES = {"2026-08-21", "2026-08-22", "2026-08-24"}

TECHNICAL_EXTENDED_DATE = "2026-08-20"

WINDFALLS = {8: 654.34, 12: 307.29}
NEGATIVE_CLIFF_MONTHS = {19, 20}
POSITIVE_SURPRISE_MONTHS = {8, 12}

ACTIVE_LOAN_LAST_MONTH = 20
DEBT_SUBSTITUTION_LAST_MONTH = 18

POST_STRESS_REVERSE = {13, 14, 15, 16, 17, 18}

STATE_PRE_KEYS = [f"state_stress_pre_{i}" for i in range(1, 8)]
STATE_POST_KEYS = [f"state_stress_post_{i}" for i in range(1, 8)]
POST_STRESS_KEYS = [f"post_stress_{i}" for i in range(25)]
POST_PERCEPTION_KEYS = [f"post_perception_{i}" for i in range(10)]

TREATMENT_OUTCOMES = [
    "volatility_composite_w1ref",
    "share_exact",
    "mpc_mean",
    "first_overdraft_month",
    "final_score",
    "total_debt_final",
    "post_stress_mean",
]

# Psychometric scales used in the heterogeneity/profile analysis.
EXPECTED_PRE_SCALE_ITEMS = {
    "agree":4, "bis":30, "cons":4, "dark":12, "dopa":7,
    "emo_acc":6, "emo_aware":5, "emo_imp":5, "emo_reg":10,
    "endo":7, "euda":6, "extra":4, "neg_aff":7, "neuro":4,
    "open":4, "oxyt":7, "reapp":5, "resil":5, "sero":7,
    "suppr":5, "swl":5, "who5":7
}

PRE_REVERSE_KEYS = {"sero_2"}

# Revised variants used only for scales whose earlier reliability audit
# showed a problematic item. The original scores remain available.
REVISED_SCALE_RULES = {
    # Locked after the N=448 psychometric audit.
    "dopa6": {"source": "dopa", "drop": ["dopa_3"], "reverse": []},
    "sero_v2": {"source": "sero", "drop": ["sero_3"], "reverse": ["sero_2"]},
    # Sensitivity only: reliability is not >= .70 in both waves.
    "open_v2": {"source": "open", "drop": ["open_3"], "reverse": []},
}

RAW_SOURCES = [
    {
        "name": "Prague",
        "sample_source": "Prague",
        "data_version": "Prague",
        "lab_online": "lab",
        "prefix": "PRG",
        "session_file": "PRAGA SESSION LENGTH & DEMOGRAPHICS.csv",
        "summary_file": "PRAGA SUMMARIES.csv",
        "monthly_file": "PRAGA DECIZII.csv",
        "pre_file": "PRAGA PSYCHOMETRIC PRE.csv",
        "post_file": "PRAGA PSYCHOMETRIC POST.csv",
        "quality_file": None,
    },
    {
        "name": "Prolific pre-Docker",
        "sample_source": "Prolific",
        "data_version": "preDocker",
        "lab_online": "online",
        "prefix": "PRE",
        "session_file": "participant_sessions_rows (3)(3).csv",
        "summary_file": "session_summaries_rows (5)(3).csv",
        "monthly_file": "month_results_rows (5)(3).csv",
        "pre_file": "psychometric_pre_answers_rows (1)(3).csv",
        "post_file": "psychometric_post_answers_rows (2)(2).csv",
        "quality_file": "quality_checks_rows (1)(3).csv",
    },
    {
        "name": "Prolific post-Docker",
        "sample_source": "Prolific",
        "data_version": "postDocker",
        "lab_online": "online",
        "prefix": "PST",
        "session_file": "participant_sessions_rows (8).csv",
        "summary_file": "session_summaries_rows (11).csv",
        "monthly_file": "month_results_rows (10).csv",
        "pre_file": "psychometric_pre_answers_rows (6) (1).csv",
        "post_file": "psychometric_post_answers_rows (7).csv",
        "quality_file": "quality_checks_rows (6).csv",
    },
]

# Expected locked results. These are regression tests, not inputs to estimation.
EXPECTED = {
    # Sample construction
    "all_sessions": 825,
    "prague_candidate": 247,
    "prague_locked": 193,
    "w1_candidate": 205,
    "w1_locked": 198,
    "w2_candidate": 265,
    "w2_locked": 250,
    "main_prolific": 448,
    "total_locked": 641,

    # Main behavioural results
    "w2_state_stress_change": 0.500,
    "w2_state_alpha_pre": 0.931,
    "w2_state_alpha_post": 0.933,
    "feedback_vol_d_w1": -0.365,
    "feedback_vol_d_w2": -0.286,
    "feedback_wave_interaction_p": 0.878,
    "debt_substitution_prolific_n": 207,

    # Broad payer profiles
    "profile_lower_n": 373,
    "profile_high_n": 75,

    # Final psychometric scoring / heterogeneity
    "dopa6_alpha_pooled": 0.756517,
    "sero_v2_alpha_pooled": 0.709455,
    "endo_raw_alpha_pooled": 0.602760,
    "psych_main_scale_n": 19,
    "psych_sensitivity_scale_n": 2,
    "profile_psych_auc": 0.565828,
    "debt_psych_dark_or": 1.381341,
    "debt_psych_extra_or": 1.384284,
    "debt_psych_dark_q": 0.012041,
    "debt_psych_extra_q": 0.012041,
    "profile_psych_q_lt_05_n": 0,
}


# ---------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------

def require_files(raw: Path) -> None:
    missing = []
    for spec in RAW_SOURCES:
        for field in ["session_file", "summary_file", "monthly_file", "pre_file", "post_file", "quality_file"]:
            fn = spec.get(field)
            if fn and not (raw / fn).exists():
                missing.append(fn)
    if missing:
        msg = "Missing required raw files:\n" + "\n".join(f"  - {x}" for x in missing)
        raise FileNotFoundError(msg)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def parse_json(value):
    if pd.isna(value):
        return {}
    if isinstance(value, dict):
        return value
    try:
        obj = json.loads(str(value))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def parse_answer(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    m = re.match(r"^\s*(-?\d+(?:[.,]\d+)?)", str(value))
    return float(m.group(1).replace(",", ".")) if m else np.nan


def iso_date(value):
    dt = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(dt):
        return ""
    return dt.strftime("%Y-%m-%d")


def cronbach_alpha(wide: pd.DataFrame) -> float:
    wide = wide.dropna()
    k = wide.shape[1]
    if k < 2 or len(wide) < 3:
        return np.nan
    total_var = wide.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return np.nan
    return (k / (k - 1)) * (1 - wide.var(ddof=1).sum() / total_var)


def cohens_d(group1, group0):
    """Cohen's d = mean(group1) - mean(group0), pooled SD."""
    y = pd.Series(group1).dropna().astype(float).to_numpy()
    x = pd.Series(group0).dropna().astype(float).to_numpy()
    n1, n0 = len(y), len(x)
    if n1 < 2 or n0 < 2:
        return np.nan
    sp = np.sqrt(((n1 - 1) * y.var(ddof=1) + (n0 - 1) * x.var(ddof=1)) / (n1 + n0 - 2))
    return (y.mean() - x.mean()) / sp if sp > 0 else np.nan


def compare_binary(df: pd.DataFrame, group: str, outcome: str) -> dict:
    x = df.loc[df[group].eq(0), outcome].dropna().astype(float)
    y = df.loc[df[group].eq(1), outcome].dropna().astype(float)
    test = st.ttest_ind(y, x, equal_var=False)
    return {
        "n0": len(x),
        "n1": len(y),
        "mean0": x.mean(),
        "mean1": y.mean(),
        "difference_1_minus_0": y.mean() - x.mean(),
        "cohens_d": cohens_d(y, x),
        "p_ttest": test.pvalue,
    }


def save_csv(df: pd.DataFrame, out: Path, name: str):
    df.to_csv(out / name, index=False)


# ---------------------------------------------------------------------
# STEP 1: HARMONISE RAW EXPORTS
# ---------------------------------------------------------------------

def harmonise_raw(raw: Path, out: Path):
    # The common instrument is defined from the Prague questionnaire,
    # which was the common instrument also used in the early Prolific waves.
    pr_pre = read_csv(raw / "PRAGA PSYCHOMETRIC PRE.csv")
    pr_post = read_csv(raw / "PRAGA PSYCHOMETRIC POST.csv")
    core_pre_keys = sorted(pr_pre["question_key"].dropna().astype(str).unique())
    core_post_keys = sorted(pr_post["question_key"].dropna().astype(str).unique())

    session_meta = {}
    session_rows = []
    summary_rows = []
    monthly_rows = []
    psych_rows = []
    quality_rows = []

    item_numeric = defaultdict(dict)
    pre_counts = defaultdict(int)
    post_counts = defaultdict(int)
    pre_core_counts = defaultdict(int)
    post_core_counts = defaultdict(int)
    month_sets = defaultdict(set)

    for spec in RAW_SOURCES:
        sessions = read_csv(raw / spec["session_file"]).copy()
        sessions = sessions.sort_values(["created_at", "id"]).reset_index(drop=True)

        for idx, row in sessions.iterrows():
            sid = str(row["id"])
            gid = f"{spec['prefix']}{idx + 1:04d}"
            checkpoint = parse_json(row.get("checkpoint"))
            demographics = parse_json(row.get("demographics"))
            key = (spec["data_version"], sid)

            meta = {
                "global_id": gid,
                "source_session_id": sid,
                "sample_source": spec["sample_source"],
                "data_version": spec["data_version"],
                "lab_online": spec["lab_online"],
                "experiment_date_utc": iso_date(row.get("created_at")),
                "scenario_version": checkpoint.get("scenario_version", ""),
                "demographics": demographics,
                "session": row.to_dict(),
            }
            session_meta[key] = meta

        # Psychometrics
        for phase, fn in [("pre", spec["pre_file"]), ("post", spec["post_file"])]:
            q = read_csv(raw / fn)
            for _, row in q.iterrows():
                sid = str(row["session_id"])
                key = (spec["data_version"], sid)
                meta = session_meta.get(key)
                gid = meta["global_id"] if meta else ""
                qkey = str(row["question_key"])
                val = parse_answer(row.get("answer_value"))
                item_numeric[key][qkey] = val

                if phase == "pre":
                    pre_counts[key] += 1
                    if qkey in core_pre_keys:
                        pre_core_counts[key] += 1
                else:
                    post_counts[key] += 1
                    if qkey in core_post_keys:
                        post_core_counts[key] += 1

                psych_rows.append({
                    "global_id": gid,
                    "source_session_id": sid,
                    "sample_source": spec["sample_source"],
                    "data_version": spec["data_version"],
                    "lab_online": spec["lab_online"],
                    "phase": phase,
                    "question_key": qkey,
                    "question_text": row.get("question_text", ""),
                    "answer_value_raw": row.get("answer_value", ""),
                    "answer_numeric": val,
                    "created_at": row.get("created_at", ""),
                })

        # Monthly
        monthly = read_csv(raw / spec["monthly_file"])
        for _, row in monthly.iterrows():
            sid = str(row["session_id"])
            key = (spec["data_version"], sid)
            meta = session_meta.get(key)
            gid = meta["global_id"] if meta else ""
            try:
                mn = int(float(row["month_number"]))
                month_sets[key].add(mn)
            except Exception:
                pass
            d = row.to_dict()
            d.update({
                "global_id": gid,
                "source_session_id": sid,
                "sample_source": spec["sample_source"],
                "data_version": spec["data_version"],
                "lab_online": spec["lab_online"],
                "experiment_date_utc": meta["experiment_date_utc"] if meta else "",
            })
            monthly_rows.append(d)

        # Summaries
        summaries = read_csv(raw / spec["summary_file"])
        for _, row in summaries.iterrows():
            sid = str(row["session_id"])
            key = (spec["data_version"], sid)
            meta = session_meta.get(key)
            d = row.to_dict()
            d.update({
                "global_id": meta["global_id"] if meta else "",
                "source_session_id": sid,
                "sample_source": spec["sample_source"],
                "data_version": spec["data_version"],
                "lab_online": spec["lab_online"],
                "experiment_date_utc": meta["experiment_date_utc"] if meta else "",
            })
            summary_rows.append(d)

        # Quality checks
        if spec["quality_file"]:
            qc = read_csv(raw / spec["quality_file"])
            for _, row in qc.iterrows():
                sid = str(row.get("app_session_id", ""))
                key = (spec["data_version"], sid)
                meta = session_meta.get(key)
                d = row.to_dict()
                d.update({
                    "global_id": meta["global_id"] if meta else "",
                    "source_session_id": sid,
                    "sample_source": spec["sample_source"],
                    "data_version": spec["data_version"],
                    "lab_online": spec["lab_online"],
                    "experiment_date_utc": meta["experiment_date_utc"] if meta else "",
                })
                quality_rows.append(d)

    # Summary lookup
    summaries_df = pd.DataFrame(summary_rows)
    summary_lookup = {}
    if not summaries_df.empty:
        for _, row in summaries_df.iterrows():
            summary_lookup[(row["data_version"], str(row["source_session_id"]))] = row.to_dict()

    participant_rows = []
    for key, meta in sorted(session_meta.items(), key=lambda kv: kv[1]["global_id"]):
        version, sid = key
        sr = meta["session"]
        vals = item_numeric.get(key, {})
        summ = summary_lookup.get(key, {})

        pre_core_n = pre_core_counts.get(key, 0)
        post_core_n = post_core_counts.get(key, 0)
        months_n = len(month_sets.get(key, set()))

        pre_state_vals = [vals.get(k, np.nan) for k in STATE_PRE_KEYS]
        post_state_vals = [vals.get(k, np.nan) for k in STATE_POST_KEYS]
        n_pre_state = int(pd.Series(pre_state_vals).notna().sum())
        n_post_state = int(pd.Series(post_state_vals).notna().sum())

        has_pre_core = int(pre_core_n == len(core_pre_keys))
        has_post_core = int(post_core_n == len(core_post_keys))
        has_24 = int(months_n >= 24)
        core_eligible = int(has_pre_core and has_post_core and has_24)
        stress_pair = int(n_pre_state == 7 and n_post_state == 7)

        score_frame = sr.get("score_frame", "")
        feedback = sr.get("monthly_score_feedback", "")

        row = {
            "global_id": meta["global_id"],
            "source_session_id": sid,
            "sample_source": meta["sample_source"],
            "data_version": version,
            "lab_online": meta["lab_online"],
            "experiment_date_utc": meta["experiment_date_utc"],
            "scenario_version": meta["scenario_version"],
            "experimental_condition": sr.get("experimental_condition", ""),
            "score_frame": score_frame,
            "monthly_score_feedback": feedback,
            "loss_frame": 1 if score_frame == "loss_frame" else (0 if score_frame == "gain_frame" else np.nan),
            "feedback_displayed": 1 if feedback == "displayed" else (0 if feedback == "hidden" else np.nan),
            "prolific_pid": sr.get("prolific_pid", ""),
            "status": sr.get("status", ""),
            "pre_core_items_n": pre_core_n,
            "post_core_items_n": post_core_n,
            "months_observed": months_n,
            "core_analysis_eligible": core_eligible,
            "state_stress_pre_items_n": n_pre_state,
            "state_stress_post_items_n": n_post_state,
            "extended_stress_eligible": int(core_eligible and stress_pair),
            "has_summary": int(bool(summ)),
        }

        # Keep the common post blocks in participant-wide form.
        for qkey in POST_STRESS_KEYS + POST_PERCEPTION_KEYS + STATE_PRE_KEYS + STATE_POST_KEYS + [
            "score_check", "score_perceived", "mcheck_avoid"
        ]:
            row[qkey] = vals.get(qkey, np.nan)

        if n_pre_state == 7:
            row["state_stress_pre_mean"] = float(np.nanmean(pre_state_vals))
        else:
            row["state_stress_pre_mean"] = np.nan

        if n_post_state == 7:
            row["state_stress_post_mean"] = float(np.nanmean(post_state_vals))
        else:
            row["state_stress_post_mean"] = np.nan

        if n_pre_state == 7 and n_post_state == 7:
            row["state_stress_delta"] = row["state_stress_post_mean"] - row["state_stress_pre_mean"]
        else:
            row["state_stress_delta"] = np.nan

        participant_rows.append(row)

    participants = pd.DataFrame(participant_rows)
    monthly = pd.DataFrame(monthly_rows)
    psych = pd.DataFrame(psych_rows)
    quality = pd.DataFrame(quality_rows)

    participants.to_csv(out / "harmonized_participants.csv", index=False)
    monthly.to_csv(out / "harmonized_monthly.csv", index=False)
    psych.to_csv(out / "harmonized_psychometrics_long.csv", index=False)
    summaries_df.to_csv(out / "harmonized_summaries.csv", index=False)
    quality.to_csv(out / "harmonized_quality_checks.csv", index=False)

    return participants, monthly, psych


# ---------------------------------------------------------------------
# STEP 2: LOCK ANALYTICAL SAMPLES
# ---------------------------------------------------------------------

def lock_samples(P: pd.DataFrame):
    P = P.copy()
    P["analysis_cohort"] = "EXCLUDE"
    P["exclude_reason"] = "outside locked analytical sample"

    pr_candidate = P["sample_source"].eq("Prague") & P["experiment_date_utc"].isin(PRAGUE_DATES)
    pr_valid = pr_candidate & P["core_analysis_eligible"].eq(1)
    P.loc[pr_candidate & ~pr_valid, "exclude_reason"] = "Prague candidate but incomplete core record"
    P.loc[pr_valid, ["analysis_cohort", "exclude_reason"]] = ["Prague", ""]

    w1_candidate = P["sample_source"].eq("Prolific") & P["experiment_date_utc"].isin(PROLIFIC_W1_DATES)
    w1_valid = w1_candidate & P["core_analysis_eligible"].eq(1)
    P.loc[w1_candidate & ~w1_valid, "exclude_reason"] = "W1 candidate but incomplete core record"
    P.loc[w1_valid, ["analysis_cohort", "exclude_reason"]] = ["Prolific_W1", ""]

    w2_candidate = P["sample_source"].eq("Prolific") & P["experiment_date_utc"].isin(PROLIFIC_W2_DATES)
    w2_valid = w2_candidate & P["core_analysis_eligible"].eq(1) & P["extended_stress_eligible"].eq(1)
    P.loc[w2_candidate & ~w2_valid, "exclude_reason"] = "W2 candidate but incomplete core/state-stress record"
    P.loc[w2_valid, ["analysis_cohort", "exclude_reason"]] = ["Prolific_W2", ""]

    P.loc[P["data_version"].eq("preDocker"), "exclude_reason"] = "pre-Docker platform/test sessions"
    P.loc[
        P["sample_source"].eq("Prolific") &
        P["experiment_date_utc"].isin({"2026-08-11","2026-08-12","2026-08-13","2026-08-14"}),
        "exclude_reason"
    ] = "post-Docker technical/developer sessions"
    P.loc[
        P["sample_source"].eq("Prolific") & P["experiment_date_utc"].eq(TECHNICAL_EXTENDED_DATE),
        "exclude_reason"
    ] = "technical test of extended questionnaire"

    locked = P[P["analysis_cohort"].ne("EXCLUDE")].copy()

    # Duplicate check in the locked Prolific samples.
    pp = locked[locked["sample_source"].eq("Prolific")]["prolific_pid"].dropna()
    pp = pp[pp.astype(str).str.len() > 0]
    if pp.duplicated().any():
        dup = pp[pp.duplicated(keep=False)]
        raise AssertionError(f"Duplicate Prolific IDs in locked sample: {dup.tolist()}")

    flow = pd.DataFrame([
        ["All harmonized sessions", len(P)],
        ["Prague candidate sessions (16-18 Jun)", int(pr_candidate.sum())],
        ["Prague locked analysis sample", int(pr_valid.sum())],
        ["Prolific W1 candidate sessions (15-18 Aug)", int(w1_candidate.sum())],
        ["Prolific W1 locked analysis sample", int(w1_valid.sum())],
        ["Prolific W2 candidate sessions (21,22,24 Aug)", int(w2_candidate.sum())],
        ["Prolific W2 locked analysis sample", int(w2_valid.sum())],
        ["Main Prolific sample W1+W2", int(w1_valid.sum() + w2_valid.sum())],
        ["Total locked sample", len(locked)],
    ], columns=["step", "n"])

    return P, locked, flow


# ---------------------------------------------------------------------
# STEP 3: BUILD ANALYSIS TABLES
# ---------------------------------------------------------------------

def action_class(row, eps=.01):
    payment = row["accepted_payment"]
    obligation = row["loan_obligation"]
    if payment <= eps:
        return "nothing"
    if row["overdraft_from_payment"] > eps:
        return "past_balance"
    if obligation > eps:
        if payment < obligation - eps:
            return "partial"
        if abs(payment - obligation) <= eps:
            return "exact"
        if payment > obligation + eps:
            return "extra_affordable"
    return "other"


def build_analysis_tables(P_locked: pd.DataFrame, M0: pd.DataFrame):
    ids = set(P_locked["global_id"])
    M = M0[M0["global_id"].isin(ids)].copy()

    numeric = [
        "month_number", "loan_obligation", "accepted_payment",
        "liquidity_before_payment", "overdraft_from_payment",
        "deficit_before_credit", "overdraft_final", "credit_final",
        "credit_interest", "overdraft_interest", "monthly_score",
        "score_repayment", "score_liquidity", "score_overdraft",
        "income_total", "expenses_total", "cash_final"
    ]
    for c in numeric:
        if c in M.columns:
            M[c] = pd.to_numeric(M[c], errors="coerce")

    cohort_map = P_locked.set_index("global_id")["analysis_cohort"]
    M["analysis_cohort"] = M["global_id"].map(cohort_map)
    M = M.sort_values(["global_id", "month_number"]).reset_index(drop=True)

    eps = .01
    M["action_class"] = M.apply(action_class, axis=1)
    M["outside_choice"] = (
        M["overdraft_from_payment"].gt(eps) &
        M["deficit_before_credit"].le(eps)
    ).astype(int)
    M["outside_forced"] = (
        M["overdraft_from_payment"].gt(eps) &
        M["deficit_before_credit"].gt(eps)
    ).astype(int)
    M["pay_ratio"] = M["accepted_payment"] / M["loan_obligation"].replace(0, np.nan)

    M["created_dt"] = pd.to_datetime(M["created_at"], errors="coerce", utc=True)
    M["latency_sec"] = M.groupby("global_id")["created_dt"].diff().dt.total_seconds()
    M["latency_z"] = M.groupby("global_id")["latency_sec"].transform(
        lambda s: (s - s.mean()) / s.std(ddof=1)
    )
    M["positive_surprise"] = M["month_number"].isin(POSITIVE_SURPRISE_MONTHS).astype(int)
    M["negative_cliff"] = M["month_number"].isin(NEGATIVE_CLIFF_MONTHS).astype(int)

    rows = []
    for gid, g in M.groupby("global_id"):
        g = g.sort_values("month_number")
        live = g[(g["month_number"] <= ACTIVE_LOAN_LAST_MONTH) & (g["loan_obligation"] > eps)].copy()
        precliff = g[g["month_number"] <= DEBT_SUBSTITUTION_LAST_MONTH]
        final = g[g["month_number"].eq(24)]
        if final.empty:
            continue
        final = final.iloc[-1]

        ratio = live["accepted_payment"] / live["loan_obligation"]
        payment_mean = live["accepted_payment"].mean()
        cv = live["accepted_payment"].std(ddof=1) / payment_mean if payment_mean else np.nan

        mpcs = []
        for month, windfall in WINDFALLS.items():
            baseline = g[g["month_number"].between(month - 3, month - 1)]["accepted_payment"].mean()
            at = g.loc[g["month_number"].eq(month), "accepted_payment"]
            mpcs.append((at.iloc[0] - baseline) / windfall if len(at) and pd.notna(baseline) else np.nan)

        in_od = g["overdraft_final"] > eps
        first_od = int(g.loc[in_od, "month_number"].min()) if in_od.any() else 25

        under = live["accepted_payment"] < live["loan_obligation"] - eps
        over = live["accepted_payment"] > live["loan_obligation"] + eps
        exact = np.abs(live["accepted_payment"] - live["loan_obligation"]) <= eps

        rows.append({
            "global_id": gid,
            "pay_ratio_mean": ratio.mean(),
            "pay_ratio_sd": ratio.std(ddof=1),
            "payment_cv": cv,
            "mean_abs_ratio_change": ratio.diff().abs().mean(),
            "share_exact": exact.mean(),
            "share_under": under.mean(),
            "share_over": over.mean(),
            "first_underpaid_month": int(live.loc[under, "month_number"].min()) if under.any() else 21,
            "first_overdraft_month": first_od,
            "mpc_mean": float(np.nanmean(mpcs)),
            "ever_outside_precliff": int(precliff["outside_choice"].any()),
            "n_outside_precliff": int(precliff["outside_choice"].sum()),
            "loan_final": final["credit_final"],
            "overdraft_final": final["overdraft_final"],
            "total_debt_final": final["credit_final"] + final["overdraft_final"],
            "interest_total": g["credit_interest"].sum() + g["overdraft_interest"].sum(),
            "total_repaid": g["accepted_payment"].sum(),
            "final_score": g["monthly_score"].mean(),
            "months_in_overdraft": int(in_od.sum()),
            "median_latency_sec": g["latency_sec"].median(),
        })

    A = pd.DataFrame(rows)
    participant_keep = [
        "global_id", "analysis_cohort", "sample_source", "experiment_date_utc",
        "experimental_condition", "loss_frame", "feedback_displayed",
        "prolific_pid", "state_stress_pre_mean", "state_stress_post_mean",
        "state_stress_delta", "score_check", "score_perceived", "mcheck_avoid"
    ]
    A = A.merge(P_locked[participant_keep], on="global_id", how="left")

    # Retrospective 25-item stress score, separate from the new state-stress block.
    ps = P_locked[["global_id"] + POST_STRESS_KEYS].copy()
    for c in POST_STRESS_KEYS:
        ps[c] = pd.to_numeric(ps[c], errors="coerce")
    for idx in POST_STRESS_REVERSE:
        ps[f"post_stress_{idx}"] = 6 - ps[f"post_stress_{idx}"]
    ps["post_stress_mean"] = ps[POST_STRESS_KEYS].mean(axis=1)
    ps.loc[ps[POST_STRESS_KEYS].notna().sum(axis=1) < 25, "post_stress_mean"] = np.nan
    A = A.merge(ps[["global_id", "post_stress_mean"]], on="global_id", how="left")

    # Freeze W1 volatility scaling and apply it unchanged to W2 and Prague.
    parts = ["pay_ratio_sd", "payment_cv", "mean_abs_ratio_change"]
    w1 = A[A["analysis_cohort"].eq("Prolific_W1")]
    mu = w1[parts].mean()
    sd = w1[parts].std(ddof=1)
    for c in parts:
        A[f"z_{c}_w1ref"] = (A[c] - mu[c]) / sd[c]
    A["volatility_composite_w1ref"] = A[[f"z_{c}_w1ref" for c in parts]].mean(axis=1)

    return A, M


# ---------------------------------------------------------------------
# STEP 4: MAIN ANALYSES
# ---------------------------------------------------------------------

def run_treatment_analysis(A):
    sweep = []
    for cohort in ["Prolific_W1", "Prolific_W2"]:
        d = A[A["analysis_cohort"].eq(cohort)]
        for factor in ["loss_frame", "feedback_displayed"]:
            tmp = []
            for outcome in TREATMENT_OUTCOMES:
                rec = {"cohort": cohort, "factor": factor, "outcome": outcome}
                rec.update(compare_binary(d, factor, outcome))
                tmp.append(rec)
            qvals = multipletests([r["p_ttest"] for r in tmp], method="fdr_bh")[1]
            for r, q in zip(tmp, qvals):
                r["q_BH_within_7"] = q
                sweep.append(r)
    sweep = pd.DataFrame(sweep)

    pooled = A[A["analysis_cohort"].isin(["Prolific_W1", "Prolific_W2"])].copy()
    pooled["wave2"] = pooled["analysis_cohort"].eq("Prolific_W2").astype(int)

    pooled_rows = []
    for outcome in ["volatility_composite_w1ref", "final_score", "total_debt_final", "interest_total", "months_in_overdraft"]:
        X = pooled[["feedback_displayed", "loss_frame", "wave2"]].copy()
        X["loss_x_feedback"] = pooled["loss_frame"] * pooled["feedback_displayed"]
        X = sm.add_constant(X)
        model = sm.OLS(pooled[outcome], X, missing="drop").fit(cov_type="HC3")
        for term in ["feedback_displayed", "loss_frame", "loss_x_feedback", "wave2"]:
            ci = model.conf_int().loc[term]
            pooled_rows.append({
                "outcome": outcome,
                "term": term,
                "coef": model.params[term],
                "se_HC3": model.bse[term],
                "p": model.pvalues[term],
                "ci_low": ci.iloc[0],
                "ci_high": ci.iloc[1],
            })
    pooled_results = pd.DataFrame(pooled_rows)

    # Direct replication/heterogeneity test for the volatility effect.
    X = pooled[["feedback_displayed", "loss_frame", "wave2"]].copy()
    X["loss_x_feedback"] = pooled["loss_frame"] * pooled["feedback_displayed"]
    X["feedback_x_wave2"] = pooled["feedback_displayed"] * pooled["wave2"]
    X = sm.add_constant(X)
    hetero = sm.OLS(pooled["volatility_composite_w1ref"], X).fit(cov_type="HC3")

    return sweep, pooled_results, hetero


def run_debt_substitution(A):
    rows = []
    for cohort in ["Prolific_W1", "Prolific_W2", "Prague", "Prolific_pooled"]:
        if cohort == "Prolific_pooled":
            d = A[A["analysis_cohort"].isin(["Prolific_W1", "Prolific_W2"])]
        else:
            d = A[A["analysis_cohort"].eq(cohort)]

        for outcome in ["loan_final", "overdraft_final", "total_debt_final", "interest_total", "total_repaid", "final_score"]:
            rec = {"cohort": cohort, "outcome": outcome}
            rec.update(compare_binary(d, "ever_outside_precliff", outcome))
            rows.append(rec)
    return pd.DataFrame(rows)


def run_state_stress(A, psych):
    d = A[A["analysis_cohort"].eq("Prolific_W2")].copy()
    ids = set(d["global_id"])
    q = psych[psych["global_id"].isin(ids)].copy()

    def alpha_for(prefix):
        w = q[q["question_key"].str.startswith(prefix, na=False)].pivot_table(
            index="global_id", columns="question_key", values="answer_numeric"
        ).dropna()
        return cronbach_alpha(w)

    alpha_pre = alpha_for("state_stress_pre_")
    alpha_post = alpha_for("state_stress_post_")

    paired = st.ttest_rel(d["state_stress_post_mean"], d["state_stress_pre_mean"])
    corr = st.pearsonr(d["state_stress_pre_mean"], d["state_stress_post_mean"])

    X = d[["loss_frame", "feedback_displayed", "state_stress_pre_mean"]].copy()
    X["loss_x_feedback"] = d["loss_frame"] * d["feedback_displayed"]
    X = sm.add_constant(X)
    anc = sm.OLS(d["state_stress_post_mean"], X).fit(cov_type="HC3")

    rows = [
        ["N", len(d), np.nan, np.nan, np.nan],
        ["Cronbach alpha PRE", alpha_pre, np.nan, np.nan, np.nan],
        ["Cronbach alpha POST", alpha_post, np.nan, np.nan, np.nan],
        ["Mean PRE", d["state_stress_pre_mean"].mean(), np.nan, np.nan, np.nan],
        ["Mean POST", d["state_stress_post_mean"].mean(), np.nan, np.nan, np.nan],
        ["Mean change POST-PRE", d["state_stress_delta"].mean(), d["state_stress_delta"].std(ddof=1), paired.statistic, paired.pvalue],
        ["PRE-POST correlation", corr.statistic, np.nan, np.nan, corr.pvalue],
        ["ANCOVA loss_frame", anc.params["loss_frame"], anc.bse["loss_frame"], np.nan, anc.pvalues["loss_frame"]],
        ["ANCOVA feedback_displayed", anc.params["feedback_displayed"], anc.bse["feedback_displayed"], np.nan, anc.pvalues["feedback_displayed"]],
        ["ANCOVA loss×feedback", anc.params["loss_x_feedback"], anc.bse["loss_x_feedback"], np.nan, anc.pvalues["loss_x_feedback"]],
    ]
    return pd.DataFrame(rows, columns=["measure", "estimate", "sd_or_se", "statistic", "p"]), d


def run_latency(M):
    rows = []
    for cohort in ["Prolific_W1", "Prolific_W2"]:
        d = M[
            M["analysis_cohort"].eq(cohort) &
            M["month_number"].between(6, 22)
        ].dropna(subset=["latency_z"]).copy()

        model = smf.ols(
            "latency_z ~ month_number + positive_surprise + negative_cliff",
            data=d
        ).fit(cov_type="cluster", cov_kwds={"groups": d["global_id"]})

        for term in ["month_number", "positive_surprise", "negative_cliff"]:
            ci = model.conf_int().loc[term]
            rows.append({
                "cohort": cohort,
                "term": term,
                "coef": model.params[term],
                "se_cluster": model.bse[term],
                "p": model.pvalues[term],
                "ci_low": ci.iloc[0],
                "ci_high": ci.iloc[1],
            })

        test = model.t_test("negative_cliff = positive_surprise")
        rows.append({
            "cohort": cohort,
            "term": "negative_minus_positive",
            "coef": model.params["negative_cliff"] - model.params["positive_surprise"],
            "se_cluster": float(np.asarray(test.sd).squeeze()),
            "p": float(np.asarray(test.pvalue).squeeze()),
            "ci_low": np.nan,
            "ci_high": np.nan,
        })
    return pd.DataFrame(rows)


def run_model_free_rl(M):
    d = M[M["analysis_cohort"].isin(["Prolific_W1", "Prolific_W2"])].copy()
    d = d.sort_values(["global_id", "month_number"])
    d["next_pay_ratio"] = d.groupby("global_id")["pay_ratio"].shift(-1)
    d["abs_change_next"] = (d["next_pay_ratio"] - d["pay_ratio"]).abs()
    d["next_action"] = d.groupby("global_id")["action_class"].shift(-1)
    d["repeat_next"] = (d["next_action"] == d["action_class"]).astype(float)
    d["near_optimal"] = d["action_class"].isin(["exact", "extra_affordable"]).astype(int)
    d["block"] = pd.cut(
        d["month_number"],
        bins=[0, 6, 12, 18, 24],
        labels=["1-6", "7-12", "13-18", "19-24"]
    )

    rows = []
    for cohort in ["Prolific_W1", "Prolific_W2"]:
        c = d[d["analysis_cohort"].eq(cohort)].copy()

        # Reward at t -> smaller adjustment at t+1.
        x = c[c["month_number"].le(19)].dropna(subset=["abs_change_next"]).copy()
        m1 = smf.ols(
            "abs_change_next ~ I(monthly_score/100) + C(month_number)",
            data=x
        ).fit(cov_type="cluster", cov_kwds={"groups": x["global_id"]})
        term = "I(monthly_score / 100)"
        rows.append({
            "cohort": cohort,
            "test": "reward -> smaller next adjustment",
            "estimate": m1.params[term],
            "p": m1.pvalues[term],
        })

        # Repeat action after within-person high vs low reward.
        x = c[c["next_action"].notna() & c["action_class"].ne("other")].copy()
        x["high_reward_within_person"] = x.groupby("global_id")["monthly_score"].transform(
            lambda s: (s >= s.median()).astype(int)
        )
        low = x.loc[x["high_reward_within_person"].eq(0), "repeat_next"].mean()
        high = x.loc[x["high_reward_within_person"].eq(1), "repeat_next"].mean()
        m2 = smf.ols("repeat_next ~ high_reward_within_person", data=x).fit(
            cov_type="cluster", cov_kwds={"groups": x["global_id"]}
        )
        rows.append({
            "cohort": cohort,
            "test": "repeat action: high minus low reward",
            "estimate": high - low,
            "p": m2.pvalues["high_reward_within_person"],
        })

        # Near-optimal linear trend, months 1-18.
        x = c[c["month_number"].le(18)].copy()
        m3 = smf.ols("near_optimal ~ month_number", data=x).fit(
            cov_type="cluster", cov_kwds={"groups": x["global_id"]}
        )
        rows.append({
            "cohort": cohort,
            "test": "near-optimal choice trend per month",
            "estimate": m3.params["month_number"],
            "p": m3.pvalues["month_number"],
        })

        for block, val in x.groupby("block", observed=True)["near_optimal"].mean().items():
            rows.append({
                "cohort": cohort,
                "test": f"near-optimal rate {block}",
                "estimate": val,
                "p": np.nan,
            })

    return pd.DataFrame(rows)


def run_cluster_replication(A):
    features = [
        "pay_ratio_mean", "share_under", "share_over",
        "first_underpaid_month", "pay_ratio_sd",
        "mpc_mean", "first_overdraft_month"
    ]
    rows = []
    for cohort in ["Prolific_W1", "Prolific_W2", "Prague"]:
        d = A[A["analysis_cohort"].eq(cohort)].dropna(subset=features).copy()
        X = StandardScaler().fit_transform(d[features])
        for k in range(2, 7):
            km = KMeans(n_clusters=k, n_init=200, random_state=42).fit(X)
            sizes = np.bincount(km.labels_)
            rows.append({
                "cohort": cohort,
                "k": k,
                "silhouette": silhouette_score(X, km.labels_),
                "smallest_cluster_n": int(sizes.min()),
                "largest_cluster_n": int(sizes.max()),
            })
    return pd.DataFrame(rows)



# ---------------------------------------------------------------------
# STEP 4B: REPAYMENT PROFILES + PSYCHOMETRICS
# ---------------------------------------------------------------------

def score_pre_psychometrics(psych: pd.DataFrame, participant_ids: set[str]):
    """
    Rebuild PRE psychometric scale scores from item-level data.

    Locked v2.2 scoring:
    - Only sero_2 is reverse-scored among the disputed items.
    - endo_6 is NOT reverse-scored.
    - dopa6 drops dopa_3.
    - sero_v2 reverses sero_2 and drops sero_3.
    - open_v2 drops open_3 and is sensitivity-only.
    """
    pre = psych[
        psych["phase"].eq("pre") &
        psych["global_id"].isin(participant_ids)
    ].copy()
    pre["value"] = pd.to_numeric(pre["answer_numeric"], errors="coerce")
    pre["scale"] = pre["question_key"].astype(str).str.replace(r"_\d+$", "", regex=True)

    score_parts = []
    alpha_rows = []

    # Original scores
    for scale, n_expected in EXPECTED_PRE_SCALE_ITEMS.items():
        g = pre[pre["scale"].eq(scale)].copy()
        w = g.pivot_table(index="global_id", columns="question_key", values="value")
        if w.empty:
            continue

        if scale == "sero" and "sero_2" in w.columns:
            w["sero_2"] = 6 - w["sero_2"]

        complete = (w.notna().sum(axis=1) == n_expected)
        score_parts.append(w.mean(axis=1).where(complete).rename(scale))
        alpha_rows.append({
            "scale": scale,
            "variant": "original",
            "n_items": w.shape[1],
            "alpha": cronbach_alpha(w),
        })

    # Revised variants
    for new_name, rule in REVISED_SCALE_RULES.items():
        source = rule["source"]
        n_expected = EXPECTED_PRE_SCALE_ITEMS[source]
        g = pre[pre["scale"].eq(source)].copy()
        w = g.pivot_table(index="global_id", columns="question_key", values="value")
        if w.empty:
            continue

        for key in rule.get("reverse", []):
            if key in w.columns:
                w[key] = 6 - w[key]

        complete = (w.notna().sum(axis=1) == n_expected)
        keep = [c for c in w.columns if c not in set(rule.get("drop", []))]
        w2 = w[keep].copy()

        score_parts.append(w2.mean(axis=1).where(complete).rename(new_name))
        alpha_rows.append({
            "scale": new_name,
            "variant": "revised",
            "n_items": w2.shape[1],
            "alpha": cronbach_alpha(w2),
        })

    return (
        pd.concat(score_parts, axis=1).reset_index(),
        pd.DataFrame(alpha_rows)
    )


def run_psychometric_audit(A: pd.DataFrame, psych: pd.DataFrame):
    """Reliability, item diagnostics, W1/W2 mean comparison, and scale selection."""
    cohort_ids = {
        "Prolific_all": set(A.loc[
            A["analysis_cohort"].isin(["Prolific_W1", "Prolific_W2"]), "global_id"
        ]),
        "W1": set(A.loc[A["analysis_cohort"].eq("Prolific_W1"), "global_id"]),
        "W2": set(A.loc[A["analysis_cohort"].eq("Prolific_W2"), "global_id"]),
    }

    rel_frames, score_frames, item_rows = [], [], []

    for cohort, ids in cohort_ids.items():
        scores, rel = score_pre_psychometrics(psych, ids)
        rel["cohort"] = cohort
        rel_frames.append(rel)
        scores["cohort"] = cohort
        score_frames.append(scores)

        pre = psych[
            psych["phase"].eq("pre") &
            psych["global_id"].isin(ids)
        ].copy()
        pre["value"] = pd.to_numeric(pre["answer_numeric"], errors="coerce")
        pre["scale"] = pre["question_key"].astype(str).str.replace(r"_\d+$", "", regex=True)

        for scale, n_expected in EXPECTED_PRE_SCALE_ITEMS.items():
            g = pre[pre["scale"].eq(scale)].copy()
            w = g.pivot_table(index="global_id", columns="question_key", values="value")
            if w.empty:
                continue
            if scale == "sero" and "sero_2" in w.columns:
                w["sero_2"] = 6 - w["sero_2"]

            full_alpha = cronbach_alpha(w)
            texts = (
                g[["question_key","question_text"]]
                .drop_duplicates("question_key")
                .set_index("question_key")["question_text"]
                .to_dict()
            )

            for item in w.columns:
                other = w.drop(columns=[item]).sum(axis=1)
                pair = pd.concat([w[item], other], axis=1).dropna()
                if (
                    len(pair) >= 3 and
                    pair.iloc[:,0].std(ddof=1) > 0 and
                    pair.iloc[:,1].std(ddof=1) > 0
                ):
                    rit = pair.corr().iloc[0,1]
                else:
                    rit = np.nan

                item_rows.append({
                    "cohort": cohort,
                    "scale": scale,
                    "item": item,
                    "question_text": texts.get(item, ""),
                    "mean": w[item].mean(),
                    "sd": w[item].std(ddof=1),
                    "corrected_item_total": rit,
                    "alpha_full": full_alpha,
                    "alpha_if_deleted": cronbach_alpha(w.drop(columns=[item])),
                    "reverse_scored_final": bool(scale == "sero" and item == "sero_2"),
                })

    reliability = pd.concat(rel_frames, ignore_index=True)
    item_diagnostics = pd.DataFrame(item_rows)

    # W1 vs W2 mean differences
    w1_scores = score_frames[1].copy()
    w2_scores = score_frames[2].copy()
    mean_rows = []
    scale_names = sorted(
        set(w1_scores.columns).intersection(w2_scores.columns)
        - {"global_id","cohort"}
    )
    for scale in scale_names:
        x = w1_scores[scale].dropna()
        y = w2_scores[scale].dropna()
        if len(x) < 2 or len(y) < 2:
            continue
        test = st.ttest_ind(y, x, equal_var=False)
        mean_rows.append({
            "scale": scale,
            "W1_mean": x.mean(),
            "W2_mean": y.mean(),
            "difference_W2_minus_W1": y.mean() - x.mean(),
            "cohens_d": cohens_d(y, x),
            "p": test.pvalue,
        })
    wave_means = pd.DataFrame(mean_rows)
    if len(wave_means):
        wave_means["q_BH"] = multipletests(wave_means["p"], method="fdr_bh")[1]
        wave_means = wave_means.sort_values("p").reset_index(drop=True)

    # Main scales: reliability >= .70 in BOTH W1 and W2.
    r1 = reliability[reliability["cohort"].eq("W1")].set_index("scale")["alpha"]
    r2 = reliability[reliability["cohort"].eq("W2")].set_index("scale")["alpha"]

    original_candidates = [
        "bis", "dark", "emo_acc", "emo_aware", "emo_imp", "emo_reg",
        "euda", "extra", "neg_aff", "neuro", "oxyt", "reapp", "resil",
        "suppr", "swl", "who5", "cons"
    ]
    main_scales = [
        s for s in original_candidates
        if s in r1.index and s in r2.index and r1[s] >= .70 and r2[s] >= .70
    ]
    for s in ["dopa6", "sero_v2"]:
        if s in r1.index and s in r2.index and r1[s] >= .70 and r2[s] >= .70:
            main_scales.append(s)

    sensitivity_scales = [s for s in ["open_v2", "agree"] if s in r1.index and s in r2.index]

    scale_sets = pd.DataFrame(
        [{"set":"main","scale":s} for s in main_scales] +
        [{"set":"sensitivity","scale":s} for s in sensitivity_scales] +
        [{"set":"excluded_weak","scale":"endo"}]
    )

    return {
        "reliability": reliability,
        "item_diagnostics": item_diagnostics,
        "wave_means": wave_means,
        "scale_sets": scale_sets,
        "main_scales": main_scales,
        "sensitivity_scales": sensitivity_scales,
        "scores_pooled": score_frames[0],
    }


def run_profiles_and_psychometrics(A: pd.DataFrame, psych: pd.DataFrame, audit: dict):
    """
    Repayment profiles and psychometric heterogeneity.

    The profile solution is descriptive. Main psychometric associations use
    logistic regression adjusted for wave, both randomized treatment factors,
    and their interaction.
    """
    features = [
        "pay_ratio_mean", "share_under", "share_over",
        "first_underpaid_month", "pay_ratio_sd",
        "mpc_mean", "first_overdraft_month"
    ]

    P = A[
        A["analysis_cohort"].isin(["Prolific_W1", "Prolific_W2"])
    ].dropna(subset=features).copy()

    Xraw = P[features].copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(Xraw)
    km = KMeans(n_clusters=2, n_init=500, random_state=42).fit(X)
    P["profile_raw"] = km.labels_

    centroids = P.groupby("profile_raw")[features].mean()
    high_cluster = int(centroids["pay_ratio_mean"].idxmax())
    P["payer_profile"] = P["profile_raw"].map({
        high_cluster: "High-repayment / early-overdraft",
        1-high_cluster: "Lower-repayment / delayed-overdraft"
    })

    behaviour_cols = features + [
        "loan_final","overdraft_final","total_debt_final",
        "interest_total","final_score","volatility_composite_w1ref",
        "ever_outside_precliff"
    ]
    counts = P["payer_profile"].value_counts().rename_axis("payer_profile").reset_index(name="n")
    summary = P.groupby("payer_profile")[behaviour_cols].mean().reset_index()
    summary = counts.merge(summary, on="payer_profile")
    summary["share_sample"] = summary["n"] / len(P)

    scores = audit["scores_pooled"].drop(columns=["cohort"], errors="ignore")
    D = P.merge(scores, on="global_id", how="left")
    D["wave2"] = D["analysis_cohort"].eq("Prolific_W2").astype(int)
    D["loss_x_feedback"] = D["loss_frame"] * D["feedback_displayed"]
    D["profile_high"] = D["payer_profile"].eq(
        "High-repayment / early-overdraft"
    ).astype(int)

    main_scales = audit["main_scales"]
    sensitivity_scales = audit["sensitivity_scales"]

    pooled_alpha = (
        audit["reliability"][audit["reliability"]["cohort"].eq("Prolific_all")]
        .set_index("scale")["alpha"].to_dict()
    )

    # Descriptive profile differences
    desc = []
    for scale in main_scales + sensitivity_scales:
        hi = D.loc[D["profile_high"].eq(1), scale].dropna()
        lo = D.loc[D["profile_high"].eq(0), scale].dropna()
        test = st.ttest_ind(hi, lo, equal_var=False)
        desc.append({
            "scale": scale,
            "analysis_set": "main" if scale in main_scales else "sensitivity",
            "alpha_pooled": pooled_alpha.get(scale, np.nan),
            "mean_high_repayment": hi.mean(),
            "mean_lower_repayment": lo.mean(),
            "cohens_d": cohens_d(hi, lo),
            "p": test.pvalue
        })
    desc = pd.DataFrame(desc)
    desc["q_BH"] = multipletests(desc["p"], method="fdr_bh")[1]
    desc = desc.sort_values("p").reset_index(drop=True)

    def adjusted_logit(outcome, scales):
        rows = []
        for scale in scales:
            dd = D[
                [outcome, scale, "wave2", "loss_frame",
                 "feedback_displayed", "loss_x_feedback"]
            ].dropna().copy()
            dd["z_trait"] = (
                (dd[scale] - dd[scale].mean()) / dd[scale].std(ddof=1)
            )
            XR = sm.add_constant(
                dd[["z_trait","wave2","loss_frame",
                    "feedback_displayed","loss_x_feedback"]]
            )
            model = sm.Logit(dd[outcome], XR).fit(disp=False)
            ci = model.conf_int().loc["z_trait"]
            rows.append({
                "scale": scale,
                "n": len(dd),
                "OR_per_SD": np.exp(model.params["z_trait"]),
                "OR_CI_low": np.exp(ci.iloc[0]),
                "OR_CI_high": np.exp(ci.iloc[1]),
                "p": model.pvalues["z_trait"]
            })
        out = pd.DataFrame(rows)
        out["q_BH"] = multipletests(out["p"], method="fdr_bh")[1]
        return out.sort_values("p").reset_index(drop=True)

    profile_adj = adjusted_logit("profile_high", main_scales)
    debt_adj = adjusted_logit("ever_outside_precliff", main_scales)
    profile_sens = adjusted_logit("profile_high", sensitivity_scales)
    debt_sens = adjusted_logit("ever_outside_precliff", sensitivity_scales)

    # Cross-validated discrimination of broad profile from baseline psychometrics
    clf = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, class_weight="balanced"))
    ])
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    auc = cross_val_score(clf, D[main_scales], D["profile_high"], cv=cv, scoring="roc_auc")
    prediction = pd.DataFrame([{
        "n": len(D),
        "n_scales": len(main_scales),
        "cv_folds": 10,
        "mean_auc": auc.mean(),
        "sd_auc": auc.std(ddof=0)
    }])

    # Exploratory continuous rank correlations
    corr_rows = []
    for scale in main_scales:
        for outcome in [
            "pay_ratio_mean","volatility_composite_w1ref",
            "first_overdraft_month","total_debt_final",
            "interest_total","final_score"
        ]:
            dd = D[[scale,outcome]].dropna()
            rho, pv = st.spearmanr(dd[scale], dd[outcome])
            corr_rows.append({
                "scale":scale, "outcome":outcome,
                "rho_spearman":rho, "p":pv, "n":len(dd)
            })
    corr = pd.DataFrame(corr_rows)
    corr["q_BH_all"] = multipletests(corr["p"], method="fdr_bh")[1]
    corr = corr.sort_values("p").reset_index(drop=True)

    Z = pd.DataFrame(X, columns=features, index=P.index)
    Z["payer_profile"] = P["payer_profile"].values
    fingerprints = Z.groupby("payer_profile")[features].mean().reset_index()

    return {
        "profile_assignments": P[[
            "global_id","analysis_cohort","payer_profile","profile_raw"
        ] + features].copy(),
        "profile_summary": summary,
        "profile_psych_descriptive": desc,
        "profile_psych_adjusted": profile_adj,
        "debt_psych_adjusted": debt_adj,
        "profile_psych_sensitivity": profile_sens,
        "debt_psych_sensitivity": debt_sens,
        "profile_prediction": prediction,
        "correlations": corr,
        "fingerprints": fingerprints,
        "analysis_data": D,
    }


def make_profile_figures(profile_results: dict, figdir: Path):
    """Generate the three secondary profile/psychometric figures."""
    figdir.mkdir(exist_ok=True)

    features = [
        "pay_ratio_mean", "share_under", "share_over",
        "first_underpaid_month", "pay_ratio_sd",
        "mpc_mean", "first_overdraft_month"
    ]
    labels = [
        "Payment ratio", "Underpay share", "Overpay share",
        "First underpay", "Payment volatility",
        "Windfall repayment", "First overdraft"
    ]

    # Behavioural profile fingerprints
    fp = (
        profile_results["fingerprints"]
        .set_index("payer_profile")[features]
        .T
    )
    ax = fp.plot(kind="bar", figsize=(10,5))
    ax.axhline(0, linewidth=1)
    ax.set_ylabel("Standardised mean (z)")
    ax.set_xlabel("")
    ax.set_title("Two broad repayment profiles in the pooled Prolific sample")
    ax.set_xticklabels(labels, rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(figdir / "06_payer_profiles_behavior.png", dpi=220)
    plt.close()

    # Descriptive psychometric profile differences: main reliable scales
    pp = (
        profile_results["profile_psych_descriptive"]
        .query("analysis_set == 'main'")
        .sort_values("cohens_d")
    )
    fig, ax = plt.subplots(figsize=(8,7))
    ax.barh(pp["scale"], pp["cohens_d"])
    ax.axvline(0, linewidth=1)
    ax.set_xlabel(
        "Cohen's d: high-repayment/early-overdraft minus "
        "lower-repayment/delayed-overdraft"
    )
    ax.set_title("Baseline psychometric differences between repayment profiles")
    plt.tight_layout()
    plt.savefig(figdir / "07_payer_profiles_psychometrics.png", dpi=220)
    plt.close()

    # Adjusted psychometric associations with voluntary debt substitution
    dp = profile_results["debt_psych_adjusted"].copy()
    dp["log_OR"] = np.log(dp["OR_per_SD"])
    dp = dp.sort_values("log_OR")
    fig, ax = plt.subplots(figsize=(8,7))
    ax.barh(dp["scale"], dp["log_OR"])
    ax.axvline(0, linewidth=1)
    ax.set_xlabel("Log odds ratio per 1 SD trait increase (adjusted model)")
    ax.set_title("Baseline psychometrics and voluntary debt substitution")
    plt.tight_layout()
    plt.savefig(figdir / "08_debt_substitution_psychometrics.png", dpi=220)
    plt.close()


# ---------------------------------------------------------------------
# STEP 5: FIGURES
# ---------------------------------------------------------------------

def make_figures(A, M, sweep, stress_w2, latency, clusters, figdir: Path):
    figdir.mkdir(exist_ok=True)

    def sweep_row(cohort, factor, outcome):
        return sweep[
            sweep["cohort"].eq(cohort) &
            sweep["factor"].eq(factor) &
            sweep["outcome"].eq(outcome)
        ].iloc[0]

    # Figure 1: feedback-volatility replication
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, cohort in enumerate(["Prolific_W1", "Prolific_W2"]):
        d = A[A["analysis_cohort"].eq(cohort)]
        x = d.loc[d["feedback_displayed"].eq(0), "volatility_composite_w1ref"].dropna()
        y = d.loc[d["feedback_displayed"].eq(1), "volatility_composite_w1ref"].dropna()
        diff = y.mean() - x.mean()
        se = np.sqrt(x.var(ddof=1)/len(x) + y.var(ddof=1)/len(y))
        ax.errorbar(i, diff, yerr=1.96*se, fmt="o", capsize=5)
    ax.axhline(0, linewidth=1)
    ax.set_xticks([0,1], ["Prolific W1\nn=198", "Prolific W2\nn=250"])
    ax.set_ylabel("Feedback effect on volatility composite\n(shown − hidden)")
    ax.set_title("Visible score reduces payment volatility in both Prolific waves")
    fig.tight_layout()
    fig.savefig(figdir / "01_feedback_volatility_replication.png", dpi=220)
    plt.close(fig)

    # Figure 2: debt substitution pooled
    pooled = A[A["analysis_cohort"].isin(["Prolific_W1", "Prolific_W2"])]
    means = pooled.groupby("ever_outside_precliff")[
        ["loan_final", "overdraft_final", "total_debt_final", "interest_total"]
    ].mean().T
    fig, ax = plt.subplots(figsize=(8, 5))
    means.plot(kind="bar", ax=ax)
    ax.set_ylabel("Euros")
    ax.set_title("Debt substitution changes debt composition more than total debt")
    ax.set_xticklabels(["Loan left", "Overdraft left", "Total debt", "Interest paid"], rotation=0)
    ax.legend(["Never before cliff", "Did at least once before cliff"])
    fig.tight_layout()
    fig.savefig(figdir / "02_debt_substitution_pooled.png", dpi=220)
    plt.close(fig)

    # Figure 3: stress pre-post
    fig, ax = plt.subplots(figsize=(6, 4.5))
    vals = [
        stress_w2["state_stress_pre_mean"].mean(),
        stress_w2["state_stress_post_mean"].mean()
    ]
    ses = [
        stress_w2["state_stress_pre_mean"].sem(),
        stress_w2["state_stress_post_mean"].sem()
    ]
    ax.errorbar([0,1], vals, yerr=np.asarray(ses)*1.96, fmt="o-", capsize=5)
    ax.set_xticks([0,1], ["Before simulator", "After simulator"])
    ax.set_ylabel("Mean state-stress score (1–5)")
    ax.set_title("State stress rises after the 24-month task")
    fig.tight_layout()
    fig.savefig(figdir / "03_state_stress_pre_post.png", dpi=220)
    plt.close(fig)

    # Figure 4: latency
    lr = latency[latency["term"].isin(["positive_surprise", "negative_cliff"])].copy()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    pos = np.arange(len(lr))
    yerr = [
        lr["coef"] - lr["ci_low"],
        lr["ci_high"] - lr["coef"]
    ]
    ax.errorbar(pos, lr["coef"], yerr=yerr, fmt="o", capsize=4)
    ax.axhline(0, linewidth=1)
    labels = [
        f"{r.cohort.replace('Prolific_','')}\n{r.term.replace('_',' ')}"
        for _, r in lr.iterrows()
    ]
    ax.set_xticks(pos, labels)
    ax.set_ylabel("Within-person SD units of decision time")
    ax.set_title("Negative financial shocks produce a larger pause than positive surprises")
    fig.tight_layout()
    fig.savefig(figdir / "04_latency_event_effects.png", dpi=220)
    plt.close(fig)

    # Figure 5: clustering
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for cohort, d in clusters.groupby("cohort"):
        ax.plot(d["k"], d["silhouette"], marker="o", label=cohort)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_title("The earlier four-profile solution does not replicate")
    ax.set_xticks([2,3,4,5,6])
    ax.legend()
    fig.tight_layout()
    fig.savefig(figdir / "05_cluster_replication.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------
# STEP 6: VALIDATION
# ---------------------------------------------------------------------

def validate(P_all, locked, flow, A, sweep, hetero, stress_results, profiles, psych_audit):
    checks = []

    def add(name, got, expected, tol=0):
        if isinstance(expected, float):
            ok = abs(float(got) - expected) <= tol
        else:
            ok = got == expected
        checks.append({
            "check": name,
            "got": got,
            "expected": expected,
            "tolerance": tol,
            "pass": bool(ok),
        })

    flow_map = dict(zip(flow["step"], flow["n"]))
    add("all sessions", len(P_all), EXPECTED["all_sessions"])
    add("Prague candidate", flow_map["Prague candidate sessions (16-18 Jun)"], EXPECTED["prague_candidate"])
    add("Prague locked", flow_map["Prague locked analysis sample"], EXPECTED["prague_locked"])
    add("W1 candidate", flow_map["Prolific W1 candidate sessions (15-18 Aug)"], EXPECTED["w1_candidate"])
    add("W1 locked", flow_map["Prolific W1 locked analysis sample"], EXPECTED["w1_locked"])
    add("W2 candidate", flow_map["Prolific W2 candidate sessions (21,22,24 Aug)"], EXPECTED["w2_candidate"])
    add("W2 locked", flow_map["Prolific W2 locked analysis sample"], EXPECTED["w2_locked"])
    add("main Prolific", flow_map["Main Prolific sample W1+W2"], EXPECTED["main_prolific"])
    add("total locked", flow_map["Total locked sample"], EXPECTED["total_locked"])

    def srow(cohort, factor, outcome):
        return sweep[
            sweep["cohort"].eq(cohort) &
            sweep["factor"].eq(factor) &
            sweep["outcome"].eq(outcome)
        ].iloc[0]

    add(
        "feedback volatility d W1",
        srow("Prolific_W1","feedback_displayed","volatility_composite_w1ref")["cohens_d"],
        EXPECTED["feedback_vol_d_w1"], 0.01
    )
    add(
        "feedback volatility d W2",
        srow("Prolific_W2","feedback_displayed","volatility_composite_w1ref")["cohens_d"],
        EXPECTED["feedback_vol_d_w2"], 0.01
    )
    add(
        "feedback x wave p",
        hetero.pvalues["feedback_x_wave2"],
        EXPECTED["feedback_wave_interaction_p"], 0.01
    )

    stress_map = dict(zip(stress_results["measure"], stress_results["estimate"]))
    add("W2 state stress change", stress_map["Mean change POST-PRE"], EXPECTED["w2_state_stress_change"], 0.01)
    add("W2 state alpha PRE", stress_map["Cronbach alpha PRE"], EXPECTED["w2_state_alpha_pre"], 0.01)
    add("W2 state alpha POST", stress_map["Cronbach alpha POST"], EXPECTED["w2_state_alpha_post"], 0.01)

    pooled = A[A["analysis_cohort"].isin(["Prolific_W1","Prolific_W2"])]
    add(
        "Prolific debt-substitution participants",
        int(pooled["ever_outside_precliff"].sum()),
        EXPECTED["debt_substitution_prolific_n"]
    )

    # Broad payer-profile checks
    profile_summary = profiles["profile_summary"].set_index("payer_profile")
    add(
        "Lower-repayment / delayed-overdraft profile N",
        int(profile_summary.loc["Lower-repayment / delayed-overdraft", "n"]),
        EXPECTED["profile_lower_n"]
    )
    add(
        "High-repayment / early-overdraft profile N",
        int(profile_summary.loc["High-repayment / early-overdraft", "n"]),
        EXPECTED["profile_high_n"]
    )

    # Psychometric audit checks
    rel = psych_audit["reliability"]
    rel_pool = rel[rel["cohort"].eq("Prolific_all")].set_index("scale")["alpha"]
    add("dopa6 alpha pooled", rel_pool["dopa6"], EXPECTED["dopa6_alpha_pooled"], 0.01)
    add("sero_v2 alpha pooled", rel_pool["sero_v2"], EXPECTED["sero_v2_alpha_pooled"], 0.01)
    add("endorphin raw alpha pooled", rel_pool["endo"], EXPECTED["endo_raw_alpha_pooled"], 0.01)
    add("main psychometric scale count", len(psych_audit["main_scales"]), EXPECTED["psych_main_scale_n"])
    add("sensitivity psychometric scale count", len(psych_audit["sensitivity_scales"]), EXPECTED["psych_sensitivity_scale_n"])

    # endo_6 must NOT be reverse-scored in v2.2.
    endo6 = psych_audit["item_diagnostics"][
        psych_audit["item_diagnostics"]["cohort"].eq("Prolific_all") &
        psych_audit["item_diagnostics"]["item"].eq("endo_6")
    ]
    add(
        "endo_6 reverse-scored flag",
        int(endo6["reverse_scored_final"].iloc[0]),
        0
    )

    # Profile discrimination from psychometrics should remain weak.
    pred = profiles["profile_prediction"].iloc[0]
    add("psychometric payer-profile AUC", pred["mean_auc"], EXPECTED["profile_psych_auc"], 0.02)

    # Adjusted debt-substitution heterogeneity.
    debt_adj = profiles["debt_psych_adjusted"].set_index("scale")
    add("adjusted debt substitution OR dark", debt_adj.loc["dark","OR_per_SD"], EXPECTED["debt_psych_dark_or"], 0.03)
    add("adjusted debt substitution OR extraversion", debt_adj.loc["extra","OR_per_SD"], EXPECTED["debt_psych_extra_or"], 0.03)
    add("adjusted debt substitution q dark", debt_adj.loc["dark","q_BH"], EXPECTED["debt_psych_dark_q"], 0.01)
    add("adjusted debt substitution q extraversion", debt_adj.loc["extra","q_BH"], EXPECTED["debt_psych_extra_q"], 0.01)

    profile_adj = profiles["profile_psych_adjusted"]
    add(
        "payer-profile psychometric associations with q<.05",
        int((profile_adj["q_BH"] < .05).sum()),
        EXPECTED["profile_psych_q_lt_05_n"]
    )

    return pd.DataFrame(checks)


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="Folder containing the original CSV exports")
    parser.add_argument("--out", default="replication_output", help="Output folder")
    args = parser.parse_args()

    raw = Path(args.raw).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    figdir = out / "figures"

    print(f"WiseCredit replication pipeline v{VERSION}")
    print(f"Raw data: {raw}")
    print(f"Output:   {out}")

    require_files(raw)

    print("\n[1/6] Harmonising raw exports...")
    P0, M0, psych = harmonise_raw(raw, out)

    print("[2/6] Locking analytical samples...")
    P_all, locked, flow = lock_samples(P0)
    P_all.to_csv(out / "sample_lock_all_sessions.csv", index=False)
    locked.to_csv(out / "sample_lock_locked_only.csv", index=False)
    flow.to_csv(out / "sample_flow.csv", index=False)

    print("[3/6] Building participant and monthly analysis tables...")
    A, M = build_analysis_tables(locked, M0)
    A.to_csv(out / "analysis_participant_locked.csv", index=False)
    M.drop(columns=["created_dt"]).to_csv(out / "analysis_monthly_locked.csv", index=False)

    print("[4/6] Running inferential analyses...")
    sweep, pooled, hetero = run_treatment_analysis(A)
    debt = run_debt_substitution(A)
    stress, stress_w2 = run_state_stress(A, psych)
    latency = run_latency(M)
    rl = run_model_free_rl(M)
    clusters = run_cluster_replication(A)
    psych_audit = run_psychometric_audit(A, psych)
    profiles = run_profiles_and_psychometrics(A, psych, psych_audit)

    save_csv(sweep, out, "treatment_sweep.csv")
    save_csv(pooled, out, "pooled_treatment_models.csv")
    save_csv(debt, out, "debt_substitution_results.csv")
    save_csv(stress, out, "state_stress_results.csv")
    save_csv(latency, out, "latency_results.csv")
    save_csv(rl, out, "model_free_RL_results.csv")
    save_csv(clusters, out, "cluster_replication.csv")

    save_csv(psych_audit["reliability"], out, "psychometric_reliability_all_w1_w2.csv")
    save_csv(psych_audit["item_diagnostics"], out, "psychometric_item_diagnostics_all_w1_w2.csv")
    save_csv(psych_audit["wave_means"], out, "psychometric_scale_means_w1_w2.csv")
    save_csv(psych_audit["scale_sets"], out, "psychometric_analysis_scale_sets.csv")

    save_csv(profiles["profile_assignments"], out, "payer_profile_assignments.csv")
    save_csv(profiles["profile_summary"], out, "payer_profile_summary.csv")
    save_csv(profiles["profile_psych_descriptive"], out, "payer_profile_psychometrics_descriptive.csv")
    save_csv(profiles["profile_psych_adjusted"], out, "payer_profile_psychometrics_adjusted.csv")
    save_csv(profiles["debt_psych_adjusted"], out, "debt_substitution_psychometrics_adjusted.csv")
    save_csv(profiles["profile_psych_sensitivity"], out, "payer_profile_psychometrics_sensitivity.csv")
    save_csv(profiles["debt_psych_sensitivity"], out, "debt_substitution_psychometrics_sensitivity.csv")
    save_csv(profiles["profile_prediction"], out, "payer_profile_psychometric_prediction.csv")
    save_csv(profiles["correlations"], out, "psychometric_behavior_correlations.csv")

    print("[5/6] Regenerating figures...")
    make_figures(A, M, sweep, stress_w2, latency, clusters, figdir)
    make_profile_figures(profiles, figdir)

    print("[6/6] Running reproducibility checks...")
    checks = validate(P_all, locked, flow, A, sweep, hetero, stress, profiles, psych_audit)
    checks.to_csv(out / "validation_checks.csv", index=False)

    failed = checks[~checks["pass"]]
    with open(out / "validation_report.txt", "w", encoding="utf-8") as f:
        f.write(f"WiseCredit replication pipeline v{VERSION}\n")
        f.write("=" * 72 + "\n\n")
        for _, r in checks.iterrows():
            status = "PASS" if r["pass"] else "FAIL"
            f.write(
                f"[{status}] {r['check']}: got={r['got']} "
                f"expected={r['expected']} tolerance={r['tolerance']}\n"
            )
        f.write("\n")
        if len(failed) == 0:
            f.write("RESULT: ALL LOCKED REPLICATION CHECKS PASSED\n")
        else:
            f.write(f"RESULT: {len(failed)} CHECK(S) FAILED\n")

    print("\nLocked samples:")
    print(flow.to_string(index=False))
    print()
    if len(failed) == 0:
        print("ALL LOCKED REPLICATION CHECKS PASSED")
        return 0
    else:
        print(f"{len(failed)} REPLICATION CHECK(S) FAILED")
        print(failed.to_string(index=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
