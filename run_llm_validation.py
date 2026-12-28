#!/usr/bin/env python3
"""
Validate narrative / LLM-style extraction against structured database fields.

Primary comparison (CPSRMS):
  street_highway_db  — ir_localename == "Street or Highway" (original Excel field)
  street_highway_narr — regex cues in ir_incidentnarrative

Identical CPSRMS ordered-logit specifications are fit with each coding; coefficients
and fit statistics should be similar when the two codings agree.

Secondary comparisons (agreement only):
  timeclass_db  — legacy research coding (CPSRMS_with_dummies.csv)
  timeclass_narr — dark/night regex on narrative
  ebike_db / ebike_narr — pp_productcode 3215 vs narrative vehicle type
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from biogeme_ordered_models import (
    RESULTS_DIR,
    _general_stat,
    build_pub_table,
    fit_cpsrms,
    spec_from_cols,
)
from cpsrms_locale import street_highway_from_db, street_highway_from_narrative
from prepare_combined_data import build_combined

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Data"
LEGACY_PATH = DATA_DIR / "CPSRMS_with_dummies.csv"
FILTERED_PATH = DATA_DIR / "CPSRMS_from_original_filtered.csv"

_DARK_TIME_RE = re.compile(
    r"\b(?:dark|darkness|night|nighttime|midnight|dusk|dawn|evening|after dark)\b",
    re.IGNORECASE,
)


def _derive_timeclass(narrative: pd.Series) -> pd.Series:
    dark = narrative.astype(str).str.contains(_DARK_TIME_RE, na=False)
    return dark.map({True: 2, False: 1}).astype(int)

# Base predictors for DB vs narrative validation (Stage 1 structured CPSRMS model).
# Updated after run_structured_narrative_models.py; fallback if JSON missing.
DEFAULT_STRUCTURED_CPSRMS = [
    "dummy_age_under18",
    "dummy_female",
    "dummy_wet",
    "dummy_rural",
    "dummy_season_spring",
]
VALIDATION_COL = "street_highway_dummy"


def _load_base_predictors() -> list[str]:
    path = ROOT / "final_models" / "structured_narrative_predictors.json"
    if path.exists():
        data = json.loads(path.read_text())
        return list(data["structured"]["CPSRMS"])
    return list(DEFAULT_STRUCTURED_CPSRMS)

LABELS = {
    VALIDATION_COL: "Street/highway locale (validation predictor)",
}


def _agreement_row(
    variable: str,
    db_col: str,
    narr_col: str,
    df: pd.DataFrame,
) -> dict:
    sub = df[[db_col, narr_col]].dropna()
    if sub.empty:
        return {
            "variable": variable,
            "n_overlap": 0,
            "pct_agreement": np.nan,
            "db_positive_n": 0,
            "narr_positive_n": 0,
            "db_col": db_col,
            "narr_col": narr_col,
        }
    agree = (sub[db_col] == sub[narr_col]).mean()
    return {
        "variable": variable,
        "n_overlap": int(len(sub)),
        "pct_agreement": round(100 * agree, 2),
        "db_positive_n": int(sub[db_col].sum()),
        "narr_positive_n": int(sub[narr_col].sum()),
        "db_col": db_col,
        "narr_col": narr_col,
    }


def _load_cpsrms_frame() -> pd.DataFrame:
    combined = build_combined()
    cps = combined[combined["dataset_origin"] == "CPSRMS"].copy()
    extra = pd.read_csv(
        FILTERED_PATH,
        usecols=["ir_incidentreportid", "ir_localename", "pp_productcode"],
    )
    narr = pd.read_csv(
        FILTERED_PATH,
        usecols=["ir_incidentreportid", "ir_incidentnarrative"],
    )
    cps = cps.merge(extra, on="ir_incidentreportid", how="left", validate="one_to_one")
    if "ir_incidentnarrative" not in cps.columns:
        cps = cps.merge(narr, on="ir_incidentreportid", how="left", validate="one_to_one")
    cps["street_highway_db"] = street_highway_from_db(cps["ir_localename"])
    cps["street_highway_narr"] = street_highway_from_narrative(cps["ir_incidentnarrative"])
    cps["timeclass_narr"] = _derive_timeclass(cps["ir_incidentnarrative"])

    if LEGACY_PATH.exists():
        legacy = pd.read_csv(LEGACY_PATH, usecols=["ir_incidentreportid", "timeclass"])
        legacy = legacy.drop_duplicates("ir_incidentreportid", keep="first")
        cps = cps.merge(
            legacy.rename(columns={"timeclass": "timeclass_db"}),
            on="ir_incidentreportid",
            how="left",
        )
    else:
        cps["timeclass_db"] = pd.NA

    cps["ebike_db"] = (pd.to_numeric(cps["pp_productcode"], errors="coerce") == 3215).astype("Int64")
    cps["ebike_narr"] = cps["dummy_ebike"].astype("Int64")
    return cps


def _fit_validation_model(
    df: pd.DataFrame,
    validation_source: str,
    *,
    model_tag: str,
    base_predictors: list[str],
    restrict_ids: pd.Index | None = None,
) -> tuple[object, pd.DataFrame, int]:
    from biogeme_ordered_models import PARAM_LABELS, beta_name

    tmp = df.copy()
    if restrict_ids is not None:
        tmp = tmp.loc[tmp["ir_incidentreportid"].isin(restrict_ids)].copy()
    if validation_source == "db":
        tmp[VALIDATION_COL] = tmp["street_highway_db"]
    else:
        tmp[VALIDATION_COL] = tmp["street_highway_narr"]

    cols = base_predictors + [VALIDATION_COL]
    for col in cols:
        label = LABELS.get(col)
        if label:
            PARAM_LABELS[beta_name(col)] = label

    spec = spec_from_cols(cols)
    model_name = f"_validation_street_highway_{model_tag}"
    res, est = fit_cpsrms(tmp, spec, model_name=model_name, save=False)
    n_obs = int(res.getGeneralStatistics()["Sample size"].value)
    return res, est, n_obs


def _coef_table(est: pd.DataFrame, spec_cols: list[str], *, source: str) -> pd.DataFrame:
    pcol = "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]
    rows = []
    for col in spec_cols:
        bname = f"B_{col.upper()}"
        if bname not in est.index:
            continue
        r = est.loc[bname]
        rows.append(
            {
                "source_coding": source,
                "predictor": col,
                "coefficient": float(r["Value"]),
                "robust_se": float(r.get("Rob. std err.", np.nan)),
                "robust_p": float(r[pcol]),
            }
        )
    return pd.DataFrame(rows)


def _fit_summary(res, *, source: str, n_obs: int, n_base: int) -> dict:
    return {
        "source_coding": source,
        "n_obs": n_obs,
        "n_predictors": n_base + 1,
        "log_likelihood": _general_stat(res, "Final log likelihood"),
        "aic": _general_stat(res, "Akaike Information Criterion"),
        "bic": _general_stat(res, "Bayesian Information Criterion"),
    }


def _fit_timeclass_pair(df: pd.DataFrame, base_predictors: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ordered logit on rows with both timeclass codings (legacy overlap)."""
    from biogeme_ordered_models import PARAM_LABELS, beta_name

    overlap = df.dropna(subset=["timeclass_db", "timeclass_narr"]).copy()
    if overlap.empty:
        return pd.DataFrame(), pd.DataFrame()

    cols = base_predictors + ["timeclass"]
    fit_rows = []
    coef_rows = []

    for source, col_src in (("db", "timeclass_db"), ("narr", "timeclass_narr")):
        tmp = overlap.copy()
        tmp["timeclass"] = tmp[col_src]
        PARAM_LABELS[beta_name("timeclass")] = "Dark/night time class (validation)"
        spec = spec_from_cols(cols)
        res, est = fit_cpsrms(tmp, spec, model_name=f"_validation_timeclass_{source}", save=False)
        n_obs = int(res.getGeneralStatistics()["Sample size"].value)
        fit_rows.append(_fit_summary(res, source=source, n_obs=n_obs, n_base=len(base_predictors)))
        coef_rows.append(_coef_table(est, cols, source=source))

    return pd.DataFrame(fit_rows), pd.concat(coef_rows, ignore_index=True)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    base_predictors = _load_base_predictors()
    cps = _load_cpsrms_frame()

    agreement = pd.DataFrame(
        [
            _agreement_row("street_highway", "street_highway_db", "street_highway_narr", cps),
            _agreement_row("timeclass", "timeclass_db", "timeclass_narr", cps),
            _agreement_row("ebike", "ebike_db", "ebike_narr", cps),
        ]
    )
    agreement.to_csv(RESULTS_DIR / "validation_agreement_summary.csv", index=False)

    # Crosstab for primary variable
    sh = cps[["street_highway_db", "street_highway_narr"]].dropna()
    ct = pd.crosstab(sh["street_highway_db"], sh["street_highway_narr"], rownames=["db"], colnames=["narr"])
    ct.to_csv(RESULTS_DIR / "validation_street_highway_crosstab.csv")

    # Street/highway model comparison on the same listwise-complete overlap
    overlap_ids = cps.dropna(subset=["street_highway_db", "street_highway_narr"])["ir_incidentreportid"]
    need = ["severity_level", *base_predictors, "street_highway_db", "street_highway_narr"]
    common = cps.dropna(subset=need)
    common_ids = common["ir_incidentreportid"]

    res_db, est_db, n_db = _fit_validation_model(
        cps, "db", model_tag="db", base_predictors=base_predictors, restrict_ids=common_ids
    )
    res_narr, est_narr, n_narr = _fit_validation_model(
        cps, "narr", model_tag="narr", base_predictors=base_predictors, restrict_ids=common_ids
    )

    fit_cmp = pd.DataFrame(
        [
            _fit_summary(res_db, source="database (ir_localename)", n_obs=n_db, n_base=len(base_predictors)),
            _fit_summary(res_narr, source="narrative (regex)", n_obs=n_narr, n_base=len(base_predictors)),
        ]
    )
    fit_cmp["delta_log_likelihood"] = fit_cmp["log_likelihood"] - fit_cmp["log_likelihood"].iloc[0]
    fit_cmp["n_agreement_overlap"] = int(len(overlap_ids))
    fit_cmp.to_csv(RESULTS_DIR / "validation_street_highway_model_comparison.csv", index=False)

    spec_cols = base_predictors + [VALIDATION_COL]
    coef_cmp = pd.concat(
        [
            _coef_table(est_db, spec_cols, source="database (ir_localename)"),
            _coef_table(est_narr, spec_cols, source="narrative (regex)"),
        ],
        ignore_index=True,
    )
    coef_cmp.to_csv(RESULTS_DIR / "validation_street_highway_coefficients.csv", index=False)

    build_pub_table(est_db, spec_from_cols(spec_cols)).to_csv(
        RESULTS_DIR / "validation_street_highway_db_pub_table.csv", index=False
    )
    build_pub_table(est_narr, spec_from_cols(spec_cols)).to_csv(
        RESULTS_DIR / "validation_street_highway_narr_pub_table.csv", index=False
    )

    # Timeclass on legacy overlap
    tc_fit, tc_coef = _fit_timeclass_pair(cps, base_predictors)
    if not tc_fit.empty:
        tc_fit["delta_log_likelihood"] = tc_fit["log_likelihood"] - tc_fit["log_likelihood"].iloc[0]
        tc_fit.to_csv(RESULTS_DIR / "validation_timeclass_model_comparison.csv", index=False)
        tc_coef.to_csv(RESULTS_DIR / "validation_timeclass_coefficients.csv", index=False)

    print("=" * 72)
    print("LLM / NARRATIVE VALIDATION — CPSRMS")
    print("=" * 72)
    print("\nAgreement (structured vs narrative-derived):")
    print(agreement.to_string(index=False))

    print("\nStreet/highway ordered-logit comparison (same predictors + locale indicator):")
    print(fit_cmp.to_string(index=False))

    shared = coef_cmp[coef_cmp["predictor"].isin(base_predictors)]
    pivot = shared.pivot(index="predictor", columns="source_coding", values="coefficient")
    if pivot.shape[1] == 2:
        pivot["abs_diff"] = (pivot.iloc[:, 0] - pivot.iloc[:, 1]).abs()
        print("\nShared predictor coefficients (absolute difference):")
        print(pivot.round(4).to_string())

    if not tc_fit.empty:
        print("\nTimeclass validation (legacy overlap sample only):")
        print(tc_fit.to_string(index=False))

    print(f"\nResults saved under {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
