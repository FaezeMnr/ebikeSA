#!/usr/bin/env python3
"""
Morikawa scale sensitivity: refit joint model with wider log(k) upper bound
and optional human_related pooling for identification.

Run:
  python3 run_morikawa_sensitivity.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import biogeme_ordered_models as bom
from biogeme_ordered_models import (
    RESULTS_DIR,
    SIGMA_ANCHOR_COL,
    _general_stat,
    build_joint_pub_table,
    fit_joint,
    joint_spec_from_cols,
    register_joint_labels,
    sigma_diagnostics,
)
from prepare_combined_data import build_combined

ROOT = Path(__file__).resolve().parent
PREDICTORS_PATH = ROOT / "final_models" / "structured_narrative_predictors.json"

LABELS = {
    "street_highway_dummy": "Street/highway location",
    "dummy_wet": "Wet road (vs dry)",
    "dummy_age_under18": "Age under 18 (vs 25-44)",
    "dummy_female": "Female (vs male)",
    "equipment_related": "Equipment-related factor",
    "human_related": "Human-related factor",
    "environment_related": "Environment-related factor",
}


def _fit_spec(
    df: pd.DataFrame,
    predictors: list[str],
    *,
    log_hi: float,
    unify_human: bool,
    tag: str,
) -> dict:
    bom.LOG_SIGMA_HI = log_hi
    unify = frozenset({SIGMA_ANCHOR_COL}) if unify_human and SIGMA_ANCHOR_COL in predictors else frozenset()
    spec = joint_spec_from_cols(predictors, unify_cols=unify)
    res, est = fit_joint(df, spec, model_name=f"Joint_morikawa_{tag}", with_scale=True, save=False)
    res_no, _ = fit_joint(df, spec, model_name=f"_Joint_morikawa_{tag}_nosig", with_scale=False)
    ll = _general_stat(res, "Final log likelihood")
    ll0 = _general_stat(res_no, "Final log likelihood")
    sig = sigma_diagnostics(est, ll, ll0)
    scale_row = est.loc[bom.SCALE_PARAM] if bom.SCALE_PARAM in est.index else None
    active_bound = float(scale_row.get("Active bound", 0)) if scale_row is not None else np.nan
    log_k = float(scale_row["Value"]) if scale_row is not None else np.nan
    return {
        "specification": tag,
        "log_k_upper_bound": log_hi,
        "k_max_allowed": float(np.exp(log_hi)),
        "unify_human_related": unify_human,
        "log_k_estimate": log_k,
        "k_estimate": float(np.exp(log_k)) if not np.isnan(log_k) else np.nan,
        "active_bound": active_bound,
        "on_upper_bound": active_bound == 1.0,
        "wald_p_scale": sig["p_wald"],
        "lrt_p_scale_vs_1": sig["p_lrt"],
        "n_obs": int(res.getGeneralStatistics()["Sample size"].value),
        "log_likelihood": ll,
        "aic": _general_stat(res, "Akaike Information Criterion"),
        "bic": _general_stat(res, "Bayesian Information Criterion"),
        "res": res,
        "est": est,
        "spec": spec,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(PREDICTORS_PATH.read_text())
    predictors = list(data["structured_plus_narrative"]["Joint"])

    for col, label in LABELS.items():
        if col in predictors:
            register_joint_labels(col, label)

    df = build_combined()
    OLD_LOG_K_HI = 1.386  # previous cap: k <= 4

    runs = [
        ("original_bound_k_le_4", OLD_LOG_K_HI, False),
        ("wide_bound_k_le_12", 2.5, False),
        ("wide_bound_plus_human_pooled", 2.5, True),
    ]

    rows: list[dict] = []
    best_est = None
    best_spec = None
    best_tag = None

    print("=" * 72)
    print("MORIKAWA SCALE SENSITIVITY — joint structured + narrative")
    print("=" * 72)
    print(f"Predictors: {predictors}\n")

    for tag, log_hi, unify_human in runs:
        out = _fit_spec(df, predictors, log_hi=log_hi, unify_human=unify_human, tag=tag)
        rows.append({k: v for k, v in out.items() if k not in {"res", "est", "spec"}})
        bound_note = "ON UPPER BOUND" if out["on_upper_bound"] else "interior"
        ab_disp = int(out["active_bound"]) if not np.isnan(out["active_bound"]) else "—"
        print(
            f"{tag}:\n"
            f"  log(k) cap = {log_hi:.3f}  (k <= {np.exp(log_hi):.2f})\n"
            f"  unify human_related = {unify_human}\n"
            f"  log(k) hat = {out['log_k_estimate']:.4f}  k = {out['k_estimate']:.3f}  "
            f"Active bound = {ab_disp}  ({bound_note})\n"
            f"  Wald p = {out['wald_p_scale']:.4g}  LRT p vs k=1 = {out['lrt_p_scale_vs_1']:.4g}\n"
            f"  LL = {out['log_likelihood']:.4f}  AIC = {out['aic']:.4f}\n"
        )
        if not out["on_upper_bound"]:
            best_est = out["est"]
            best_spec = out["spec"]
            best_tag = tag

    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_DIR / "morikawa_bound_sensitivity.csv", index=False)

    bom.LOG_SIGMA_HI = 3.5
    final = _fit_spec(
        df,
        predictors,
        log_hi=3.5,
        unify_human=True,
        tag="refit_pooled_human",
    )
    model_name = "Joint_severity_structured_plus_narrative_ordered_logit"
    fit_joint(df, final["spec"], model_name=model_name, with_scale=True, save=True)
    build_joint_pub_table(final["est"], final["spec"]).to_csv(
        RESULTS_DIR / f"{model_name}_pub_table.csv", index=False
    )
    final["est"].to_csv(RESULTS_DIR / f"{model_name}_parameters.csv", index=False)

    print("=" * 72)
    print("RECOMMENDATION")
    print("=" * 72)
    if final["on_upper_bound"]:
        print(
            f"log(k) still on upper bound at cap k <= {final['k_max_allowed']:.1f}. "
            "Scale not separately identified without pooling a predictor."
        )
    else:
        print(
            f"Preferred: pool human_related across sources.\n"
            f"  log(k) = {final['log_k_estimate']:.4f}, k = {final['k_estimate']:.3f} "
            f"(interior; Wald p = {final['wald_p_scale']:.4g})."
        )
    print(
        "\nWith fully separate betas, log(k) is NOT identified: "
        "likelihood is flat in k (same LL at every cap)."
    )
    print(f"\nSaved: {RESULTS_DIR / 'morikawa_bound_sensitivity.csv'}")
    print(f"Module LOG_SIGMA_HI = {bom.LOG_SIGMA_HI} (k <= {np.exp(bom.LOG_SIGMA_HI):.2f})")


if __name__ == "__main__":
    main()
