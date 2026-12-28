#!/usr/bin/env python3
"""
Run CPSRMS-only, NEISS-only, and joint stepwise ordered-logit models.

Bike / e-bike dummies are excluded from predictors (reserved for later stratification).
Joint model keeps 3 hospital and 7 police severity levels with separate thresholds.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ordered_logit_models import (
    fit_joint_bm_ordered_logit,
    stepwise_build,
)
from prepare_combined_data import build_combined

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"

# Shared predictors for joint model (no bike / e-bike)
JOINT_CANDIDATES = [
    "dummy_female",
    "log_age",
    "human_related",
    "equipment_related",
    "category_1_dummy",
    "category_2_dummy",
]

NEISS_EXTRA = [
    "street_highway_dummy",
    "home_dummy",
]

CPSRMS_EXTRA: list[str] = []


def _print_result(res) -> None:
    print(
        f"  {res.name}: n={res.n_obs}, LL={res.log_likelihood:.2f}, "
        f"AIC={res.aic:.2f}, BIC={res.bic:.2f}, converged={res.converged}"
    )
    if res.variables:
        for v in res.variables:
            p = res.pvalues.get(v, float("nan"))
            b = res.params.get(v, float("nan"))
            print(f"    {v}: coef={b:.4f}, p={p:.4g}")
    if res.extra:
        if "police_scale_sigma" in res.extra:
            print(
                f"    Police variance scale sigma = {res.extra['police_scale_sigma']:.4f} "
                f"(>1 = noisier police severity coding)"
            )
        if "last_lrt_p" in res.extra:
            print(f"    Last added variable LRT p = {res.extra['last_lrt_p']:.4g}")


def _history_to_rows(model_type: str, history) -> list[dict]:
    rows = []
    for r in history:
        row = {
            "model_type": model_type,
            "step": r.name,
            "variables": ",".join(r.variables),
            "n_obs": r.n_obs,
            "log_likelihood": r.log_likelihood,
            "aic": r.aic,
            "bic": r.bic,
            "converged": r.converged,
        }
        for v in r.variables:
            row[f"coef_{v}"] = r.params.get(v)
            row[f"p_{v}"] = r.pvalues.get(v)
        if r.extra:
            if "police_scale_sigma" in r.extra:
                row["police_scale_sigma"] = r.extra["police_scale_sigma"]
            if "last_lrt_p" in r.extra:
                row["last_lrt_p"] = r.extra["last_lrt_p"]
        rows.append(row)
    return rows


def main() -> None:
    OUT.mkdir(exist_ok=True)
    combined = build_combined()
    neiss = combined[combined["dataset_origin"] == "NEISS"].copy()
    cpsrms = combined[combined["dataset_origin"] == "CPSRMS"].copy()

    all_rows = []

    print("=" * 72)
    print("STEP 1: CPSRMS-only ordered logit (7 severity levels)")
    print("=" * 72)
    cps_history = stepwise_build(
        cpsrms,
        y_col="severity_level",
        candidate_vars=JOINT_CANDIDATES + CPSRMS_EXTRA,
        model_name="cpsrms",
    )
    for r in cps_history:
        _print_result(r)
    best_cps = cps_history[-1]
    print(f"Best CPSRMS model: {best_cps.variables}")
    all_rows.extend(_history_to_rows("cpsrms", cps_history))

    print("\n" + "=" * 72)
    print("STEP 2: NEISS-only ordered logit (3 severity levels)")
    print("=" * 72)
    neiss_history = stepwise_build(
        neiss,
        y_col="severity_level",
        candidate_vars=JOINT_CANDIDATES + NEISS_EXTRA,
        model_name="neiss",
    )
    for r in neiss_history:
        _print_result(r)
    best_neiss = neiss_history[-1]
    print(f"Best NEISS model: {best_neiss.variables}")
    all_rows.extend(_history_to_rows("neiss", neiss_history))

    print("\n" + "=" * 72)
    print("STEP 3: Joint BM model — 3 vs 7 severity levels, stepwise (LRT p<0.05)")
    print("=" * 72)
    joint_history = stepwise_build(
        combined,
        y_col="severity_level",
        candidate_vars=JOINT_CANDIDATES,
        model_name="joint",
        fit_fn=fit_joint_bm_ordered_logit,
        hospital_df=neiss,
        police_df=cpsrms,
        use_lrt=True,
    )
    for r in joint_history:
        _print_result(r)
    best_joint = joint_history[-1]
    print(f"Best joint model: {best_joint.variables}")
    all_rows.extend(_history_to_rows("joint_bm", joint_history))

    pd.DataFrame(all_rows).to_csv(OUT / "stepwise_model_comparison.csv", index=False)
    best_joint.params.to_csv(OUT / "best_joint_model_parameters.csv")
    best_cps.params.to_csv(OUT / "best_cpsrms_model_parameters.csv")
    best_neiss.params.to_csv(OUT / "best_neiss_model_parameters.csv")

    print(f"\nSaved combined data to {ROOT / 'combined_dataset.csv'}")
    print(f"Saved results to {OUT}/")


if __name__ == "__main__":
    main()
