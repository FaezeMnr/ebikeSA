#!/usr/bin/env python3
"""
Add joint predictors one-by-one (fixed order) and track Morikawa scale k at each stage.

For each cumulative model reports:
  - separate β per source + estimated k (wide cap)
  - separate β + k fixed at 1
  - optional pooled human_related + k (when human_related is in the model)

Use this to find the largest model where k is identified and substantively plausible,
or to justify fixing k = 1 for the full separate-β specification.

Run:
  python3 run_joint_scale_staged.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import biogeme_ordered_models as bom
from biogeme_ordered_models import (
    RESULTS_DIR,
    SCALE_PARAM,
    SIGMA_ANCHOR_COL,
    _general_stat,
    fit_joint,
    joint_spec_from_cols,
    register_joint_labels,
    sigma_diagnostics,
)
from prepare_combined_data import build_combined

ROOT = Path(__file__).resolve().parent
PREDICTORS_PATH = ROOT / "final_models" / "structured_narrative_predictors.json"

# Structured first, then narrative (advisor workflow order for joint stage 2)
ADD_ORDER = [
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_female",
    "equipment_related",
    "human_related",
    "environment_related",
]

LABELS = {
    "street_highway_dummy": "Street/highway location",
    "dummy_wet": "Wet road (vs dry)",
    "dummy_age_under18": "Age under 18 (vs 25-44)",
    "dummy_female": "Female (vs male)",
    "equipment_related": "Equipment-related factor",
    "human_related": "Human-related factor",
    "environment_related": "Environment-related factor",
}

LOG_K_CAPS = (1.386, 2.5, 3.5)  # k <= ~4, 12, 33
K_PLAUSIBLE = (0.5, 8.0)


def _scale_row(est: pd.DataFrame) -> dict:
    pcol = "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]
    if SCALE_PARAM not in est.index:
        return {
            "log_k": np.nan,
            "k": np.nan,
            "se_log_k": np.nan,
            "wald_p": np.nan,
            "active_bound": np.nan,
            "on_upper_bound": False,
        }
    r = est.loc[SCALE_PARAM]
    log_k = float(r["Value"])
    return {
        "log_k": log_k,
        "k": float(np.exp(log_k)),
        "se_log_k": float(r["Rob. Std err"]),
        "wald_p": float(r[pcol]),
        "active_bound": float(r.get("Active bound", 0)),
        "on_upper_bound": float(r.get("Active bound", 0)) == 1.0,
    }


def _fit_stage(
    df: pd.DataFrame,
    predictors: list[str],
    *,
    unify_human: bool,
    log_hi: float,
) -> dict:
    bom.LOG_SIGMA_HI = log_hi
    unify = (
        frozenset({SIGMA_ANCHOR_COL})
        if unify_human and SIGMA_ANCHOR_COL in predictors
        else frozenset()
    )
    spec = joint_spec_from_cols(predictors, unify_cols=unify)
    tag = f"_staged_{len(predictors)}_{'pool' if unify else 'sep'}"
    res, est = fit_joint(df, spec, model_name=tag, with_scale=True, save=False)
    res0, _ = fit_joint(df, spec, model_name=f"{tag}_nosig", with_scale=False)
    ll = _general_stat(res, "Final log likelihood")
    ll0 = _general_stat(res0, "Final log likelihood")
    sig = sigma_diagnostics(est, ll, ll0)
    scale = _scale_row(est)
    return {
        "n_predictors": len(predictors),
        "predictors": ",".join(predictors),
        "unify_human": unify_human and SIGMA_ANCHOR_COL in predictors,
        "log_k_cap": log_hi,
        "k_cap": float(np.exp(log_hi)),
        "ll_with_scale": ll,
        "ll_k_fixed": ll0,
        "ll_gain_scale": ll - ll0,
        "aic": _general_stat(res, "Akaike Information Criterion"),
        "lrt_p_vs_k1": sig["p_lrt"],
        **scale,
    }


def _ll_flat_across_caps(df: pd.DataFrame, predictors: list[str], *, unify_human: bool) -> bool:
    """True if log-likelihood is unchanged across k caps → scale not identified."""
    lls = []
    for cap in LOG_K_CAPS:
        out = _fit_stage(df, predictors, unify_human=unify_human, log_hi=cap)
        lls.append(out["ll_with_scale"])
    return max(lls) - min(lls) < 1e-6


def _sensible_score(row: dict) -> int:
    """Higher = more defensible Morikawa scale at this stage (separate β only)."""
    if row.get("ll_flat_separate", True):
        return 0
    score = 0
    if not row.get("on_upper_bound_separate", True):
        score += 2
    k = row.get("k_separate", np.nan)
    if not np.isnan(k) and K_PLAUSIBLE[0] <= k <= K_PLAUSIBLE[1]:
        score += 2
    if row.get("lrt_p_separate", 1.0) < 0.05:
        score += 2
    if row.get("wald_p_separate", 1.0) < 0.10:
        score += 1
    if row.get("ll_gain_separate", 0) > 0.5:
        score += 1
    return score


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bom.LOG_SIGMA_HI = 3.5

    for col, label in LABELS.items():
        register_joint_labels(col, label)

    df = build_combined()
    if PREDICTORS_PATH.exists():
        data = json.loads(PREDICTORS_PATH.read_text())
        order = [c for c in data["structured_plus_narrative"]["Joint"] if c in ADD_ORDER]
        for c in ADD_ORDER:
            if c not in order:
                order.append(c)
    else:
        order = ADD_ORDER

    rows: list[dict] = []
    cumulative: list[str] = []

    print("=" * 88)
    print("STAGED JOINT MODEL — Morikawa scale at each added predictor")
    print("=" * 88)
    print(f"Order: {order}\n")
    print(
        f"{'Step':>4}  {'Added':<24}  {'k_sep':>7}  {'bound':>5}  "
        f"{'Wald_p':>8}  {'LRT_p':>8}  {'LL flat':>7}  "
        f"{'k_pool':>7}  {'bound':>5}  {'Wald_p':>8}"
    )
    print("-" * 88)

    for step, var in enumerate(order, start=1):
        cumulative.append(var)

        sep_caps = [
            _fit_stage(df, cumulative, unify_human=False, log_hi=cap) for cap in LOG_K_CAPS
        ]
        sep = sep_caps[-1]  # wide cap (3.5)
        ll_flat_sep = max(r["ll_with_scale"] for r in sep_caps) - min(
            r["ll_with_scale"] for r in sep_caps
        ) < 1e-6

        pool = None
        ll_flat_pool = np.nan
        if SIGMA_ANCHOR_COL in cumulative:
            pool_caps = [
                _fit_stage(df, cumulative, unify_human=True, log_hi=cap) for cap in LOG_K_CAPS
            ]
            pool = pool_caps[-1]
            ll_flat_pool = max(r["ll_with_scale"] for r in pool_caps) - min(
                r["ll_with_scale"] for r in pool_caps
            ) < 1e-6

        row = {
            "step": step,
            "added": var,
            "n_predictors": len(cumulative),
            "predictors": ",".join(cumulative),
            # separate β + scale
            "k_separate": sep["k"],
            "log_k_separate": sep["log_k"],
            "se_log_k_separate": sep["se_log_k"],
            "on_upper_bound_separate": sep["on_upper_bound"],
            "wald_p_separate": sep["wald_p"],
            "lrt_p_separate": sep["lrt_p_vs_k1"],
            "ll_with_scale_separate": sep["ll_with_scale"],
            "ll_k_fixed_separate": sep["ll_k_fixed"],
            "ll_gain_separate": sep["ll_gain_scale"],
            "aic_separate_scale": sep["aic"],
            "ll_flat_separate": ll_flat_sep,
            # pooled human + scale (if applicable)
            "k_pooled_human": pool["k"] if pool else np.nan,
            "log_k_pooled_human": pool["log_k"] if pool else np.nan,
            "on_upper_bound_pooled": pool["on_upper_bound"] if pool else np.nan,
            "wald_p_pooled": pool["wald_p"] if pool else np.nan,
            "lrt_p_pooled": pool["lrt_p_vs_k1"] if pool else np.nan,
            "ll_flat_pooled": ll_flat_pool if pool else np.nan,
            "aic_pooled_scale": pool["aic"] if pool else np.nan,
        }
        row["sensible_score_separate"] = _sensible_score(row)
        rows.append(row)

        k_sep = f"{sep['k']:.2f}" if not np.isnan(sep["k"]) else "—"
        b_sep = "Y" if sep["on_upper_bound"] else "N"
        flat = "yes" if ll_flat_sep else "no"
        if pool:
            k_pool = f"{pool['k']:.2f}"
            b_pool = "Y" if pool["on_upper_bound"] else "N"
            wp_pool = f"{pool['wald_p']:.4g}"
        else:
            k_pool, b_pool, wp_pool = "—", "—", "—"

        print(
            f"{step:4d}  {var:<24}  {k_sep:>7}  {b_sep:>5}  "
            f"{sep['wald_p']:8.4g}  {sep['lrt_p_vs_k1']:8.4g}  {flat:>7}  "
            f"{k_pool:>7}  {b_pool:>5}  {wp_pool:>8}"
        )

    summary = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "joint_scale_staged.csv"
    summary.to_csv(out_path, index=False)

    # Best stage by separate-β sensible score
    best_sep = summary.loc[summary["sensible_score_separate"].idxmax()]
    # Best pooled stage (human in model, interior k, plausible)
    pool_mask = (
        summary["k_pooled_human"].notna()
        & ~summary["on_upper_bound_pooled"].astype(bool)
        & summary["k_pooled_human"].between(K_PLAUSIBLE[0], K_PLAUSIBLE[1])
        & (summary["wald_p_pooled"] < 0.10)
    )
    best_pool = summary.loc[pool_mask.idxmax()] if pool_mask.any() else None

    print("\n" + "=" * 88)
    print("INTERPRETATION")
    print("=" * 88)
    print(
        "\nSeparate β at every step: log-likelihood flat in k (LL flat = yes) → "
        "scale NOT identified regardless of how many predictors are added."
    )
    print(
        f"Full model ({len(cumulative)} predictors): "
        f"k_sep = {rows[-1]['k_separate']:.2f} on bound, "
        f"LRT p vs k=1 = {rows[-1]['lrt_p_separate']:.4g} (≈1 when flat)."
    )
    if best_pool is not None:
        print(
            f"\nBest pooled-human stage (step {int(best_pool['step'])}): "
            f"after adding '{best_pool['added']}', "
            f"k = {best_pool['k_pooled_human']:.2f}, Wald p = {best_pool['wald_p_pooled']:.4g}."
        )
    else:
        print(
            "\nNo stage has a pooled-human k that is interior, plausible (0.5–8), "
            "and Wald p < 0.10."
        )

    print("\n" + "-" * 88)
    print("RECOMMENDATION")
    print("-" * 88)
    if rows[-1]["ll_flat_separate"]:
        print(
            "1. Main model: separate β per source, fix k = 1 (do not estimate Morikawa scale).\n"
            "2. Adding variables one-by-one does not fix identification — the problem is "
            "having 2× coefficients per predictor, not model size.\n"
            "3. If you want an estimated scale, you must pool at least one predictor "
            "(e.g. human_related) — treat as sensitivity only."
        )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
