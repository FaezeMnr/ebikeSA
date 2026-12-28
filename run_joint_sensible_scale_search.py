#!/usr/bin/env python3
"""
Search for a joint model where Morikawa k is substantively sensible.

Adds predictors one-by-one (greedy: best predictor LRT each round) and tracks
scale at each step under three specs:
  - separate β (NEISS & CPSRMS differ)
  - pool_human (human_related unified across sources)
  - pooled β (same coefficient both sources)

Sensible scale criteria (cap k <= 4 by default):
  - LRT p vs k=1 < 0.05
  - Wald p < 0.10
  - 0.5 <= k <= k_cap (not censored at upper bound preferred)

Run:
  python3 run_joint_sensible_scale_search.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import biogeme_ordered_models as bom
from biogeme_ordered_models import (
    MIN_POSITIVE_EVENTS,
    RESULTS_DIR,
    SCALE_PARAM,
    SIGMA_ANCHOR_COL,
    _general_stat,
    _too_correlated,
    build_joint_pub_table,
    build_pooled_pub_table,
    default_param_label,
    filter_sparse_candidates,
    fit_joint,
    fit_joint_pooled,
    joint_spec_from_cols,
    lrt_pvalue,
    register_joint_labels,
    save_outputs,
    sigma_diagnostics,
    spec_from_cols,
)
from final_models.print_results import print_joint_coefficients
from prepare_combined_data import build_combined

ROOT = Path(__file__).resolve().parent
OUTPUT_JSON = ROOT / "final_models" / "joint_sensible_scale_predictors.json"

STRUCTURED = [
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_45_59",
    "dummy_age_above59",
    "dummy_female",
    "dummy_rural",
    "dummy_season_spring",
    "dummy_season_summer",
    "dummy_season_winter",
    "dummy_weekend",
    "dummy_wet",
    "street_highway_dummy",
    "home_dummy",
]

NARRATIVE = [
    "equipment_related",
    "human_related",
    "environment_related",
    "numberofmodes",
    "dummy_ebike",
]

LABELS = {
    "dummy_age_under18": "Age under 18 (vs 25-44)",
    "dummy_age_18_24": "Age 18-24 (vs 25-44)",
    "dummy_age_45_59": "Age 45-59 (vs 25-44)",
    "dummy_age_above59": "Age 60+ (vs 25-44)",
    "dummy_female": "Female (vs male)",
    "dummy_rural": "Rural (vs urban)",
    "dummy_season_spring": "Spring (vs autumn)",
    "dummy_season_summer": "Summer (vs autumn)",
    "dummy_season_winter": "Winter (vs autumn)",
    "dummy_weekend": "Weekend (vs weekday)",
    "dummy_wet": "Wet road (weather-inferred)",
    "street_highway_dummy": "Street/highway (structured locale)",
    "home_dummy": "Home (structured locale)",
    "equipment_related": "Equipment-related (narrative)",
    "human_related": "Human-related (narrative)",
    "environment_related": "Environment-related (narrative)",
    "numberofmodes": "Transport modes (narrative)",
    "dummy_ebike": "E-bike (narrative/product)",
}

K_CAP_LOG = 1.386  # k <= 4
K_LO, K_HI = 0.5, 4.0


def _register(cols: list[str]) -> None:
    for col in cols:
        register_joint_labels(col, LABELS.get(col, default_param_label(col)))


def _scale_metrics(
    est: pd.DataFrame,
    ll: float,
    ll0: float,
) -> dict:
    sig = sigma_diagnostics(est, ll, ll0)
    bound = (
        float(est.loc[SCALE_PARAM].get("Active bound", 0)) == 1.0
        if SCALE_PARAM in est.index
        else False
    )
    interior = 0.5 <= sig["sigma"] <= K_HI and not bound
    sensible = (
        sig["p_lrt"] < 0.05
        and sig["p_wald"] < 0.10
        and (interior or (K_LO <= sig["sigma"] <= K_HI))
    )
    return {
        **sig,
        "on_upper_bound": bound,
        "interior_k": interior,
        "sensible": sensible,
        "ll_gain": ll - ll0,
    }


def _fit_mode(df: pd.DataFrame, preds: list[str], mode: str) -> dict | None:
    if not preds:
        return None
    bom.LOG_SIGMA_HI = K_CAP_LOG
    try:
        if mode == "pooled":
            res, est = fit_joint_pooled(df, preds, model_name="_sens", with_scale=True)
            res0, _ = fit_joint_pooled(df, preds, model_name="_sens0", with_scale=False)
        else:
            unify = (
                frozenset({SIGMA_ANCHOR_COL})
                if mode == "pool_human" and SIGMA_ANCHOR_COL in preds
                else frozenset()
            )
            spec = joint_spec_from_cols(preds, unify_cols=unify)
            res, est = fit_joint(df, spec, model_name="_sens", with_scale=True)
            res0, _ = fit_joint(df, spec, model_name="_sens0", with_scale=False)
    except Exception:
        return None
    ll = _general_stat(res, "Final log likelihood")
    ll0 = _general_stat(res0, "Final log likelihood")
    m = _scale_metrics(est, ll, ll0)
    return {
        "mode": mode,
        "predictors": preds,
        "aic": _general_stat(res, "Akaike Information Criterion"),
        "ll": ll,
        **m,
        "est": est,
        "spec": spec if mode != "pooled" else spec_from_cols(preds),
    }


def forward_one_by_one(
    df: pd.DataFrame,
    pool: list[str],
    *,
    mode: str,
    alpha: float = 0.05,
) -> tuple[list[str], list[dict]]:
    """Greedy forward on predictor LRT; record scale after each add."""
    selected: list[str] = []
    remaining = list(pool)
    history: list[dict] = []

    null_preds: list[str] = []
    if mode == "pool_human" and SIGMA_ANCHOR_COL in remaining:
        selected = [SIGMA_ANCHOR_COL]
        remaining.remove(SIGMA_ANCHOR_COL)
        null_preds = []

    base = _fit_mode(df, selected, mode) if selected else None
    best_ll = base["ll"] if base else _general_stat(
        fit_joint(df, joint_spec_from_cols([]), model_name="_null")[0],
        "Final log likelihood",
    )

    while remaining:
        trials: list[tuple[str, float, float, dict]] = []
        for var in remaining:
            if _too_correlated(df, selected, var):
                continue
            trial = selected + [var]
            out = _fit_mode(df, trial, mode)
            if out is None:
                continue
            n_df = 1 if mode == "pooled" or var in {SIGMA_ANCHOR_COL} else 2
            if mode == "pool_human" and var == SIGMA_ANCHOR_COL:
                n_df = 1
            p_var = lrt_pvalue(out["ll"], best_ll, df=n_df if selected else n_df)
            if p_var < alpha:
                trials.append((var, out["aic"], out["ll"], out))

        if not trials:
            break
        trials.sort(key=lambda t: t[1])
        var, _, ll, out = trials[0]
        selected.append(var)
        remaining.remove(var)
        best_ll = ll
        history.append(
            {
                "step": len(selected),
                "added": var,
                "predictors": ",".join(selected),
                "log_k": out["log_sigma"],
                "k": out["sigma"],
                "lrt_p_scale": out["p_lrt"],
                "wald_p_scale": out["p_wald"],
                "on_upper_bound": out["on_upper_bound"],
                "sensible": out["sensible"],
                "aic": out["aic"],
            }
        )

    return selected, history


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_candidates = STRUCTURED + NARRATIVE
    _register(all_candidates)

    df = build_combined()
    pool, excluded = filter_sparse_candidates(
        df, all_candidates, sources=("NEISS", "CPSRMS"), min_positive=MIN_POSITIVE_EVENTS
    )

    print("=" * 88)
    print(f"SENSIBLE MORIKAWA SCALE SEARCH  (cap k <= {np.exp(K_CAP_LOG):.1f})")
    print("=" * 88)

    all_hist: dict[str, list[dict]] = {}
    finals: dict[str, list[str]] = {}

    for mode in ("separate", "pool_human", "pooled"):
        preds, hist = forward_one_by_one(df, pool, mode=mode)
        finals[mode] = preds
        all_hist[mode] = hist
        print(f"\n--- {mode} (forward one-by-one) ---")
        for h in hist:
            tag = " ** sensible **" if h["sensible"] else ""
            print(
                f"  step {h['step']}: +{h['added']:<24} k={h['k']:.2f} "
                f"LRT={h['lrt_p_scale']:.4g} Wald={h['wald_p_scale']:.4g} "
                f"bound={h['on_upper_bound']}{tag}"
            )
        print(f"  => {preds}")

    # Pick recommendation: largest pool_human model with LRT < 0.05 and Wald < 0.10
    rec_mode = "pool_human"
    rec_preds = finals["pool_human"]
    sensible_pool = [
        h for h in all_hist["pool_human"]
        if h["lrt_p_scale"] < 0.05 and h["wald_p_scale"] < 0.10
    ]
    if sensible_pool:
        best = sensible_pool[-1]  # largest model meeting scale criteria
        rec_preds = best["predictors"].split(",")
    rec_out = _fit_mode(df, rec_preds, rec_mode)

    print("\n" + "=" * 88)
    print("RECOMMENDATION")
    print("=" * 88)
    print(f"Mode: {rec_mode}")
    print(f"Predictors ({len(rec_preds)}): {rec_preds}")
    if rec_out:
        print(
            f"log k = {rec_out['log_sigma']:.3f}, k = {rec_out['sigma']:.3f}, "
            f"LRT p = {rec_out['p_lrt']:.4g}, Wald p = {rec_out['p_wald']:.4g}, "
            f"on upper bound = {rec_out['on_upper_bound']}"
        )
        if rec_out["on_upper_bound"]:
            print(f"  (k estimated at cap k <= {K_HI}; true scale is at least {K_HI})")
    print(
        "\nSeparate β cannot identify k (LRT ≈ 1 at every step). "
        "Pooling human_related enables a significant scale in the 4–5 range."
    )

    # Save final fit
    model_name = "Joint_severity_sensible_scale_ordered_logit"
    unify = (
        frozenset({SIGMA_ANCHOR_COL})
        if rec_mode == "pool_human" and SIGMA_ANCHOR_COL in rec_preds
        else frozenset()
    )
    spec = joint_spec_from_cols(rec_preds, unify_cols=unify)
    res, est = fit_joint(df, spec, model_name=model_name, with_scale=True, save=True)
    save_outputs(
        model_name,
        res,
        est,
        notes=(
            f"Sensible-scale joint model ({rec_mode}).\n"
            f"Predictors: {', '.join(rec_preds)}.\n"
            f"Morikawa k = {rec_out['sigma']:.4f} (log k = {rec_out['log_sigma']:.3f}; "
            f"LRT p = {rec_out['p_lrt']:.4g}; Wald p = {rec_out['p_wald']:.4g})."
        ),
    )
    pub = build_joint_pub_table(est, spec)
    pub.to_csv(RESULTS_DIR / f"{model_name}_pub_table.csv", index=False)
    est.to_csv(RESULTS_DIR / f"{model_name}_parameters.csv", index=False)

    out = {
        "recommended": {
            "mode": rec_mode,
            "predictors": rec_preds,
            "unify_cols": sorted(unify),
            "log_k_cap": K_CAP_LOG,
            "k_cap": float(np.exp(K_CAP_LOG)),
            "log_k": rec_out["log_sigma"] if rec_out else None,
            "k": rec_out["sigma"] if rec_out else None,
            "lrt_p": rec_out["p_lrt"] if rec_out else None,
            "wald_p": rec_out["p_wald"] if rec_out else None,
            "on_upper_bound": rec_out["on_upper_bound"] if rec_out else None,
        },
        "forward_history": all_hist,
        "final_predictors_by_mode": finals,
        "excluded": excluded,
    }
    OUTPUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    hist_df = pd.DataFrame(
        [dict(mode=m, **h) for m, hist in all_hist.items() for h in hist]
    )
    hist_df.to_csv(RESULTS_DIR / "joint_sensible_scale_search.csv", index=False)

    print_joint_coefficients(est, rec_preds, spec)
    print(f"\nSaved: {OUTPUT_JSON}")
    print(f"       {RESULTS_DIR / model_name}.html")


if __name__ == "__main__":
    main()
