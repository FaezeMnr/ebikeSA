#!/usr/bin/env python3
"""
Build joint ordered logit from thresholds-only, adding predictors one at a time.

  - Start: intercept / thresholds only (no predictors in utility).
  - Forward: greedy add — each round try every remaining candidate; keep the
    one with lowest AIC among those with joint LRT p < alpha (separate β per source).
  - Backward: drop terms whose removal does not worsen fit (LRT p > alpha).
  - Scale: k = 1 fixed (Morikawa scale not estimated; separate β only).

Candidate pool = structured DB fields + narrative flags (sparse dummies filtered).

Run:
  python3 run_joint_threshold_build.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from biogeme_ordered_models import (
    MIN_POSITIVE_EVENTS,
    RESULTS_DIR,
    _general_stat,
    _too_correlated,
    build_joint_pub_table,
    default_param_label,
    filter_sparse_candidates,
    fit_joint,
    joint_spec_from_cols,
    lrt_pvalue,
    register_joint_labels,
    save_outputs,
    sigma_diagnostics,
)
from final_models.print_results import print_joint_coefficients
from prepare_combined_data import build_combined

ROOT = Path(__file__).resolve().parent
OUTPUT_JSON = ROOT / "final_models" / "joint_threshold_predictors.json"

# Structured predictors (DB / geocoded / coded — not narrative classifiers)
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
    "recreation_sport_dummy",
]

# Narrative / LLM-derived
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
    "recreation_sport_dummy": "Recreation/sport (structured locale)",
    "equipment_related": "Equipment-related (narrative)",
    "human_related": "Human-related (narrative)",
    "environment_related": "Environment-related (narrative)",
    "numberofmodes": "Transport modes (narrative)",
    "dummy_ebike": "E-bike (narrative/product)",
}


def _register(cols: list[str]) -> None:
    for col in cols:
        register_joint_labels(col, LABELS.get(col, default_param_label(col)))


def _coef_row(est: pd.DataFrame, spec, col: str) -> dict:
    pcol = "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]
    bn, bc = spec.beta_neiss(col), spec.beta_cpsrms(col)
    out = {"variable": col}
    if bn in est.index:
        out["beta_neiss"] = float(est.loc[bn, "Value"])
        out["p_neiss"] = float(est.loc[bn, pcol])
    if bc in est.index:
        out["beta_cpsrms"] = float(est.loc[bc, "Value"])
        out["p_cpsrms"] = float(est.loc[bc, pcol])
    return out


def forward_from_thresholds(
    df: pd.DataFrame,
    pool: list[str],
    *,
    alpha: float = 0.05,
) -> tuple[list[str], list[dict]]:
    """Greedy forward from thresholds-only; k = 1 fixed."""
    selected: list[str] = []
    remaining = list(pool)
    history: list[dict] = []

    null_spec = joint_spec_from_cols([])
    null_res, _ = fit_joint(df, null_spec, model_name="_joint_fwd_null", with_scale=False)
    best_ll = _general_stat(null_res, "Final log likelihood")
    history.append(
        {
            "phase": "forward",
            "step": 0,
            "added": "",
            "n_predictors": 0,
            "variables": "",
            "ll": best_ll,
            "aic": _general_stat(null_res, "Akaike Information Criterion"),
            "lrt_p": np.nan,
        }
    )

    step = 0
    while remaining:
        trials: list[tuple[str, float, float, float, dict]] = []
        for var in remaining:
            if _too_correlated(df, selected, var):
                continue
            trial_cols = selected + [var]
            spec = joint_spec_from_cols(trial_cols)
            try:
                res, est = fit_joint(
                    df, spec, model_name=f"_joint_fwd_{step}_{var}", with_scale=False
                )
            except Exception:  # noqa: BLE001
                continue
            ll = _general_stat(res, "Final log likelihood")
            aic = _general_stat(res, "Akaike Information Criterion")
            p_var = lrt_pvalue(ll, best_ll, df=2)
            if p_var < alpha:
                coefs = _coef_row(est, spec, var)
                trials.append((var, aic, ll, p_var, coefs))

        if not trials:
            break

        trials.sort(key=lambda t: t[1])
        var, aic, ll, p_var, coefs = trials[0]
        step += 1
        selected.append(var)
        remaining.remove(var)
        best_ll = ll
        history.append(
            {
                "phase": "forward",
                "step": step,
                "added": var,
                "n_predictors": len(selected),
                "variables": ",".join(selected),
                "ll": ll,
                "aic": aic,
                "lrt_p": p_var,
                **coefs,
            }
        )

    return selected, history


def audit_scale_by_step(df: pd.DataFrame, predictors: list[str]) -> list[dict]:
    """At each cumulative prefix, check whether estimated Morikawa k is identified."""
    rows: list[dict] = []
    for n in range(1, len(predictors) + 1):
        prefix = predictors[:n]
        spec = joint_spec_from_cols(prefix)
        res, est = fit_joint(df, spec, model_name=f"_audit_{n}", with_scale=True, save=False)
        res0, _ = fit_joint(df, spec, model_name=f"_audit0_{n}", with_scale=False, save=False)
        ll = _general_stat(res, "Final log likelihood")
        ll0 = _general_stat(res0, "Final log likelihood")
        sig = sigma_diagnostics(est, ll, ll0)
        rows.append(
            {
                "step": n,
                "added": predictors[n - 1],
                "n_predictors": n,
                "log_k": sig["log_sigma"],
                "k": sig["sigma"],
                "wald_p": sig["p_wald"],
                "lrt_p_vs_k1": sig["p_lrt"],
                "ll_gain": ll - ll0,
                "scale_identified": sig["p_lrt"] < 0.05 and abs(ll - ll0) > 1e-6,
            }
        )
    return rows


def backward_trim(
    df: pd.DataFrame,
    selected: list[str],
    *,
    alpha: float = 0.05,
) -> tuple[list[str], list[dict]]:
    """Drop predictors not significant to retain (LRT p for removal > alpha)."""
    chosen = list(selected)
    history: list[dict] = []

    while chosen:
        full_spec = joint_spec_from_cols(chosen)
        full_res, _ = fit_joint(df, full_spec, model_name="_joint_back_full", with_scale=False)
        full_ll = _general_stat(full_res, "Final log likelihood")

        drops: list[tuple[str, float, float]] = []
        for var in chosen:
            reduced = [v for v in chosen if v != var]
            red_spec = joint_spec_from_cols(reduced)
            red_res, _ = fit_joint(
                df, red_spec, model_name=f"_joint_back_{var}", with_scale=False
            )
            red_ll = _general_stat(red_res, "Final log likelihood")
            p_remove = lrt_pvalue(full_ll, red_ll, df=2)
            drops.append((var, p_remove, red_ll))

        var, p_remove, red_ll = max(drops, key=lambda t: t[1])
        if p_remove <= alpha:
            break

        chosen.remove(var)
        history.append(
            {
                "phase": "backward",
                "dropped": var,
                "n_predictors": len(chosen),
                "variables": ",".join(chosen),
                "ll": red_ll,
                "lrt_p_remove": p_remove,
            }
        )

    return chosen, history


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_candidates = STRUCTURED + NARRATIVE
    _register(all_candidates)

    df = build_combined()
    pool, excluded = filter_sparse_candidates(
        df, all_candidates, sources=("NEISS", "CPSRMS"), min_positive=MIN_POSITIVE_EVENTS
    )

    print("=" * 88)
    print("JOINT MODEL — thresholds only → forward → backward  (k = 1 fixed)")
    print("=" * 88)
    print(f"Eligible candidates ({len(pool)}): {pool}")
    if excluded:
        print("\nExcluded (sparse / no variation):")
        for row in excluded:
            print(f"  {row['variable']}: {row['reason']}")

    selected, fwd_hist = forward_from_thresholds(df, pool, alpha=0.05)
    final, back_hist = backward_trim(df, selected, alpha=0.05)

    print("\n--- Forward steps ---")
    for h in fwd_hist:
        if h["step"] == 0:
            print(f"  step 0: thresholds only  LL={h['ll']:.2f}  AIC={h['aic']:.2f}")
        else:
            bn = h.get("beta_neiss", float("nan"))
            bc = h.get("beta_cpsrms", float("nan"))
            pn = h.get("p_neiss", float("nan"))
            pc = h.get("p_cpsrms", float("nan"))
            print(
                f"  step {h['step']}: +{h['added']:<24}  LL={h['ll']:.2f}  "
                f"AIC={h['aic']:.2f}  LRT p={h['lrt_p']:.4g}  "
                f"β_NEISS={bn:+.3f} (p={pn:.3g})  β_CPS={bc:+.3f} (p={pc:.3g})"
            )

    if back_hist:
        print("\n--- Backward trims ---")
        for h in back_hist:
            print(
                f"  -{h['dropped']:<24}  LL={h['ll']:.2f}  "
                f"LRT p(remove)={h['lrt_p_remove']:.4g}"
            )

    print(f"\n=> Forward-selected predictors ({len(final)}): {final}")

    print("\n--- Morikawa scale audit (if k were estimated at each step) ---")
    print(
        f"{'Step':>4}  {'Variable':<24}  {'log k':>7}  {'k':>6}  "
        f"{'LRT p':>8}  {'LL gain':>10}  identified?"
    )
    scale_rows = audit_scale_by_step(df, final)
    any_identified = False
    for r in scale_rows:
        ident = "yes" if r["scale_identified"] else "no"
        if r["scale_identified"]:
            any_identified = True
        print(
            f"{r['step']:4d}  {r['added']:<24}  {r['log_k']:7.3f}  {r['k']:6.2f}  "
            f"{r['lrt_p_vs_k1']:8.4g}  {r['ll_gain']:10.2e}  {ident}"
        )
    if not any_identified:
        print(
            "\n  → With separate β, LRT for k ≈ 1 at each step (weak identification).\n"
            "  → Final fit still ESTIMATES LOG_MORIKAWA_RATIO (Morikawa scale in HTML report)."
        )

    spec = joint_spec_from_cols(final)
    model_name = "Joint_severity_threshold_build_ordered_logit"
    res, est = fit_joint(df, spec, model_name=model_name, with_scale=True, save=True)
    res_no, _ = fit_joint(df, spec, model_name=f"_{model_name}_nosig", with_scale=False)
    sig = sigma_diagnostics(
        est,
        _general_stat(res, "Final log likelihood"),
        _general_stat(res_no, "Final log likelihood"),
    )
    save_outputs(
        model_name,
        res,
        est,
        notes=(
            "Joint ordered logit: thresholds-only forward stepwise (greedy AIC) + backward LRT.\n"
            "Separate β per source. Morikawa scale estimated.\n"
            f"Morikawa k = {sig['sigma']:.4f} (log k = {sig['log_sigma']:.3f}; "
            f"Wald p = {sig['p_wald']:.4g}; LRT p vs k=1 = {sig['p_lrt']:.4g}).\n"
            f"Predictors: {', '.join(final)}."
        ),
    )
    pub = build_joint_pub_table(est, spec)
    pub.to_csv(RESULTS_DIR / f"{model_name}_pub_table.csv", index=False)
    est.to_csv(RESULTS_DIR / f"{model_name}_parameters.csv", index=False)

    hist_df = pd.DataFrame(fwd_hist + back_hist)
    hist_df.to_csv(RESULTS_DIR / "joint_threshold_build_history.csv", index=False)

    out = {
        "forward_selected": selected,
        "final_predictors": final,
        "excluded": excluded,
        "forward_history": fwd_hist,
        "backward_history": back_hist,
        "n_obs": int(_general_stat(res, "Sample size")),
        "log_likelihood": _general_stat(res, "Final log likelihood"),
        "aic": _general_stat(res, "Akaike Information Criterion"),
        "bic": _general_stat(res, "Bayesian Information Criterion"),
        "morikawa_scale": {
            "log_k": sig["log_sigma"],
            "k": sig["sigma"],
            "wald_p": sig["p_wald"],
            "lrt_p_vs_k1": sig["p_lrt"],
            "fixed": False,
        },
        "scale_audit": scale_rows,
    }
    OUTPUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    print(f"\nN = {out['n_obs']}")
    print(f"Log-likelihood = {out['log_likelihood']:.4f}")
    print(f"AIC = {out['aic']:.4f}  BIC = {out['bic']:.4f}")
    print_joint_coefficients(est, final, spec)
    print(f"\nPublication table:\n{pub.to_string(index=False)}")
    print(f"\nSaved: {OUTPUT_JSON}")
    print(f"       {RESULTS_DIR / 'joint_threshold_build_history.csv'}")


if __name__ == "__main__":
    main()
