#!/usr/bin/env python3
"""
Joint model selection focused on maximizing *significant* coefficients.

Goal:
  Choose a joint ordered logit specification that yields the largest number of
  statistically significant coefficients (Robust p < 0.05) among the *predictors*
  (not counting thresholds), while keeping the model parsimonious and stable.

Strategy (greedy):
  - Start with an anchor set (defaults to structured-only joint Stage 1 variables).
  - Iteratively add one variable at a time from a candidate pool.
  - At each step, try all remaining candidates and pick the model that maximizes:
        score = n_sig_predictor_coefs - 0.25 * n_total_predictor_coefs
    where predictor coefs counts:
      - separate β variables contribute 2 coefficients (NEISS + CPSRMS)
      - unified variables contribute 1 coefficient
  - Require the added variable to improve joint fit via LRT (p < 0.05).

Notes:
  - Morikawa scale is estimated (LOG_MORIKAWA_RATIO unbounded).
  - `human_related` may be unified if present to help scale identification.

Run:
  python3 run_joint_max_significant.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from biogeme_ordered_models import (
    MIN_POSITIVE_EVENTS,
    RESULTS_DIR,
    SCALE_PARAM,
    SIGMA_ANCHOR_COL,
    _general_stat,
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
from prepare_combined_data import build_combined

ROOT = Path(__file__).resolve().parent
OUT_JSON = ROOT / "final_models" / "joint_max_significant_predictors.json"

# Candidate pool (structured + narrative)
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
NARRATIVE = [
    "equipment_related",
    "human_related",
    "environment_related",
    "numberofmodes",
    "dummy_ebike",
]

LABELS = {c: default_param_label(c) for c in (STRUCTURED + NARRATIVE)}
LABELS.update(
    {
        "street_highway_dummy": "Street/highway location",
        "dummy_wet": "Wet road (vs dry)",
        "human_related": "Human-related (narrative)",
        "equipment_related": "Equipment-related (narrative)",
        "environment_related": "Environment-related (narrative)",
    }
)


def _register(cols: list[str]) -> None:
    for c in cols:
        register_joint_labels(c, LABELS.get(c, default_param_label(c)))


def _pcol(est: pd.DataFrame) -> str:
    return "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]


def _predictor_param_names(spec, predictors: list[str]) -> list[str]:
    names: list[str] = []
    for col in predictors:
        if col in spec.unify_cols:
            names.append(spec.beta_unified(col))
        else:
            names.append(spec.beta_neiss(col))
            names.append(spec.beta_cpsrms(col))
    return names


def _score(est: pd.DataFrame, spec, predictors: list[str]) -> dict:
    pcol = _pcol(est)
    params = _predictor_param_names(spec, predictors)
    present = [p for p in params if p in est.index]
    pvals = [float(est.loc[p, pcol]) for p in present]
    n_sig = int(sum(p < 0.05 for p in pvals))
    n_tot = len(present)
    # light penalty for adding many coefs
    score = float(n_sig - 0.25 * n_tot)
    return {"n_sig": n_sig, "n_tot": n_tot, "score": score}


def _fit(df: pd.DataFrame, predictors: list[str], unify_cols: frozenset[str]) -> dict:
    spec = joint_spec_from_cols(predictors, unify_cols=unify_cols)
    res, est = fit_joint(df, spec, model_name="_maxsig", with_scale=True, save=False)
    ll = _general_stat(res, "Final log likelihood")
    return {"spec": spec, "res": res, "est": est, "ll": ll, "aic": _general_stat(res, "Akaike Information Criterion")}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_candidates = STRUCTURED + NARRATIVE
    _register(all_candidates)

    df = build_combined()
    pool, excluded = filter_sparse_candidates(
        df, all_candidates, sources=("NEISS", "CPSRMS"), min_positive=MIN_POSITIVE_EVENTS
    )

    # Start from structured-only joint base (no race, but includes locale)
    base = ["street_highway_dummy", "dummy_wet", "dummy_age_under18", "dummy_female"]
    base = [c for c in base if c in pool]
    remaining = [c for c in pool if c not in base]

    predictors = list(base)
    unify = frozenset({SIGMA_ANCHOR_COL}) if SIGMA_ANCHOR_COL in predictors else frozenset()

    cur = _fit(df, predictors, unify)
    cur_score = _score(cur["est"], cur["spec"], predictors)
    best_ll = cur["ll"]

    history: list[dict] = [
        {
            "step": 0,
            "added": "",
            "predictors": ",".join(predictors),
            "unify": ",".join(sorted(unify)),
            "ll": best_ll,
            "aic": cur["aic"],
            **cur_score,
        }
    ]

    print("=" * 88)
    print("JOINT MODEL: maximize significant predictor coefficients")
    print("=" * 88)
    print(f"Base predictors: {predictors}")
    if excluded:
        print("\nExcluded (sparse/no variation):")
        for r in excluded:
            print(f"  {r['variable']}: {r['reason']}")

    step = 0
    while remaining:
        trials: list[tuple[float, float, float, str, dict]] = []
        for var in remaining:
            trial_preds = predictors + [var]
            trial_unify = (
                frozenset({SIGMA_ANCHOR_COL}) if SIGMA_ANCHOR_COL in trial_preds else frozenset()
            )
            out = _fit(df, trial_preds, trial_unify)
            # joint LRT for adding this variable: df = 1 if unified, else 2
            df_add = 1 if var in trial_unify else 2
            p_lrt = lrt_pvalue(out["ll"], best_ll, df=df_add)
            if p_lrt >= 0.05:
                continue
            sc = _score(out["est"], out["spec"], trial_preds)
            # maximize score, tie-break by AIC
            trials.append((-sc["score"], out["aic"], p_lrt, var, {**out, **sc}))

        if not trials:
            break
        trials.sort(key=lambda t: (t[0], t[1]))
        _, aic, p_lrt, var, out = trials[0]
        predictors.append(var)
        remaining.remove(var)
        unify = frozenset({SIGMA_ANCHOR_COL}) if SIGMA_ANCHOR_COL in predictors else frozenset()
        best_ll = out["ll"]
        step += 1
        history.append(
            {
                "step": step,
                "added": var,
                "predictors": ",".join(predictors),
                "unify": ",".join(sorted(unify)),
                "ll": out["ll"],
                "aic": aic,
                "lrt_p_add": p_lrt,
                "n_sig": out["n_sig"],
                "n_tot": out["n_tot"],
                "score": out["score"],
            }
        )
        print(
            f"step {step:2d}: +{var:<24} "
            f"sig={out['n_sig']}/{out['n_tot']} score={out['score']:.2f} "
            f"LRT={p_lrt:.4g} AIC={aic:.1f}"
        )

    # Final fit saved
    model_name = "Joint_severity_max_significant_ordered_logit"
    final_spec = joint_spec_from_cols(predictors, unify_cols=unify)
    res, est = fit_joint(df, final_spec, model_name=model_name, with_scale=True, save=True)
    res0, _ = fit_joint(df, final_spec, model_name=f"_{model_name}_nosig", with_scale=False)
    sig = sigma_diagnostics(
        est,
        _general_stat(res, "Final log likelihood"),
        _general_stat(res0, "Final log likelihood"),
    )
    sc = _score(est, final_spec, predictors)

    save_outputs(
        model_name,
        res,
        est,
        notes=(
            "Joint model chosen to maximize significant predictor coefficients.\n"
            f"Predictors ({len(predictors)}): {', '.join(predictors)}.\n"
            f"Unified: {', '.join(sorted(unify)) or '(none)'}.\n"
            f"Significant predictor coefs: {sc['n_sig']}/{sc['n_tot']}.\n"
            f"Morikawa k = {sig['sigma']:.4f} (log k = {sig['log_sigma']:.3f}; "
            f"Wald p = {sig['p_wald']:.4g}; LRT p = {sig['p_lrt']:.4g})."
        ),
    )

    pub = build_joint_pub_table(est, final_spec)
    pub.to_csv(RESULTS_DIR / f"{model_name}_pub_table.csv", index=False)
    est.to_csv(RESULTS_DIR / f"{model_name}_parameters.csv", index=False)

    OUT_JSON.write_text(
        json.dumps(
            {
                "predictors": predictors,
                "unify_cols": sorted(unify),
                "history": history,
                "final": {"n_sig": sc["n_sig"], "n_tot": sc["n_tot"], "score": sc["score"]},
                "morikawa": sig,
            },
            indent=2,
        )
        + "\n"
    )
    pd.DataFrame(history).to_csv(RESULTS_DIR / "joint_max_significant_history.csv", index=False)

    print("\n" + "-" * 88)
    print(f"FINAL predictors ({len(predictors)}): {predictors}")
    print(f"Significant predictor coefs: {sc['n_sig']}/{sc['n_tot']}")
    print(f"Saved: {RESULTS_DIR / f'{model_name}.html'}")


if __name__ == "__main__":
    main()

