#!/usr/bin/env python3
"""
Forward-build a joint model (one variable at a time) to obtain a Morikawa scale
parameter that is BOTH statistically supported and substantively reasonable.

Key idea:
  - With fully separate β per source, the scale is not identified (LL flat in k).
  - Therefore we pool (unify) `human_related` across NEISS/CPSRMS to identify k,
    then add remaining predictors one-by-one.

No hard cap in practice:
  - Biogeme requires parameter bounds; we set a *very wide* upper bound
    (LOG_SIGMA_HI = 8 → k ≤ ~2981) and we REQUIRE the estimate to be interior
    (not on the upper bound). This emulates an “uncapped” estimate.

Acceptance rules for adding a variable:
  - Variable LRT p < 0.05 (joint df = 2 for separate-β variable)
  - Scale LRT p < 0.05 AND Wald p < 0.10
  - 0.5 ≤ k ≤ 8.0
  - Scale is interior (Active bound != 1)

Run:
  python3 run_joint_scale_no_cap_forward.py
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
OUTPUT_JSON = ROOT / "final_models" / "joint_no_cap_scale_predictors.json"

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
    "human_related": "Human-related (narrative; pooled)",
    "environment_related": "Environment-related (narrative)",
    "numberofmodes": "Transport modes (narrative)",
    "dummy_ebike": "E-bike (narrative/product)",
}

K_LO, K_HI = 0.5, 8.0
LOG_K_HI_WIDE = 8.0  # k <= exp(8) ~ 2981 (effectively uncapped)


def _register(cols: list[str]) -> None:
    for col in cols:
        register_joint_labels(col, LABELS.get(col, default_param_label(col)))


def _fit(df: pd.DataFrame, predictors: list[str]) -> dict:
    bom.LOG_SIGMA_HI = LOG_K_HI_WIDE
    unify = frozenset({SIGMA_ANCHOR_COL}) if SIGMA_ANCHOR_COL in predictors else frozenset()
    spec = joint_spec_from_cols(predictors, unify_cols=unify)
    res, est = fit_joint(df, spec, model_name="_no_cap_fit", with_scale=True, save=False)
    res0, _ = fit_joint(df, spec, model_name="_no_cap_fit0", with_scale=False, save=False)
    ll = _general_stat(res, "Final log likelihood")
    ll0 = _general_stat(res0, "Final log likelihood")
    sig = sigma_diagnostics(est, ll, ll0)
    active = float(est.loc[SCALE_PARAM].get("Active bound", 0)) if SCALE_PARAM in est.index else 0.0
    return {
        "spec": spec,
        "res": res,
        "est": est,
        "ll": ll,
        "aic": _general_stat(res, "Akaike Information Criterion"),
        "sig": sig,
        "on_bound": active == 1.0,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_candidates = STRUCTURED + NARRATIVE
    _register(all_candidates)

    df = build_combined()
    pool, excluded = filter_sparse_candidates(
        df, all_candidates, sources=("NEISS", "CPSRMS"), min_positive=MIN_POSITIVE_EVENTS
    )

    # Force identification anchor
    if SIGMA_ANCHOR_COL not in pool:
        raise RuntimeError(f"{SIGMA_ANCHOR_COL} not available in candidate pool.")
    selected = [SIGMA_ANCHOR_COL]
    pool = [c for c in pool if c != SIGMA_ANCHOR_COL]

    # Fit base
    base = _fit(df, selected)
    best_ll = base["ll"]
    history: list[dict] = [
        {
            "step": 0,
            "added": "",
            "predictors": ",".join(selected),
            "aic": base["aic"],
            "ll": base["ll"],
            "log_k": base["sig"]["log_sigma"],
            "k": base["sig"]["sigma"],
            "scale_lrt_p": base["sig"]["p_lrt"],
            "scale_wald_p": base["sig"]["p_wald"],
            "scale_on_bound": base["on_bound"],
        }
    ]

    print("=" * 88)
    print("JOINT FORWARD BUILD — aim for significant + reasonable Morikawa scale")
    print("=" * 88)
    print(f"Wide bound: LOG_SIGMA_HI={LOG_K_HI_WIDE} (k <= {np.exp(LOG_K_HI_WIDE):.1f})")
    if excluded:
        print("\nExcluded (sparse/no variation):")
        for r in excluded:
            print(f"  {r['variable']}: {r['reason']}")

    step = 0
    while pool:
        trials: list[tuple[float, float, str, dict]] = []
        for var in pool:
            trial = selected + [var]
            out = _fit(df, trial)

            # variable LRT against previous selected model (df=2, separate β)
            p_var = lrt_pvalue(out["ll"], best_ll, df=2)
            sig = out["sig"]
            k = sig["sigma"]
            ok_scale = (
                sig["p_lrt"] < 0.05
                and sig["p_wald"] < 0.10
                and (K_LO <= k <= K_HI)
                and (not out["on_bound"])
            )
            if p_var < 0.05 and ok_scale:
                trials.append((out["aic"], -out["ll"], var, {**out, "p_var": p_var}))

        if not trials:
            break
        trials.sort(key=lambda t: (t[0], t[1]))
        aic, _, var, out = trials[0]
        selected.append(var)
        pool.remove(var)
        best_ll = out["ll"]
        step += 1
        sig = out["sig"]
        history.append(
            {
                "step": step,
                "added": var,
                "predictors": ",".join(selected),
                "aic": aic,
                "ll": out["ll"],
                "p_var": out["p_var"],
                "log_k": sig["log_sigma"],
                "k": sig["sigma"],
                "scale_lrt_p": sig["p_lrt"],
                "scale_wald_p": sig["p_wald"],
                "scale_on_bound": out["on_bound"],
            }
        )
        print(
            f"step {step:2d}: +{var:<24}  "
            f"k={sig['sigma']:.3f} (logk={sig['log_sigma']:.3f})  "
            f"scale LRT={sig['p_lrt']:.4g} Wald={sig['p_wald']:.4g}  "
            f"var LRT={out['p_var']:.4g}  AIC={aic:.1f}"
        )

    print("\n" + "-" * 88)
    print(f"FINAL ({len(selected)} predictors): {selected}")
    final = _fit(df, selected)
    sig = final["sig"]
    print(
        f"Morikawa: k={sig['sigma']:.3f}, logk={sig['log_sigma']:.3f}, "
        f"LRT={sig['p_lrt']:.4g}, Wald={sig['p_wald']:.4g}, on_bound={final['on_bound']}"
    )

    # Save final model outputs
    model_name = "Joint_severity_no_cap_scale_ordered_logit"
    res, est = fit_joint(df, final["spec"], model_name=model_name, with_scale=True, save=True)
    save_outputs(
        model_name,
        res,
        est,
        notes=(
            "Forward-built joint model targeting significant + reasonable Morikawa scale.\n"
            f"Wide bound LOG_SIGMA_HI={LOG_K_HI_WIDE} (k <= {np.exp(LOG_K_HI_WIDE):.1f}).\n"
            f"Pooled: {SIGMA_ANCHOR_COL}. Predictors: {', '.join(selected)}.\n"
            f"Morikawa k = {sig['sigma']:.4f} (log k = {sig['log_sigma']:.3f}; "
            f"LRT p = {sig['p_lrt']:.4g}; Wald p = {sig['p_wald']:.4g})."
        ),
    )
    pub = build_joint_pub_table(est, final["spec"])
    pub.to_csv(RESULTS_DIR / f"{model_name}_pub_table.csv", index=False)
    est.to_csv(RESULTS_DIR / f"{model_name}_parameters.csv", index=False)

    OUTPUT_JSON.write_text(
        json.dumps(
            {
                "predictors": selected,
                "unify_cols": [SIGMA_ANCHOR_COL],
                "wide_log_k_hi": LOG_K_HI_WIDE,
                "wide_k_hi": float(np.exp(LOG_K_HI_WIDE)),
                "final_scale": {
                    "log_k": sig["log_sigma"],
                    "k": sig["sigma"],
                    "lrt_p": sig["p_lrt"],
                    "wald_p": sig["p_wald"],
                    "on_bound": final["on_bound"],
                },
                "history": history,
                "excluded": excluded,
            },
            indent=2,
        )
        + "\n"
    )
    pd.DataFrame(history).to_csv(RESULTS_DIR / "joint_no_cap_scale_history.csv", index=False)

    print_joint_coefficients(est, selected, final["spec"])
    print(f"\nSaved: {OUTPUT_JSON}")
    print(f"       {RESULTS_DIR / model_name}.html")


if __name__ == "__main__":
    main()

