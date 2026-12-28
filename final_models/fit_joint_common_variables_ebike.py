#!/usr/bin/env python3
"""Fit an e-bike-only joint ordered logit with statistically selected common betas.

This is deliberately separate from ``fit_joint_final_standalone.py`` and writes to
its own output directory.  The least-constrained comparison model pools only
``human_related`` (the scale-identification anchor).  Backward LR testing starts
with all coefficients common and releases the equality constraint that gives the
largest likelihood improvement until the remaining restrictions are not rejected
at alpha=0.05.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import fit_joint_final_standalone as base


MODEL_NAME = "Joint_severity_common_variables_ordered_logit"
ANCHOR = "human_related"
ALPHA = 0.05

VARIABLE_LABELS = {
    "human_related": "Human-related factor",
    "street_highway_dummy": "Street/highway location",
    "dummy_wet": "Wet road (vs dry)",
    "dummy_age_under18": "Age under 18 (vs 25-44)",
    "equipment_related": "Equipment-related factor",
    "dummy_female": "Female (vs male)",
    "environment_related": "Environment-related factor",
    "dummy_age_above59": "Age 60+ (vs 25-44)",
}


def lr_pvalue(ll_full: float, ll_restricted: float, df: int) -> float:
    statistic = max(2.0 * (ll_full - ll_restricted), 0.0)
    return float(stats.chi2.sf(statistic, df))


def fit_with_common(
    data: pd.DataFrame,
    common: set[str],
    model_name: str,
    *,
    with_scale: bool = True,
    save_html: bool = False,
    out_dir: Path,
):
    base.POOLED_COLS = frozenset(common)
    return base.estimate(
        data,
        model_name,
        with_scale=with_scale,
        save_html=save_html,
        out_dir=out_dir,
    )


def backward_common_selection(
    data: pd.DataFrame, out_dir: Path
) -> tuple[set[str], object, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select equality constraints and return the baseline model plus audit rows."""
    baseline_common = {ANCHOR}
    baseline_results, baseline_est = fit_with_common(
        data,
        baseline_common,
        "_common_selection_baseline",
        out_dir=out_dir,
    )
    baseline_ll = base.general_stat(baseline_results, "Final log likelihood")

    cache: dict[tuple[str, ...], tuple[object, pd.DataFrame]] = {
        tuple(sorted(baseline_common)): (baseline_results, baseline_est)
    }

    def cached_fit(common: set[str], tag: str):
        key = tuple(sorted(common))
        if key not in cache:
            cache[key] = fit_with_common(
                data, common, f"_common_selection_{tag}", out_dir=out_dir
            )
        return cache[key]

    common = set(base.PREDICTORS)
    step_rows: list[dict[str, object]] = []
    release_rows: list[dict[str, object]] = []
    step = 0

    while True:
        results, _ = cached_fit(common, f"step_{step}")
        ll = base.general_stat(results, "Final log likelihood")
        df = len(common) - len(baseline_common)
        lr_stat = max(2.0 * (baseline_ll - ll), 0.0)
        global_p = lr_pvalue(baseline_ll, ll, df) if df else 1.0
        accepted = global_p >= ALPHA
        step_rows.append(
            {
                "step": step,
                "common_variables": ",".join(sorted(common)),
                "separate_variables": ",".join(sorted(set(base.PREDICTORS) - common)),
                "log_likelihood": ll,
                "LR_vs_anchor_only": lr_stat,
                "df": df,
                "p_value": global_p,
                "restrictions_accepted_at_0.05": accepted,
                "AIC": base.general_stat(results, "Akaike Information Criterion"),
                "BIC": base.general_stat(results, "Bayesian Information Criterion"),
                "converged": base.has_converged(results),
            }
        )
        if accepted or common == baseline_common:
            break

        candidates: list[tuple[float, str]] = []
        for col in sorted(common - baseline_common):
            trial_common = common - {col}
            trial_results, _ = cached_fit(trial_common, f"step_{step}_free_{col}")
            trial_ll = base.general_stat(trial_results, "Final log likelihood")
            improvement = max(2.0 * (trial_ll - ll), 0.0)
            release_rows.append(
                {
                    "step": step,
                    "candidate_constraint_released": col,
                    "current_log_likelihood": ll,
                    "trial_log_likelihood": trial_ll,
                    "LR_improvement": improvement,
                    "trial_converged": base.has_converged(trial_results),
                }
            )
            candidates.append((improvement, col))

        _, release = max(candidates)
        common.remove(release)
        step += 1

    return (
        common,
        baseline_results,
        baseline_est,
        pd.DataFrame(step_rows),
        pd.DataFrame(release_rows),
    )


def publication_table(est: pd.DataFrame, common: set[str]) -> pd.DataFrame:
    pcol = base.p_col(est)
    rows: list[dict[str, object]] = []
    for col in base.PREDICTORS:
        if col in common:
            name = base.beta_unified(col)
            rows.append(
                {
                    "Variable": VARIABLE_LABELS[col],
                    "Coefficient type": "Common",
                    "NEISS coefficient": float(est.loc[name, "Value"]),
                    "NEISS p-value": float(est.loc[name, pcol]),
                    "CPSRMS coefficient": "same common beta",
                    "CPSRMS p-value": "",
                }
            )
        else:
            name_n = base.beta_neiss(col)
            name_c = base.beta_cpsrms(col)
            rows.append(
                {
                    "Variable": VARIABLE_LABELS[col],
                    "Coefficient type": "Source-specific",
                    "NEISS coefficient": float(est.loc[name_n, "Value"]),
                    "NEISS p-value": float(est.loc[name_n, pcol]),
                    "CPSRMS coefficient": float(est.loc[name_c, "Value"]),
                    "CPSRMS p-value": float(est.loc[name_c, pcol]),
                }
            )
    return pd.DataFrame(rows)


def write_summary(
    out_dir: Path,
    results,
    est: pd.DataFrame,
    common: set[str],
    baseline_results,
    fixed_scale_results,
) -> None:
    pcol = base.p_col(est)
    ll = base.general_stat(results, "Final log likelihood")
    baseline_ll = base.general_stat(baseline_results, "Final log likelihood")
    fixed_ll = base.general_stat(fixed_scale_results, "Final log likelihood")
    restrictions_df = len(common) - 1
    restrictions_p = lr_pvalue(baseline_ll, ll, restrictions_df)
    scale_p = lr_pvalue(ll, fixed_ll, 1)
    log_k = float(est.loc[base.SCALE_PARAM, "Value"])
    k = float(np.exp(log_k))
    common_text = ", ".join(c for c in base.PREDICTORS if c in common)
    separate_text = ", ".join(c for c in base.PREDICTORS if c not in common)
    converged = "converged" if base.has_converged(results) else "not converged"
    body = (
        f"Model: {MODEL_NAME}\n"
        f"Data: e-bike-only records\n"
        f"N = {int(base.general_stat(results, 'Sample size'))}\n"
        f"Parameters = {int(base.general_stat(results, 'Number of estimated parameters'))}\n"
        f"Significant at 5% = {int((est[pcol] < 0.05).sum())} / {len(est)}\n"
        f"Log-likelihood = {ll:.6f}\n"
        f"AIC = {base.general_stat(results, 'Akaike Information Criterion'):.6f}\n"
        f"BIC = {base.general_stat(results, 'Bayesian Information Criterion'):.6f}\n"
        f"Optimization: {converged}\n\n"
        "Joint ordered logit with partially unified/common coefficients.\n"
        f"Common coefficients: {common_text}.\n"
        f"Source-specific coefficients: {separate_text}.\n"
        f"Global LR test of the {restrictions_df} added equality restrictions versus the "
        f"anchor-only model: p = {restrictions_p:.6g}.\n"
        f"Morikawa k = {k:.6f} (log k = {log_k:.6f}; "
        f"Wald p = {float(est.loc[base.SCALE_PARAM, pcol]):.6g}; "
        f"LRT versus k=1 p = {scale_p:.6g}).\n"
        "Selection rule: backward LR constraint selection at alpha=0.05, with "
        "human_related retained as the common scale-identification anchor.\n"
    )
    (out_dir / f"{MODEL_NAME}_fit_summary.txt").write_text(body, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit an e-bike-only joint severity model with common variables."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("Data/combined_modeling_ebike_only.csv"),
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("final_models/results_ebike_only_common_variables"),
    )
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(f"Data file not found: {args.data}")
    raw = pd.read_csv(args.data)
    missing = [c for c in base.REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    data = base.prepare_data(raw)
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded e-bike-only data: {len(raw)} rows")
    print(f"Complete-case estimation sample: {len(data)} rows")
    common, baseline_results, _, steps, releases = backward_common_selection(
        data, args.outdir
    )
    print(f"Selected common coefficients: {sorted(common)}")
    print(f"Selected source-specific coefficients: {sorted(set(base.PREDICTORS) - common)}")

    results, est = fit_with_common(
        data,
        common,
        MODEL_NAME,
        save_html=True,
        out_dir=args.outdir,
    )
    fixed_scale_results, _ = fit_with_common(
        data,
        common,
        f"_{MODEL_NAME}_k_fixed_1",
        with_scale=False,
        out_dir=args.outdir,
    )

    est.to_csv(args.outdir / f"{MODEL_NAME}_parameters.csv")
    publication_table(est, common).to_csv(
        args.outdir / f"{MODEL_NAME}_publication_table.csv", index=False
    )
    steps.to_csv(args.outdir / "common_variable_selection_steps.csv", index=False)
    releases.to_csv(args.outdir / "common_variable_release_tests.csv", index=False)

    comparison = pd.DataFrame(
        [
            {
                "model": "Previous anchor-only common model",
                "common_variables": ANCHOR,
                "log_likelihood": base.general_stat(
                    baseline_results, "Final log likelihood"
                ),
                "parameters": int(
                    base.general_stat(baseline_results, "Number of estimated parameters")
                ),
                "AIC": base.general_stat(
                    baseline_results, "Akaike Information Criterion"
                ),
                "BIC": base.general_stat(
                    baseline_results, "Bayesian Information Criterion"
                ),
            },
            {
                "model": "Selected common-variables model",
                "common_variables": ",".join(sorted(common)),
                "log_likelihood": base.general_stat(results, "Final log likelihood"),
                "parameters": int(
                    base.general_stat(results, "Number of estimated parameters")
                ),
                "AIC": base.general_stat(results, "Akaike Information Criterion"),
                "BIC": base.general_stat(results, "Bayesian Information Criterion"),
            },
        ]
    )
    comparison.to_csv(args.outdir / "common_variables_model_comparison.csv", index=False)
    write_summary(
        args.outdir,
        results,
        est,
        common,
        baseline_results,
        fixed_scale_results,
    )

    print(f"Final log-likelihood: {base.general_stat(results, 'Final log likelihood'):.6f}")
    print(f"AIC: {base.general_stat(results, 'Akaike Information Criterion'):.6f}")
    print(f"BIC: {base.general_stat(results, 'Bayesian Information Criterion'):.6f}")
    print(f"Outputs: {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
