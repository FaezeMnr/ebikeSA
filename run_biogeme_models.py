#!/usr/bin/env python3
"""
Ordered-logit severity models: NEISS-only, CPSRMS-only, and joint Ben-Akiva / Morikawa.

Selection pipeline (each model):
  1. Drop sparse binary dummies (< 10 positive events per relevant source)
  2. Greedy forward stepwise (best AIC among significant LRT candidates, alpha = 0.05)
  3. Backward LRT elimination (drop terms that do not worsen fit at alpha = 0.05)

Factor flags (equipment / human / environment) are separate 0/1 indicators.

Reference categories (omitted dummies):
  age 25–44, male, White, Urban, Autumn, Weekday, Dry road.

Race dummies are excluded from CPSRMS-only and joint models because race is
missing on ~82% of police records (603/734), collapsing n to 131 with listwise deletion.
NEISS-only models retain race (better coverage).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from biogeme_ordered_models import (
    MIN_POSITIVE_EVENTS,
    RESULTS_DIR,
    _general_stat,
    build_joint_pub_table,
    build_pub_table,
    candidate_correlation_matrix,
    default_param_label,
    fit_cpsrms,
    fit_joint,
    fit_neiss,
    high_correlation_pairs,
    joint_spec_from_cols,
    register_joint_labels,
    save_outputs,
    sigma_diagnostics,
    spec_from_cols,
    stepwise_joint_pipeline,
    stepwise_single_pipeline,
)
from prepare_combined_data import build_combined

ROOT = Path(__file__).resolve().parent
FINAL_MODELS_DIR = ROOT / "final_models"
SELECTED_JSON = FINAL_MODELS_DIR / "selected_predictors.json"

# Shared predictors (reference categories omitted).
SHARED_CANDIDATES = [
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_45_59",
    "dummy_age_above59",
    "dummy_female",
    "dummy_race_black",
    "dummy_race_asian",
    "dummy_race_other",
    "equipment_related",
    "human_related",
    "environment_related",
    "dummy_rural",
    "dummy_season_spring",
    "dummy_season_summer",
    "dummy_season_winter",
    "dummy_weekend",
    "dummy_wet",
    "numberofmodes",
]

RACE_CANDIDATES = [
    "dummy_race_black",
    "dummy_race_asian",
    "dummy_race_other",
]

SHARED_NO_RACE = [c for c in SHARED_CANDIDATES if c not in RACE_CANDIDATES]

NEISS_EXTRA = [
    "street_highway_dummy",
    "home_dummy",
    "recreation_sport_dummy",
]

CPSRMS_EXTRA: list[str] = []

JOINT_CANDIDATES = SHARED_NO_RACE + NEISS_EXTRA + CPSRMS_EXTRA
NEISS_CANDIDATES = SHARED_CANDIDATES + NEISS_EXTRA
CPSRMS_CANDIDATES = SHARED_NO_RACE + CPSRMS_EXTRA

LABELS = {
    "dummy_age_under18": "Age under 18 (vs 25–44)",
    "dummy_age_18_24": "Age 18–24 (vs 25–44)",
    "dummy_age_45_59": "Age 45–59 (vs 25–44)",
    "dummy_age_above59": "Age 60+ (vs 25–44)",
    "dummy_female": "Female (vs male); blank if unknown",
    "dummy_race_black": "Black (vs White)",
    "dummy_race_asian": "Asian (vs White)",
    "dummy_race_other": "Other race (vs White)",
    "equipment_related": "Equipment-related factor (1 vs 0; overlaps allowed)",
    "human_related": "Human-related factor (1 vs 0; overlaps allowed)",
    "environment_related": "Environment-related factor (1 vs 0; overlaps allowed)",
    "dummy_rural": "Rural (vs urban)",
    "dummy_season_spring": "Spring (vs autumn)",
    "dummy_season_summer": "Summer (vs autumn)",
    "dummy_season_winter": "Winter (vs autumn)",
    "dummy_weekend": "Weekend (vs weekday)",
    "dummy_wet": "Wet road (vs dry)",
    "numberofmodes": "Number of transport modes involved",
    "street_highway_dummy": "Street/highway location",
    "home_dummy": "Home location",
    "recreation_sport_dummy": "Recreation/sport location",
}


def _register_labels(cols: list[str]) -> None:
    from biogeme_ordered_models import PARAM_LABELS, beta_name

    for col in cols:
        label = LABELS.get(col, default_param_label(col))
        PARAM_LABELS[beta_name(col)] = label
        register_joint_labels(col, label)


def _print_forward_history(hist: list[dict]) -> None:
    for h in hist:
        note = h.get("note", "")
        suffix = f"  [{note}]" if note else ""
        print(
            f"  forward step {h['step']}: +{h.get('added') or 'null'}  "
            f"LL={h.get('ll', float('nan')):.2f}  "
            f"LRT p={h.get('lrt_p', float('nan')):.4g}{suffix}"
        )


def _print_backward_history(hist: list[dict]) -> None:
    for h in hist:
        print(
            f"  backward: -{h['dropped']}  "
            f"LL={h.get('ll', float('nan')):.2f}  "
            f"LRT p(remove)={h.get('lrt_p_remove', float('nan')):.4g}"
        )


def _print_excluded(excluded: list[dict]) -> None:
    if not excluded:
        return
    print("  Excluded before stepwise (sparse / no variation):")
    for row in excluded:
        print(f"    {row['variable']}: {row['reason']}")


def _fit_summary_row(model_type: str, name: str, res, n_vars: int) -> dict:
    return {
        "model_type": model_type,
        "model_name": name,
        "n_predictors": n_vars,
        "n_obs": int(res.getGeneralStatistics()["Sample size"].value),
        "log_likelihood": _general_stat(res, "Final log likelihood"),
        "aic": _general_stat(res, "Akaike Information Criterion"),
        "bic": _general_stat(res, "Bayesian Information Criterion"),
    }


def _model_sample_size(df: pd.DataFrame, cols: list[str]) -> int:
    need = ["severity_level", *cols]
    return int(df.dropna(subset=[c for c in need if c in df.columns]).shape[0])


def _save_selection_history(
    path: Path,
    *,
    forward: list[dict],
    backward: list[dict],
    excluded: list[dict],
    final: list[str],
) -> None:
    rows: list[dict] = []
    for h in forward:
        rows.append({**h, "phase": "forward"})
    for h in backward:
        rows.append(h)
    for row in excluded:
        rows.append({**row, "phase": "excluded"})
    rows.append({"phase": "final", "variables": ",".join(final)})
    pd.DataFrame(rows).to_csv(path, index=False)


def _run_single_source(
    df: pd.DataFrame,
    *,
    source: str,
    selected: list[str],
    forward_hist: list[dict],
    backward_hist: list[dict],
    excluded: list[dict],
    notes_extra: str = "",
) -> tuple[object, pd.DataFrame]:
    model_name = f"{source}_severity_stepwise_ordered_logit"
    n_obs = _model_sample_size(df, selected)
    spec = spec_from_cols(selected)
    if source == "NEISS":
        res, est = fit_neiss(df, spec, model_name=model_name, save=True)
    else:
        res, est = fit_cpsrms(df, spec, model_name=model_name, save=True)
    save_outputs(
        model_name,
        res,
        est,
        notes=(
            f"{source}-only ordered logit: greedy forward + backward LRT (alpha=0.05).\n"
            f"Sparse binary dummies excluded if n(1) < {MIN_POSITIVE_EVENTS} per source.\n"
            f"Sample size (listwise complete): {n_obs}.\n"
            f"Final predictors ({len(selected)}): {', '.join(selected) or '(intercept only)'}."
            + (f"\n{notes_extra}" if notes_extra else "")
        ),
    )
    build_pub_table(est, spec).to_csv(RESULTS_DIR / f"{model_name}_pub_table.csv", index=False)
    _save_selection_history(
        RESULTS_DIR / f"{source.lower()}_severity_stepwise_history.csv",
        forward=forward_hist,
        backward=backward_hist,
        excluded=excluded,
        final=selected,
    )
    return res, est


def _write_selected_json(
    *,
    neiss: list[str],
    cpsrms: list[str],
    joint: list[str],
) -> None:
    FINAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "selection": "greedy_forward + backward_lrt",
        "alpha": 0.05,
        "min_positive_events": MIN_POSITIVE_EVENTS,
        "NEISS": neiss,
        "CPSRMS": cpsrms,
        "Joint": joint,
    }
    SELECTED_JSON.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    combined = build_combined()
    neiss = combined[combined["dataset_origin"] == "NEISS"].copy()
    cpsrms = combined[combined["dataset_origin"] == "CPSRMS"].copy()

    all_labels = sorted(set(JOINT_CANDIDATES + NEISS_CANDIDATES + CPSRMS_CANDIDATES))
    _register_labels(all_labels)

    corr = candidate_correlation_matrix(combined, JOINT_CANDIDATES)
    corr.to_csv(RESULTS_DIR / "joint_candidate_correlation.csv")
    hi_corr = high_correlation_pairs(combined, JOINT_CANDIDATES)
    hi_corr.to_csv(RESULTS_DIR / "joint_high_correlation_pairs.csv", index=False)

    fit_rows: list[dict] = []

    # --- NEISS-only ---
    print("=" * 72)
    print("NEISS — greedy forward + backward LRT")
    print("=" * 72)
    neiss_sel, neiss_fwd, neiss_back, neiss_excl = stepwise_single_pipeline(
        neiss, NEISS_CANDIDATES, source="NEISS", alpha=0.05
    )
    _print_excluded(neiss_excl)
    print("\nForward:")
    _print_forward_history(neiss_fwd)
    if neiss_back:
        print("\nBackward:")
        _print_backward_history(neiss_back)
    print(f"\nFinal ({len(neiss_sel)}): {neiss_sel}")
    neiss_res, neiss_est = _run_single_source(
        neiss,
        source="NEISS",
        selected=neiss_sel,
        forward_hist=neiss_fwd,
        backward_hist=neiss_back,
        excluded=neiss_excl,
    )
    fit_rows.append(_fit_summary_row("NEISS", "NEISS_severity_stepwise_ordered_logit", neiss_res, len(neiss_sel)))

    # --- CPSRMS-only ---
    print("\n" + "=" * 72)
    print("CPSRMS — greedy forward + backward LRT (race omitted)")
    print("=" * 72)
    cps_sel, cps_fwd, cps_back, cps_excl = stepwise_single_pipeline(
        cpsrms, CPSRMS_CANDIDATES, source="CPSRMS", alpha=0.05
    )
    _print_excluded(cps_excl)
    print("\nForward:")
    _print_forward_history(cps_fwd)
    if cps_back:
        print("\nBackward:")
        _print_backward_history(cps_back)
    print(f"\nFinal ({len(cps_sel)}): {cps_sel}")
    cps_res, _ = _run_single_source(
        cpsrms,
        source="CPSRMS",
        selected=cps_sel,
        forward_hist=cps_fwd,
        backward_hist=cps_back,
        excluded=cps_excl,
        notes_extra="Race dummies excluded: race missing on 603/734 CPSRMS rows.",
    )
    fit_rows.append(_fit_summary_row("CPSRMS", "CPSRMS_severity_stepwise_ordered_logit", cps_res, len(cps_sel)))

    # --- Joint ---
    print("\n" + "=" * 72)
    print("JOINT — greedy forward + backward LRT + Morikawa scale (race omitted)")
    print("=" * 72)
    if not hi_corr.empty:
        print("\nHigh |r| pairs (>= 0.65):")
        for _, row in hi_corr.iterrows():
            print(f"  {row['var_a']} ↔ {row['var_b']}: r = {row['r']:.3f} (n = {int(row['n'])})")
    else:
        print("\nNo predictor pairs with |r| >= 0.65.")

    joint_sel, joint_unify, joint_fwd, joint_back, joint_excl = stepwise_joint_pipeline(
        combined,
        JOINT_CANDIDATES,
        alpha=0.05,
        unify_anchor=None,
        require_sigma=False,
    )
    _print_excluded(joint_excl)
    print("\nForward:")
    for h in joint_fwd:
        print(
            f"  forward step {h['step']}: +{h.get('added') or 'null'}  "
            f"LL={h.get('ll', float('nan')):.2f}  LRT p={h.get('lrt_p', float('nan')):.4g}"
        )
    if joint_back:
        print("\nBackward:")
        _print_backward_history(joint_back)
    print(f"\nFinal joint ({len(joint_sel)}): {joint_sel}")

    joint_n = _model_sample_size(combined, joint_sel)
    joint_cps_n = _model_sample_size(cpsrms, joint_sel)
    joint_neiss_n = _model_sample_size(neiss, joint_sel)
    print(f"Joint sample: {joint_n} total (NEISS {joint_neiss_n}, CPSRMS {joint_cps_n})")

    model_name = "Joint_severity_stepwise_ordered_logit"
    spec = joint_spec_from_cols(joint_sel, unify_cols=joint_unify)
    res, est = fit_joint(combined, spec, model_name=model_name, save=True)
    res_no, _ = fit_joint(combined, spec, model_name=f"_{model_name}_nosig", with_scale=False)
    ll_sig = _general_stat(res, "Final log likelihood")
    ll_no = _general_stat(res_no, "Final log likelihood")
    sig = sigma_diagnostics(est, ll_sig, ll_no)

    save_outputs(
        model_name,
        res,
        est,
        notes=(
            "Joint ordered logit: greedy forward + backward LRT; separate beta per source.\n"
            f"Sparse binary dummies excluded if n(1) < {MIN_POSITIVE_EVENTS} in NEISS or CPSRMS.\n"
            f"Sample size (listwise complete): {joint_n} "
            f"(NEISS {joint_neiss_n}, CPSRMS {joint_cps_n}).\n"
            "Race dummies excluded from joint model (sparse in CPSRMS).\n"
            f"Morikawa k (police scale factor, hospital fixed at 1) = {sig['sigma']:.4f} "
            f"(log k = {sig['log_sigma']:.3f}; Wald p = {sig['p_wald']:.4g}, "
            f"LRT vs k=1: p = {sig['p_lrt']:.4g}).\n"
            f"Final predictors ({len(joint_sel)}): {', '.join(joint_sel)}."
        ),
    )
    build_joint_pub_table(est, spec).to_csv(RESULTS_DIR / f"{model_name}_pub_table.csv", index=False)
    _save_selection_history(
        RESULTS_DIR / "joint_severity_stepwise_history.csv",
        forward=joint_fwd,
        backward=joint_back,
        excluded=joint_excl,
        final=joint_sel,
    )
    fit_rows.append(_fit_summary_row("Joint", model_name, res, len(joint_sel)))

    pd.DataFrame(fit_rows).to_csv(RESULTS_DIR / "all_models_fit_summary.csv", index=False)
    _write_selected_json(neiss=neiss_sel, cpsrms=cps_sel, joint=joint_sel)

    print(f"\nJoint k = {sig['sigma']:.4f}  log k = {sig['log_sigma']:.3f}  "
          f"Wald p = {sig['p_wald']:.4g}  LRT p = {sig['p_lrt']:.4g}")
    print(f"\nSelected predictors written to {SELECTED_JSON}")
    print(f"All results saved under {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
