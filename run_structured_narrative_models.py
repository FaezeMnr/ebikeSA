#!/usr/bin/env python3
"""
Two-stage severity modeling (advisor workflow):

  Stage 1 — Structured database fields only (no narrative classifiers).
  Stage 2 — Stage 1 predictors + narrative/LLM-derived variables added stepwise.

Also runs CPSRMS validation: street/highway from ir_localename (DB) vs narrative regex,
using the Stage 1 CPSRMS structured predictors as the base model.

Structured predictors:
  age, gender, race, rural/urban, season, weekend, weather-inferred wet road,
  incident locale dummies (street/highway, home, recreation).

Narrative / LLM-derived predictors:
  equipment_related, human_related, environment_related, numberofmodes, dummy_ebike.

Run:
  python3 run_structured_narrative_models.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from biogeme_ordered_models import (
    MIN_POSITIVE_EVENTS,
    RESULTS_DIR,
    _default_unify,
    _general_stat,
    augment_joint_forward,
    build_joint_pub_table,
    build_pub_table,
    default_param_label,
    fit_cpsrms,
    fit_joint,
    fit_neiss,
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
OUTPUT_JSON = ROOT / "final_models" / "structured_narrative_predictors.json"

# --- Structured (database / geocoded / coded fields; not narrative classifiers) ---
STRUCTURED_SHARED = [
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_45_59",
    "dummy_age_above59",
    "dummy_female",
    "dummy_race_black",
    "dummy_race_asian",
    "dummy_race_other",
    "dummy_rural",
    "dummy_season_spring",
    "dummy_season_summer",
    "dummy_season_winter",
    "dummy_weekend",
    "dummy_wet",
]

STRUCTURED_LOCALE = [
    "street_highway_dummy",
    "home_dummy",
    "recreation_sport_dummy",
]

NARRATIVE_DERIVED = [
    "equipment_related",
    "human_related",
    "environment_related",
    "numberofmodes",
    "dummy_ebike",
]

RACE = ["dummy_race_black", "dummy_race_asian", "dummy_race_other"]
STRUCTURED_NO_RACE = [c for c in STRUCTURED_SHARED if c not in RACE]

STRUCTURED_NEISS = STRUCTURED_SHARED + STRUCTURED_LOCALE
STRUCTURED_CPSRMS = STRUCTURED_NO_RACE  # locale often Unspecified in CPSRMS
STRUCTURED_JOINT = STRUCTURED_NO_RACE + STRUCTURED_LOCALE

NARRATIVE_NEISS = NARRATIVE_DERIVED
NARRATIVE_CPSRMS = NARRATIVE_DERIVED
NARRATIVE_JOINT = NARRATIVE_DERIVED

LABELS = {
    "dummy_age_under18": "Age under 18 (vs 25-44)",
    "dummy_age_18_24": "Age 18-24 (vs 25-44)",
    "dummy_age_45_59": "Age 45-59 (vs 25-44)",
    "dummy_age_above59": "Age 60+ (vs 25-44)",
    "dummy_female": "Female (vs male)",
    "dummy_race_black": "Black (vs White)",
    "dummy_race_asian": "Asian (vs White)",
    "dummy_race_other": "Other race (vs White)",
    "equipment_related": "Equipment-related (narrative)",
    "human_related": "Human-related (narrative)",
    "environment_related": "Environment-related (narrative)",
    "dummy_rural": "Rural (vs urban)",
    "dummy_season_spring": "Spring (vs autumn)",
    "dummy_season_summer": "Summer (vs autumn)",
    "dummy_season_winter": "Winter (vs autumn)",
    "dummy_weekend": "Weekend (vs weekday)",
    "dummy_wet": "Wet road (weather-inferred)",
    "numberofmodes": "Transport modes (narrative)",
    "street_highway_dummy": "Street/highway (structured locale)",
    "home_dummy": "Home (structured locale)",
    "recreation_sport_dummy": "Recreation/sport (structured locale)",
    "dummy_ebike": "E-bike (narrative/product)",
}


def _register(cols: list[str]) -> None:
    from biogeme_ordered_models import PARAM_LABELS, beta_name

    for col in cols:
        label = LABELS.get(col, default_param_label(col))
        PARAM_LABELS[beta_name(col)] = label
        register_joint_labels(col, label)


def _print_stage(title: str, selected: list[str], hist_fwd, hist_back, excluded) -> None:
    print(f"\n{title}")
    if excluded:
        print("  Excluded (sparse):")
        for row in excluded:
            print(f"    {row['variable']}: {row['reason']}")
    for h in hist_fwd:
        print(
            f"  forward +{h.get('added') or 'null'}  LL={h.get('ll', float('nan')):.2f}  "
            f"LRT p={h.get('lrt_p', float('nan')):.4g}"
        )
    for h in hist_back:
        print(
            f"  backward -{h['dropped']}  LL={h.get('ll', float('nan')):.2f}  "
            f"LRT p(remove)={h.get('lrt_p_remove', float('nan')):.4g}"
        )
    print(f"  => {selected}")


def _augment_single(
    df: pd.DataFrame,
    base: list[str],
    candidates: list[str],
    *,
    source: str,
    alpha: float = 0.05,
) -> tuple[list[str], list[dict]]:
    """Add narrative variables one at a time if LRT significant (fixed order)."""
    from biogeme_ordered_models import lrt_pvalue

    fit = fit_neiss if source == "NEISS" else fit_cpsrms
    selected = list(base)
    history: list[dict] = []
    pool = [c for c in candidates if c not in selected]

    null_spec = spec_from_cols(selected)
    null_res, _ = fit(df, null_spec, model_name=f"_{source}_aug_base")
    best_ll = _general_stat(null_res, "Final log likelihood")

    for var in pool:
        trial = selected + [var]
        trial_spec = spec_from_cols(trial)
        try:
            res, _ = fit(df, trial_spec, model_name=f"_{source}_aug_{var}")
        except Exception as exc:  # noqa: BLE001
            history.append({"added": var, "note": f"fit_failed: {exc}"})
            continue
        ll = _general_stat(res, "Final log likelihood")
        p = lrt_pvalue(ll, best_ll, df=1)
        if p < alpha:
            selected.append(var)
            best_ll = ll
            history.append({"added": var, "ll": ll, "lrt_p": p, "variables": ",".join(selected)})
        else:
            history.append({"added": var, "ll": best_ll, "lrt_p": p, "note": "not_significant"})
    return selected, history


def _fit_and_save_single(
    df: pd.DataFrame,
    selected: list[str],
    *,
    source: str,
    stage: str,
) -> tuple[object, pd.DataFrame]:
    model_name = f"{source}_severity_{stage}_ordered_logit"
    spec = spec_from_cols(selected)
    fit = fit_neiss if source == "NEISS" else fit_cpsrms
    res, est = fit(df, spec, model_name=model_name, save=True)
    save_outputs(
        model_name,
        res,
        est,
        notes=f"{source} {stage} model. Predictors: {', '.join(selected)}.",
    )
    build_pub_table(est, spec).to_csv(RESULTS_DIR / f"{model_name}_pub_table.csv", index=False)
    return res, est


def _fit_and_save_joint(df: pd.DataFrame, selected: list[str], *, stage: str) -> tuple[object, pd.DataFrame]:
    model_name = f"Joint_severity_{stage}_ordered_logit"
    unify = _default_unify(selected) if stage == "structured_plus_narrative" else frozenset()
    spec = joint_spec_from_cols(selected, unify_cols=unify)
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
            f"Joint {stage} model. Predictors: {', '.join(selected)}.\n"
            + (
                f"Pooled across sources: {', '.join(sorted(unify))}.\n"
                if unify
                else ""
            )
            + f"Morikawa k = {sig['sigma']:.4f} (Wald p = {sig['p_wald']:.4g})."
        ),
    )
    build_joint_pub_table(est, spec).to_csv(RESULTS_DIR / f"{model_name}_pub_table.csv", index=False)
    return res, est


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_cols = sorted(
        set(STRUCTURED_NEISS + STRUCTURED_CPSRMS + STRUCTURED_JOINT + NARRATIVE_DERIVED)
    )
    _register(all_cols)

    combined = build_combined()
    neiss = combined[combined["dataset_origin"] == "NEISS"].copy()
    cpsrms = combined[combined["dataset_origin"] == "CPSRMS"].copy()

    results: dict = {"structured": {}, "structured_plus_narrative": {}, "narrative_added": {}}

    print("=" * 72)
    print("STAGE 1 — STRUCTURED DATABASE VARIABLES ONLY")
    print("=" * 72)

    neiss_s1, nf1, nb1, ex1 = stepwise_single_pipeline(
        neiss, STRUCTURED_NEISS, source="NEISS", alpha=0.05
    )
    _print_stage("NEISS structured:", neiss_s1, nf1, nb1, ex1)
    _fit_and_save_single(neiss, neiss_s1, source="NEISS", stage="structured")

    cps_s1, cf1, cb1, ex2 = stepwise_single_pipeline(
        cpsrms, STRUCTURED_CPSRMS, source="CPSRMS", alpha=0.05
    )
    _print_stage("CPSRMS structured:", cps_s1, cf1, cb1, ex2)
    _fit_and_save_single(cpsrms, cps_s1, source="CPSRMS", stage="structured")

    joint_s1, ju1, jf1, jb1, ex3 = stepwise_joint_pipeline(
        combined, STRUCTURED_JOINT, alpha=0.05, unify_anchor=None, require_sigma=False
    )
    _print_stage("Joint structured:", joint_s1, jf1, jb1, ex3)
    _fit_and_save_joint(combined, joint_s1, stage="structured")

    results["structured"] = {"NEISS": neiss_s1, "CPSRMS": cps_s1, "Joint": joint_s1}

    print("\n" + "=" * 72)
    print("STAGE 2 — ADD NARRATIVE / LLM-DERIVED VARIABLES")
    print("=" * 72)

    neiss_s2, neiss_aug = _augment_single(
        neiss, neiss_s1, NARRATIVE_NEISS, source="NEISS", alpha=0.05
    )
    added_n = [c for c in neiss_s2 if c not in neiss_s1]
    print(f"\nNEISS: added {added_n or '(none)'}")
    _fit_and_save_single(neiss, neiss_s2, source="NEISS", stage="structured_plus_narrative")

    cps_s2, cps_aug = _augment_single(
        cpsrms, cps_s1, NARRATIVE_CPSRMS, source="CPSRMS", alpha=0.05
    )
    added_c = [c for c in cps_s2 if c not in cps_s1]
    print(f"CPSRMS: added {added_c or '(none)'}")
    _fit_and_save_single(cpsrms, cps_s2, source="CPSRMS", stage="structured_plus_narrative")

    joint_pool = [c for c in NARRATIVE_JOINT if c not in joint_s1]
    joint_s2, ju2, hist_aug = augment_joint_forward(
        combined, joint_s1, joint_pool, alpha=0.05, unify_anchor=None
    )
    added_j = [c for c in joint_s2 if c not in joint_s1]
    print(f"Joint: added {added_j or '(none)'}")
    _fit_and_save_joint(combined, joint_s2, stage="structured_plus_narrative")

    results["structured_plus_narrative"] = {
        "NEISS": neiss_s2,
        "CPSRMS": cps_s2,
        "Joint": joint_s2,
    }
    results["narrative_added"] = {"NEISS": added_n, "CPSRMS": added_c, "Joint": added_j}

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(results, indent=2) + "\n")

    # Model comparison table
    rows = []
    for source, df_sub in [("NEISS", neiss), ("CPSRMS", cpsrms), ("Joint", combined)]:
        for stage, sel in [
            ("structured", results["structured"][source]),
            ("structured_plus_narrative", results["structured_plus_narrative"][source]),
        ]:
            if source == "Joint":
                unify = _default_unify(sel) if stage == "structured_plus_narrative" else frozenset()
                spec = joint_spec_from_cols(sel, unify_cols=unify)
                res, _ = fit_joint(df_sub, spec, model_name=f"_cmp_{stage}", with_scale=True)
            else:
                spec = spec_from_cols(sel)
                fit = fit_neiss if source == "NEISS" else fit_cpsrms
                res, _ = fit(df_sub, spec, model_name=f"_cmp_{stage}")
            rows.append(
                {
                    "source": source,
                    "stage": stage,
                    "n_predictors": len(sel),
                    "predictors": ",".join(sel),
                    "n_obs": int(res.getGeneralStatistics()["Sample size"].value),
                    "log_likelihood": _general_stat(res, "Final log likelihood"),
                    "aic": _general_stat(res, "Akaike Information Criterion"),
                    "bic": _general_stat(res, "Bayesian Information Criterion"),
                }
            )
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "structured_vs_narrative_model_comparison.csv", index=False)

    print("\n" + "=" * 72)
    print("DB vs NARRATIVE VALIDATION (street/highway, CPSRMS)")
    print("Run: python3 run_llm_validation.py")
    print("=" * 72)
    print(f"\nSaved predictor lists: {OUTPUT_JSON}")
    print(f"Comparison table: {RESULTS_DIR / 'structured_vs_narrative_model_comparison.csv'}")


if __name__ == "__main__":
    main()
