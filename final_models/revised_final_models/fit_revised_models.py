#!/usr/bin/env python3
"""Fit the requested revision of the four final e-bike severity models.

The previous final-model folder is imported read-only. All new results are
written below ``revised_final_models/results``.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from biogeme import models
from biogeme.expressions import Beta, Elem, Variable, exp, log


HERE = Path(__file__).resolve().parent
FINAL_MODELS = HERE.parent
BASE_DIR = FINAL_MODELS / "significance_focused_models"
sys.path.insert(0, str(BASE_DIR))
import fit_models as base  # noqa: E402


DATA = FINAL_MODELS.parent / "Data" / "combined_modeling_ebike_only.csv"
RESULTS = HERE / "results"

# Independent models retain their prior non-conflicting terms. Requested
# additions/removals and source restrictions are applied explicitly.
NEISS_INDEPENDENT = [
    "environment_related",
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_above59",
    "dummy_female",
    "dummy_rural",
]

CPSRMS_INDEPENDENT = [
    "human_related",
    "environment_related",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_above59",
    "equipment_related",
    "recreation_sport_dummy",
    "dummy_season_spring",
    "dummy_weekend",
]

# Source-restricted joint specification requested by the user.
NEISS_JOINT = [
    "environment_related",
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_above59",
    "dummy_female",
    "dummy_rural",
]

CPSRMS_JOINT = [
    "environment_related",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "human_related",
    "equipment_related",
    "recreation_sport_dummy",
    "dummy_season_spring",
    "dummy_weekend",
]

# Environment is the required common coefficient and scale anchor. Under-18
# is deliberately excluded from Model 4's unification candidates.
MODEL3_UNIFIED = {"environment_related"}
MODEL4_OPTIONAL_UNIFIED = ["dummy_wet", "dummy_age_18_24"]


def explicit_joint_frame(
    source_frames: dict[str, pd.DataFrame],
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
) -> pd.DataFrame:
    """Create a joint frame with an explicit source-selection indicator."""
    all_predictors = sorted(set(neiss_predictors) | set(cpsrms_predictors))
    parts = []
    for source in ("NEISS", "CPSRMS"):
        part = source_frames[source].copy()
        relevant = neiss_predictors if source == "NEISS" else cpsrms_predictors
        for variable in all_predictors:
            if variable not in relevant:
                part[variable] = 0.0
        part["IS_CPSRMS"] = int(source == "CPSRMS")
        parts.append(part[["IS_CPSRMS", "severity_level", *all_predictors]])
    return pd.concat(parts, ignore_index=True)


def build_explicit_joint_loglike(
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
    unified: set[str],
    *,
    with_scale: bool,
):
    """Select the source-specific likelihood using Biogeme's Elem expression."""
    utility_neiss = 0
    utility_cpsrms = 0
    for variable in neiss_predictors:
        parameter = (
            base.beta_name(variable)
            if variable in unified
            else base.beta_neiss(variable)
        )
        utility_neiss += Beta(parameter, 0, None, None, 0) * Variable(variable)
    for variable in cpsrms_predictors:
        parameter = (
            base.beta_name(variable)
            if variable in unified
            else base.beta_cpsrms(variable)
        )
        utility_cpsrms += Beta(parameter, 0, None, None, 0) * Variable(variable)
    if with_scale:
        utility_cpsrms *= exp(Beta(base.SCALE_PARAM, 0, None, None, 0))

    probabilities_neiss = base.ordered_logit(
        utility_neiss, Beta("TAU_NEISS", 1, None, None, 0)
    )
    probabilities_cpsrms = base.ordered_logit(
        utility_cpsrms, Beta("TAU_CPSRMS", -1, None, None, 0)
    )
    availability_neiss = {category: 1 for category in base.CATEGORIES}
    availability_cpsrms = {category: 1 for category in base.CATEGORIES}
    choice = Variable("severity_level")
    loglike_neiss = models.loglogit(
        {category: log(probabilities_neiss[category]) for category in base.CATEGORIES},
        availability_neiss,
        choice,
    )
    loglike_cpsrms = models.loglogit(
        {category: log(probabilities_cpsrms[category]) for category in base.CATEGORIES},
        availability_cpsrms,
        choice,
    )
    return Elem(
        {0: loglike_neiss, 1: loglike_cpsrms},
        Variable("IS_CPSRMS"),
    )


def fit_joint_explicit(
    frames: dict[str, pd.DataFrame],
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
    unified: set[str],
    out_dir: Path,
    model_name: str,
    *,
    html: bool = False,
    with_scale: bool = True,
) -> base.Fit:
    """Fit the joint model with explicit Biogeme source selection."""
    if with_scale and not unified:
        raise ValueError("An estimated scale requires a unified coefficient")
    if not unified.issubset(set(neiss_predictors) & set(cpsrms_predictors)):
        raise ValueError("Unified variables must occur in both source utilities")
    frame = explicit_joint_frame(frames, neiss_predictors, cpsrms_predictors)
    loglike = build_explicit_joint_loglike(
        neiss_predictors,
        cpsrms_predictors,
        unified,
        with_scale=with_scale,
    )
    fit = base.estimate(frame, loglike, model_name, out_dir, html=html)
    fit.predictors = list(neiss_predictors) + list(cpsrms_predictors)
    return fit


def parameter_names_for_single(predictors: list[str]) -> list[str]:
    return [base.beta_name(variable) for variable in predictors]


def save_single(fit: base.Fit, source: str, model_number: int) -> None:
    prefix = f"Model_{model_number}_{source}_revised"
    fit.parameters.to_csv(RESULTS / f"{prefix}_parameters.csv")
    base.save_single_outputs(fit, source, RESULTS, variant="revised")


def save_joint(
    fit: base.Fit,
    model_number: int,
    unified: set[str],
) -> None:
    prefix = f"Model_{model_number}_Joint_revised"
    fit.parameters.to_csv(RESULTS / f"{prefix}_parameters.csv")
    base.publication_table(
        fit,
        NEISS_JOINT,
        CPSRMS_JOINT,
        unified,
    ).to_csv(RESULTS / f"{prefix}_publication_table.csv", index=False)


def fit_model4_and_audit(
    frames: dict[str, pd.DataFrame], model3: base.Fit
) -> tuple[base.Fit, set[str], pd.DataFrame]:
    trials: list[dict[str, object]] = []
    fitted: dict[tuple[str, ...], base.Fit] = {}
    for count in range(len(MODEL4_OPTIONAL_UNIFIED) + 1):
        for additions in itertools.combinations(MODEL4_OPTIONAL_UNIFIED, count):
            unified = MODEL3_UNIFIED | set(additions)
            key = tuple(sorted(unified))
            fit = fit_joint_explicit(
                frames,
                NEISS_JOINT,
                CPSRMS_JOINT,
                unified,
                RESULTS,
                f"_model4_trial_{count}_{'_'.join(additions) or 'environment_only'}",
                with_scale=True,
            )
            fitted[key] = fit
            restrictions = len(unified) - len(MODEL3_UNIFIED)
            lr_stat = max(2.0 * (model3.ll - fit.ll), 0.0)
            lr_p = base.lrt_pvalue(model3.ll, fit.ll, restrictions) if restrictions else 1.0
            trials.append(
                {
                    "unified_variables": ",".join(key),
                    "additional_restrictions_vs_model3": restrictions,
                    "log_likelihood": fit.ll,
                    "LR_statistic_vs_model3": lr_stat,
                    "LR_p_vs_model3": lr_p,
                    "AIC": fit.aic,
                    "BIC": fit.bic,
                    "converged": base.converged(fit.results),
                    "eligible_at_5pct": restrictions > 0 and lr_p >= base.ALPHA,
                    "selected": False,
                }
            )

    audit = pd.DataFrame(trials)
    eligible = audit.loc[audit["eligible_at_5pct"]].copy()
    if eligible.empty:
        # Keep a distinct Model 4 artifact even if no added equality restriction
        # survives; this outcome is clearly marked in the audit and summary.
        selected_row = audit.iloc[0]
    else:
        eligible["n_unified"] = eligible["unified_variables"].str.count(",") + 1
        selected_row = eligible.sort_values(
            ["n_unified", "AIC", "unified_variables"],
            ascending=[False, True, True],
        ).iloc[0]
    audit.loc[selected_row.name, "selected"] = True
    chosen = set(str(selected_row["unified_variables"]).split(","))
    final = fit_joint_explicit(
        frames,
        NEISS_JOINT,
        CPSRMS_JOINT,
        chosen,
        RESULTS,
        "Model_4_Joint_partially_unified_revised_ordered_logit",
        html=True,
        with_scale=True,
    )
    return final, chosen, audit


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA)

    independent_frames = {
        "NEISS": base.fixed_sample(raw, "NEISS", NEISS_INDEPENDENT),
        "CPSRMS": base.fixed_sample(raw, "CPSRMS", CPSRMS_INDEPENDENT),
    }
    joint_frames = {
        "NEISS": base.fixed_sample(raw, "NEISS", NEISS_JOINT),
        "CPSRMS": base.fixed_sample(raw, "CPSRMS", CPSRMS_JOINT),
    }

    model1 = base.fit_single(
        independent_frames["NEISS"],
        NEISS_INDEPENDENT,
        "NEISS",
        RESULTS,
        "Model_1_NEISS_revised_ordered_logit",
        html=True,
    )
    save_single(model1, "NEISS", 1)

    model2 = base.fit_single(
        independent_frames["CPSRMS"],
        CPSRMS_INDEPENDENT,
        "CPSRMS",
        RESULTS,
        "Model_2_CPSRMS_revised_ordered_logit",
        html=True,
    )
    save_single(model2, "CPSRMS", 2)

    model3 = fit_joint_explicit(
        joint_frames,
        NEISS_JOINT,
        CPSRMS_JOINT,
        MODEL3_UNIFIED,
        RESULTS,
        "Model_3_Joint_source_restricted_revised_ordered_logit",
        html=True,
        with_scale=True,
    )
    save_joint(model3, 3, MODEL3_UNIFIED)

    # Restricted model for the requested age-under-18 equality LR test.
    under18_unified = MODEL3_UNIFIED | {"dummy_age_under18"}
    under18_restricted = fit_joint_explicit(
        joint_frames,
        NEISS_JOINT,
        CPSRMS_JOINT,
        under18_unified,
        RESULTS,
        "_Age_under18_unified_LR_restricted",
        with_scale=True,
    )
    under18_lr = max(2.0 * (model3.ll - under18_restricted.ll), 0.0)
    under18_p = base.lrt_pvalue(model3.ll, under18_restricted.ll, 1)
    pd.DataFrame(
        [
            {
                "test": "H0: age-under-18 coefficients are equal in NEISS and CPSRMS",
                "unrestricted_model": "Model 3 (age under 18 separate)",
                "restricted_model": "Environment and age under 18 unified",
                "unrestricted_log_likelihood": model3.ll,
                "restricted_log_likelihood": under18_restricted.ll,
                "LR_statistic": under18_lr,
                "df": 1,
                "p_value": under18_p,
                "decision_at_5pct": (
                    "Reject equality; retain separate coefficients"
                    if under18_p < base.ALPHA
                    else "Do not reject equality; retained separately by request"
                ),
            }
        ]
    ).to_csv(RESULTS / "age_under18_equality_LR_test.csv", index=False)

    model4, model4_unified, model4_audit = fit_model4_and_audit(
        joint_frames, model3
    )
    model4_audit.to_csv(RESULTS / "model4_unification_LR_tests.csv", index=False)
    save_joint(model4, 4, model4_unified)

    # Test the estimated Morikawa scale against k=1 for both joint models.
    model3_k1 = fit_joint_explicit(
        joint_frames,
        NEISS_JOINT,
        CPSRMS_JOINT,
        MODEL3_UNIFIED,
        RESULTS,
        "_Model_3_scale_fixed_k1",
        with_scale=False,
    )
    model4_k1 = fit_joint_explicit(
        joint_frames,
        NEISS_JOINT,
        CPSRMS_JOINT,
        model4_unified,
        RESULTS,
        "_Model_4_scale_fixed_k1",
        with_scale=False,
    )

    scale_tests = []
    for name, fit, fixed in (
        ("Model 3", model3, model3_k1),
        ("Model 4", model4, model4_k1),
    ):
        scale = base.scale_summary(fit)
        scale_tests.append(
            {
                "model": name,
                "log_scale": scale["log_k"],
                "scale_k": scale["k"],
                "robust_Wald_p": scale["wald_p"],
                "LR_p_vs_k_equal_1": base.lrt_pvalue(fit.ll, fixed.ll, 1),
            }
        )
    pd.DataFrame(scale_tests).to_csv(RESULTS / "joint_scale_tests.csv", index=False)

    comparisons = [
        base.comparison_row("Model 1 — NEISS revised", model1, parameter_names_for_single(NEISS_INDEPENDENT)),
        base.comparison_row("Model 2 — CPSRMS revised", model2, parameter_names_for_single(CPSRMS_INDEPENDENT)),
        base.comparison_row(
            "Model 3 — Joint source-restricted revised",
            model3,
            base.joint_parameter_names(NEISS_JOINT, CPSRMS_JOINT, MODEL3_UNIFIED),
        ),
        base.comparison_row(
            "Model 4 — Joint partially unified revised",
            model4,
            base.joint_parameter_names(NEISS_JOINT, CPSRMS_JOINT, model4_unified),
        ),
    ]
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)

    specification = {
        "data": str(DATA.resolve()),
        "previous_results_preserved": str(BASE_DIR / "results"),
        "joint_likelihood_selection": (
            "Biogeme Elem({0: loglike_NEISS, 1: loglike_CPSRMS}, IS_CPSRMS)"
        ),
        "severity_category_availability": {
            "NEISS": {"1": 1, "2": 1, "3": 1},
            "CPSRMS": {"1": 1, "2": 1, "3": 1},
        },
        "interpretation_of_street_request": (
            "Street/highway is NEISS-only in joint models and is re-estimated "
            "inside the joint likelihood; it is not fixed to the independent point estimate."
        ),
        "model_1_NEISS_predictors": NEISS_INDEPENDENT,
        "model_2_CPSRMS_predictors": CPSRMS_INDEPENDENT,
        "joint_NEISS_predictors": NEISS_JOINT,
        "joint_CPSRMS_predictors": CPSRMS_JOINT,
        "model_3_unified": sorted(MODEL3_UNIFIED),
        "model_4_unified": sorted(model4_unified),
        "age_under18_LR_p": under18_p,
        "age_under18_final_treatment": "source-specific in both joint models",
        "numberofmodes_included": False,
        "sample_sizes": {
            "model_1_NEISS": len(independent_frames["NEISS"]),
            "model_2_CPSRMS": len(independent_frames["CPSRMS"]),
            "joint_NEISS": len(joint_frames["NEISS"]),
            "joint_CPSRMS": len(joint_frames["CPSRMS"]),
            "joint_total": len(joint_frames["NEISS"]) + len(joint_frames["CPSRMS"]),
        },
    }
    (RESULTS / "selected_specifications.json").write_text(
        json.dumps(specification, indent=2) + "\n", encoding="utf-8"
    )

    summary = [
        "REVISED FINAL ORDERED-LOGIT MODELS",
        "Previous significance_focused_models/results files were not changed.",
        "Joint likelihood uses explicit Biogeme Elem source selection; all three severity categories are available in both sources.",
        "",
        f"Model 1 NEISS predictors: {', '.join(NEISS_INDEPENDENT)}",
        f"Model 2 CPSRMS predictors: {', '.join(CPSRMS_INDEPENDENT)}",
        f"Joint NEISS predictors: {', '.join(NEISS_JOINT)}",
        f"Joint CPSRMS predictors: {', '.join(CPSRMS_JOINT)}",
        f"Model 3 unified: {', '.join(sorted(MODEL3_UNIFIED))}",
        f"Model 4 unified: {', '.join(sorted(model4_unified))}",
        f"Age-under-18 equality LR test: statistic={under18_lr:.6f}, df=1, p={under18_p:.6g}",
        "Age under 18 remains source-specific in both joint models as requested.",
        "Street/highway is NEISS-only and is re-estimated in the joint likelihood.",
        "Number of modes is excluded from all four models.",
        "",
        comparison.to_string(index=False),
    ]
    (RESULTS / "SUMMARY.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"\nOutputs: {RESULTS}")


if __name__ == "__main__":
    main()
