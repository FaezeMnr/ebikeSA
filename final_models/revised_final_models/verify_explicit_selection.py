#!/usr/bin/env python3
"""Verify indicator-gated and explicit Biogeme source selection are equivalent."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from biogeme import models
from biogeme.expressions import Beta, Elem, Variable, exp, log


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_revised_models as revised  # noqa: E402


base = revised.base
OUT = HERE / "availability_verification"
TOLERANCE = 1.0e-5


def explicit_selection_frame(
    source_frames: dict[str, pd.DataFrame],
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
) -> pd.DataFrame:
    """Create a combined frame with an explicit data-source selector."""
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


def build_explicit_selection_loglike(
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
    unified: set[str],
):
    """Use Elem to select the NEISS or CPSRMS likelihood explicitly."""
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

    utility_cpsrms *= exp(Beta(base.SCALE_PARAM, 0, None, None, 0))
    probabilities_neiss = base.ordered_logit(
        utility_neiss, Beta("TAU_NEISS", 1, None, None, 0)
    )
    probabilities_cpsrms = base.ordered_logit(
        utility_cpsrms, Beta("TAU_CPSRMS", -1, None, None, 0)
    )

    # All three severity categories occur in both datasets and therefore have
    # availability equal to one. Elem explicitly selects the data-source
    # likelihood contribution for each observation.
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


def fit_explicit(
    frames: dict[str, pd.DataFrame], unified: set[str], model_name: str
) -> base.Fit:
    return revised.fit_joint_explicit(
        frames,
        revised.NEISS_JOINT,
        revised.CPSRMS_JOINT,
        unified,
        OUT,
        model_name,
        html=True,
        with_scale=True,
    )


def compare(model: str, gated: base.Fit, explicit: base.Fit) -> tuple[pd.DataFrame, dict[str, object]]:
    gated_parameters = gated.parameters.sort_index()
    explicit_parameters = explicit.parameters.sort_index()
    if list(gated_parameters.index) != list(explicit_parameters.index):
        raise RuntimeError(f"{model}: parameter names differ")

    columns = [
        column
        for column in ("Value", "Rob. Std err", "Rob. t-test", "Rob. p-value")
        if column in gated_parameters.columns and column in explicit_parameters.columns
    ]
    comparison = pd.DataFrame(index=gated_parameters.index)
    comparison.index.name = "parameter"
    for column in columns:
        label = column.lower().replace(".", "").replace(" ", "_").replace("-", "_")
        comparison[f"gated_{label}"] = gated_parameters[column]
        comparison[f"explicit_{label}"] = explicit_parameters[column]
        comparison[f"absolute_difference_{label}"] = (
            gated_parameters[column] - explicit_parameters[column]
        ).abs()

    value_difference = float(comparison["absolute_difference_value"].max())
    ll_difference = abs(gated.ll - explicit.ll)
    summary = {
        "model": model,
        "N": int(base.general_stat(gated.results, "Sample size")),
        "gated_log_likelihood": gated.ll,
        "explicit_log_likelihood": explicit.ll,
        "absolute_log_likelihood_difference": ll_difference,
        "maximum_absolute_coefficient_difference": value_difference,
        "coefficient_tolerance": TOLERANCE,
        "estimates_identical_within_tolerance": (
            ll_difference < TOLERANCE and value_difference < TOLERANCE
        ),
    }
    return comparison, summary


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(revised.DATA)
    frames = {
        "NEISS": base.fixed_sample(raw, "NEISS", revised.NEISS_JOINT),
        "CPSRMS": base.fixed_sample(raw, "CPSRMS", revised.CPSRMS_JOINT),
    }
    definitions = [
        ("Model 3", revised.MODEL3_UNIFIED),
        ("Model 4", {"environment_related", "dummy_wet", "dummy_age_18_24"}),
    ]

    summaries = []
    for model, unified in definitions:
        tag = model.replace(" ", "_")
        gated = base.fit_joint(
            frames,
            revised.NEISS_JOINT,
            revised.CPSRMS_JOINT,
            unified,
            OUT,
            f"_{tag}_indicator_gated_verification",
            with_scale=True,
        )
        explicit = fit_explicit(
            frames, unified, f"{tag}_explicit_selection_verification"
        )
        comparison, summary = compare(model, gated, explicit)
        comparison.to_csv(OUT / f"{tag}_parameter_comparison.csv")
        explicit.parameters.to_csv(OUT / f"{tag}_explicit_selection_parameters.csv")
        summaries.append(summary)

    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(OUT / "explicit_selection_equivalence_summary.csv", index=False)
    (OUT / "README.txt").write_text(
        "Explicit formulation: Elem({0: loglike_NEISS, 1: loglike_CPSRMS}, "
        "IS_CPSRMS). All ordered-severity categories have availability=1 because "
        "categories 1, 2, and 3 occur in both datasets.\n\n"
        + summary_frame.to_string(index=False)
        + "\n",
        encoding="utf-8",
    )
    print(summary_frame.to_string(index=False))
    if not bool(summary_frame["estimates_identical_within_tolerance"].all()):
        raise RuntimeError("Explicit selection did not reproduce the gated estimates")


if __name__ == "__main__":
    main()
