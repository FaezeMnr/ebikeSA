#!/usr/bin/env python3
"""LR-test Rural, Black race, Spring, and Weekend in both joint models."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_revised_models as revised  # noqa: E402


base = revised.base
OUT = HERE / "additional_variable_tests"

EXTRAS = {
    "dummy_rural": "NEISS",
    "dummy_race_black": "NEISS",
    "dummy_season_spring": "CPSRMS",
    "dummy_weekend": "CPSRMS",
}

TESTS = [
    ("Rural", ["dummy_rural"]),
    ("Black race", ["dummy_race_black"]),
    ("Spring season", ["dummy_season_spring"]),
    ("Weekend", ["dummy_weekend"]),
    ("NEISS block", ["dummy_rural", "dummy_race_black"]),
    ("CPSRMS block", ["dummy_season_spring", "dummy_weekend"]),
    ("All four variables", list(EXTRAS)),
]


def augmented_specs(variables: list[str]) -> tuple[list[str], list[str]]:
    neiss = list(revised.NEISS_JOINT)
    cpsrms = list(revised.CPSRMS_JOINT)
    for variable in variables:
        target = neiss if EXTRAS[variable] == "NEISS" else cpsrms
        if variable not in target:
            target.append(variable)
    return neiss, cpsrms


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(revised.DATA)

    # Every restricted and expanded fit uses these same rows. The sample is
    # defined by the full four-variable specification so every LR statistic is
    # nested and directly comparable.
    full_neiss, full_cpsrms = augmented_specs(list(EXTRAS))
    frames = {
        "NEISS": base.fixed_sample(raw, "NEISS", full_neiss),
        "CPSRMS": base.fixed_sample(raw, "CPSRMS", full_cpsrms),
    }

    rows: list[dict[str, object]] = []
    model_definitions = [
        ("Model 3", revised.MODEL3_UNIFIED),
        ("Model 4", {"environment_related", "dummy_wet", "dummy_age_18_24"}),
    ]
    for model_label, unified in model_definitions:
        restricted = base.fit_joint(
            frames,
            revised.NEISS_JOINT,
            revised.CPSRMS_JOINT,
            unified,
            OUT,
            f"_{model_label.replace(' ', '_')}_restricted_same_sample",
            with_scale=True,
        )
        for test_label, variables in TESTS:
            neiss, cpsrms = augmented_specs(variables)
            expanded = base.fit_joint(
                frames,
                neiss,
                cpsrms,
                unified,
                OUT,
                f"_{model_label.replace(' ', '_')}_{test_label.replace(' ', '_')}",
                with_scale=True,
            )
            df = len(variables)
            statistic = max(2.0 * (expanded.ll - restricted.ll), 0.0)
            lr_p = base.lrt_pvalue(expanded.ll, restricted.ll, df)
            pcol = base.p_column(expanded.parameters)
            robust_pvalues = []
            coefficients = []
            for variable in variables:
                parameter = (
                    base.beta_neiss(variable)
                    if EXTRAS[variable] == "NEISS"
                    else base.beta_cpsrms(variable)
                )
                robust_pvalues.append(
                    f"{variable}={float(expanded.parameters.loc[parameter, pcol]):.6g}"
                )
                coefficients.append(
                    f"{variable}={float(expanded.parameters.loc[parameter, 'Value']):.6g}"
                )
            rows.append(
                {
                    "joint_model": model_label,
                    "test": test_label,
                    "added_variables": ",".join(variables),
                    "N_NEISS": len(frames["NEISS"]),
                    "N_CPSRMS": len(frames["CPSRMS"]),
                    "N_total": len(frames["NEISS"]) + len(frames["CPSRMS"]),
                    "restricted_log_likelihood": restricted.ll,
                    "expanded_log_likelihood": expanded.ll,
                    "LR_statistic": statistic,
                    "df": df,
                    "LR_p_value": lr_p,
                    "passes_LR_at_5pct": lr_p < base.ALPHA,
                    "added_coefficients": ";".join(coefficients),
                    "added_robust_pvalues": ";".join(robust_pvalues),
                }
            )

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "additional_joint_variable_LR_tests.csv", index=False)
    summary = results[
        [
            "joint_model",
            "test",
            "N_total",
            "LR_statistic",
            "df",
            "LR_p_value",
            "passes_LR_at_5pct",
            "added_coefficients",
            "added_robust_pvalues",
        ]
    ]
    (OUT / "SUMMARY.txt").write_text(summary.to_string(index=False) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nResults: {OUT}")


if __name__ == "__main__":
    main()
