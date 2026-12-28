#!/usr/bin/env python3
"""LR-test Rural, Spring, and Weekend while excluding Black race."""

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
    "dummy_season_spring": "CPSRMS",
    "dummy_weekend": "CPSRMS",
}


def specs(variables: list[str]) -> tuple[list[str], list[str]]:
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
    variables = list(EXTRAS)
    full_neiss, full_cpsrms = specs(variables)
    frames = {
        "NEISS": base.fixed_sample(raw, "NEISS", full_neiss),
        "CPSRMS": base.fixed_sample(raw, "CPSRMS", full_cpsrms),
    }

    tests = [
        ("Rural", ["dummy_rural"]),
        ("Spring season", ["dummy_season_spring"]),
        ("Weekend", ["dummy_weekend"]),
        ("Spring and Weekend", ["dummy_season_spring", "dummy_weekend"]),
        ("All three, Black excluded", variables),
    ]
    rows = []
    for model_label, unified in (
        ("Model 3", revised.MODEL3_UNIFIED),
        ("Model 4", {"environment_related", "dummy_wet", "dummy_age_18_24"}),
    ):
        restricted = base.fit_joint(
            frames,
            revised.NEISS_JOINT,
            revised.CPSRMS_JOINT,
            unified,
            OUT,
            f"_{model_label.replace(' ', '_')}_no_black_restricted",
            with_scale=True,
        )
        for test_label, additions in tests:
            neiss, cpsrms = specs(additions)
            expanded = base.fit_joint(
                frames,
                neiss,
                cpsrms,
                unified,
                OUT,
                f"_{model_label.replace(' ', '_')}_no_black_{test_label.replace(' ', '_')}",
                with_scale=True,
            )
            statistic = max(2.0 * (expanded.ll - restricted.ll), 0.0)
            p_value = base.lrt_pvalue(expanded.ll, restricted.ll, len(additions))
            pcol = base.p_column(expanded.parameters)
            robust = []
            for variable in additions:
                parameter = (
                    base.beta_neiss(variable)
                    if EXTRAS[variable] == "NEISS"
                    else base.beta_cpsrms(variable)
                )
                robust.append(
                    f"{variable}={float(expanded.parameters.loc[parameter, pcol]):.6g}"
                )
            rows.append(
                {
                    "joint_model": model_label,
                    "test": test_label,
                    "added_variables": ",".join(additions),
                    "N_NEISS": len(frames["NEISS"]),
                    "N_CPSRMS": len(frames["CPSRMS"]),
                    "N_total": len(frames["NEISS"]) + len(frames["CPSRMS"]),
                    "LR_statistic": statistic,
                    "df": len(additions),
                    "LR_p_value": p_value,
                    "passes_LR_at_5pct": p_value < base.ALPHA,
                    "added_robust_pvalues": ";".join(robust),
                }
            )

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "no_black_joint_addition_LR_tests.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
