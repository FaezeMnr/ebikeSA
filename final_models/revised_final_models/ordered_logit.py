"""Shared ordered-logit estimation and reporting for the revised models."""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import biogeme.biogeme as bio
import biogeme.database as db
import biogeme.models as models
import numpy as np
import pandas as pd
from biogeme.expressions import Beta, Variable, log
from biogeme.parameters import Parameters
from scipy import stats

ALPHA = 0.05
CATEGORIES = [1, 2, 3]
SCALE_PARAM = "LOG_MORIKAWA_RATIO"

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
    "dummy_wet": "Wet road (vs dry)",
    "street_highway_dummy": "Street/highway location",
    "home_dummy": "Home location",
    "recreation_sport_dummy": "Recreation/sport location",
    "dummy_race_black": "Black (vs White)",
    "dummy_race_asian": "Asian (vs White)",
    "dummy_race_other": "Other race (vs White)",
    "equipment_related": "Equipment-related factor",
    "human_related": "Human-related factor",
    "environment_related": "Environment-related factor",
    "numberofmodes": "Number of transportation modes",
}


@dataclass
class Fit:
    results: object
    parameters: pd.DataFrame
    predictors: list[str]

    @property
    def ll(self) -> float:
        return general_stat(self.results, "Final log likelihood")

    @property
    def aic(self) -> float:
        return general_stat(self.results, "Akaike Information Criterion")

    @property
    def bic(self) -> float:
        return general_stat(self.results, "Bayesian Information Criterion")

def beta_name(col: str) -> str:
    return f"B_{col.upper()}"


def beta_neiss(col: str) -> str:
    return f"{beta_name(col)}_NEISS"


def beta_cpsrms(col: str) -> str:
    return f"{beta_name(col)}_CPSRMS"


def general_stat(results, key: str) -> float:
    attrs = {
        "Final log likelihood": "final_log_likelihood",
        "Sample size": "sample_size",
        "Akaike Information Criterion": "akaike_information_criterion",
        "Bayesian Information Criterion": "bayesian_information_criterion",
        "Number of estimated parameters": "number_of_parameters",
    }
    attr = attrs[key]
    if hasattr(results, attr):
        return float(getattr(results, attr))
    getter = getattr(results, "getGeneralStatistics", None) or getattr(
        results, "get_general_statistics"
    )
    value = getter()[key]
    return float(value.value if hasattr(value, "value") else value)


def p_column(est: pd.DataFrame) -> str:
    for name in ("Rob. p-value", "Rob. p_value", "p-value", "p_value"):
        if name in est.columns:
            return name
    matches = [c for c in est.columns if "p" in str(c).lower() and "value" in str(c).lower()]
    if not matches:
        raise KeyError(f"No p-value column in {list(est.columns)}")
    return matches[-1]


def se_column(est: pd.DataFrame) -> str:
    for name in ("Rob. Std err", "Rob. Std. err", "Std err", "Std. err"):
        if name in est.columns:
            return name
    matches = [c for c in est.columns if "std" in str(c).lower()]
    return matches[-1]


def get_parameters(results) -> pd.DataFrame:
    getter = getattr(results, "getEstimatedParameters", None) or getattr(
        results, "get_estimated_parameters"
    )
    out = getter()
    if "Name" in out.columns:
        out = out.set_index("Name")
    return out


def converged(results) -> bool:
    flag = results.algorithm_has_converged
    return bool(flag() if callable(flag) else flag)


def lrt_pvalue(ll_full: float, ll_reduced: float, df: int) -> float:
    return float(stats.chi2.sf(max(2.0 * (ll_full - ll_reduced), 0.0), df))


def ordered_logit(utility: object, tau: Beta):
    try:
        return models.ordered_logit(utility, CATEGORIES, tau)
    except TypeError:
        return models.ordered_logit(utility, 1.0, CATEGORIES, tau)


@contextmanager
def in_directory(path: Path):
    old = Path.cwd()
    path.mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def estimate(data: pd.DataFrame, loglike, model_name: str, out_dir: Path, *, html: bool) -> Fit:
    database = db.Database(model_name, data)
    last_error: Exception | None = None
    result = None
    with in_directory(out_dir):
        for algorithm in ("simple_bounds", "scipy"):
            try:
                bg = bio.BIOGEME(
                    database,
                    loglike,
                    parameters=Parameters(),
                    optimization_algorithm=algorithm,
                    generate_html=False,
                    generate_yaml=False,
                    save_iterations=False,
                )
                if hasattr(bg, "model_name"):
                    bg.model_name = model_name
                else:
                    bg.modelName = model_name
                result = bg.estimate()
                if html:
                    writer = getattr(result, "writeHtml", None) or getattr(result, "write_html", None)
                    if writer:
                        for old_html in out_dir.glob(f"{model_name}*.html"):
                            old_html.unlink()
                        writer()
                    else:
                        from biogeme.results_processing.html_output import (
                            generate_html_file,
                        )

                        generate_html_file(
                            result,
                            str(out_dir / f"{model_name}.html"),
                            overwrite=True,
                        )
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
    if result is None:
        raise RuntimeError(f"Biogeme failed for {model_name}") from last_error
    return Fit(result, get_parameters(result), [])


def build_single_loglike(predictors: Iterable[str], source: str):
    utility = 0
    for col in predictors:
        utility += Beta(beta_name(col), 0, None, None, 0) * Variable(col)
    tau_start = 1 if source == "NEISS" else -1
    tau = Beta(f"TAU_{source}", tau_start, None, None, 0)
    probabilities = ordered_logit(utility, tau)
    values = {k: log(probabilities[k]) for k in CATEGORIES}
    return models.loglogit(values, {k: 1 for k in CATEGORIES}, Variable("severity_level"))


def fit_single(
    data: pd.DataFrame,
    predictors: list[str],
    source: str,
    out_dir: Path,
    model_name: str,
    *,
    html: bool = False,
) -> Fit:
    cols = ["severity_level", *predictors]
    fit = estimate(data[cols].copy(), build_single_loglike(predictors, source), model_name, out_dir, html=html)
    fit.predictors = list(predictors)
    return fit


def fixed_sample(raw: pd.DataFrame, source: str, candidates: list[str]) -> pd.DataFrame:
    cols = ["severity_level", *candidates]
    out = raw.loc[raw["dataset_origin"] == source, cols].copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna().reset_index(drop=True)


def joint_parameter_names(
    neiss_predictors: list[str], cpsrms_predictors: list[str], unified: set[str]
) -> list[str]:
    names = [beta_name(c) if c in unified else beta_neiss(c) for c in neiss_predictors]
    names += [beta_cpsrms(c) for c in cpsrms_predictors if c not in unified]
    return names


def publication_table(
    fit: Fit,
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
    unified: set[str],
) -> pd.DataFrame:
    pcol = p_column(fit.parameters)
    scol = se_column(fit.parameters)
    rows: list[dict[str, object]] = []
    seen_unified: set[str] = set()
    for source, predictors in (("NEISS", neiss_predictors), ("CPSRMS", cpsrms_predictors)):
        for col in predictors:
            if col in unified and col in seen_unified:
                continue
            name = beta_name(col) if col in unified else (beta_neiss(col) if source == "NEISS" else beta_cpsrms(col))
            row = fit.parameters.loc[name]
            rows.append(
                {
                    "source": "Both" if col in unified else source,
                    "variable": col,
                    "label": LABELS.get(col, col),
                    "coefficient_type": "unified" if col in unified else "source-specific",
                    "parameter": name,
                    "beta": float(row["Value"]),
                    "robust_se": float(row[scol]),
                    "robust_p": float(row[pcol]),
                    "significant_5pct": float(row[pcol]) < ALPHA,
                }
            )
            if col in unified:
                seen_unified.add(col)
    if SCALE_PARAM in fit.parameters.index:
        scale = fit.parameters.loc[SCALE_PARAM]
        rows.append(
            {
                "source": "CPSRMS vs NEISS",
                "variable": "morikawa_scale_k",
                "label": "Morikawa scale k = exp(LOG_MORIKAWA_RATIO)",
                "coefficient_type": "estimated scale",
                "parameter": SCALE_PARAM,
                "beta": float(np.exp(scale["Value"])),
                "robust_se": float(scale[scol]),
                "robust_p": float(scale[pcol]),
                "significant_5pct": float(scale[pcol]) < ALPHA,
            }
        )
    return pd.DataFrame(rows)


def scale_summary(fit: Fit) -> dict[str, float]:
    if SCALE_PARAM not in fit.parameters.index:
        return {"log_k": 0.0, "k": 1.0, "wald_p": np.nan}
    row = fit.parameters.loc[SCALE_PARAM]
    return {
        "log_k": float(row["Value"]),
        "k": float(np.exp(row["Value"])),
        "wald_p": float(row[p_column(fit.parameters)]),
    }


def save_single_outputs(
    fit: Fit, source: str, out_dir: Path, *, variant: str = "selected"
) -> None:
    prefix = f"{source}_{variant}"
    fit.parameters.to_csv(out_dir / f"{prefix}_parameters.csv")
    pcol = p_column(fit.parameters)
    scol = se_column(fit.parameters)
    rows = []
    for col in fit.predictors:
        row = fit.parameters.loc[beta_name(col)]
        rows.append(
            {
                "variable": col,
                "label": LABELS.get(col, col),
                "beta": float(row["Value"]),
                "robust_se": float(row[scol]),
                "robust_p": float(row[pcol]),
                "significant_5pct": float(row[pcol]) < ALPHA,
            }
        )
    pd.DataFrame(rows).to_csv(out_dir / f"{prefix}_publication_table.csv", index=False)


def comparison_row(name: str, fit: Fit, parameter_names: list[str]) -> dict[str, object]:
    pcol = p_column(fit.parameters)
    pvals = [float(fit.parameters.loc[p, pcol]) for p in parameter_names if p in fit.parameters.index]
    variables = set()
    for parameter in parameter_names:
        variable = parameter.removeprefix("B_")
        for suffix in ("_NEISS", "_CPSRMS"):
            if variable.endswith(suffix):
                variable = variable[: -len(suffix)]
        variables.add(variable)
    scale_k = np.nan
    scale_p = np.nan
    if SCALE_PARAM in fit.parameters.index:
        scale_k = float(np.exp(fit.parameters.loc[SCALE_PARAM, "Value"]))
        scale_p = float(fit.parameters.loc[SCALE_PARAM, pcol])
    return {
        "model": name,
        "N": int(general_stat(fit.results, "Sample size")),
        "distinct_variables": len(variables),
        "predictor_parameters": len(pvals),
        "significant_predictor_parameters_5pct": sum(p < ALPHA for p in pvals),
        "percent_predictor_parameters_significant": 100.0 * sum(p < ALPHA for p in pvals) / len(pvals),
        "significant_predictor_parameters_10pct": sum(p < 0.10 for p in pvals),
        "morikawa_scale_k": scale_k,
        "morikawa_scale_wald_p": scale_p,
        "log_likelihood": fit.ll,
        "AIC": fit.aic,
        "BIC": fit.bic,
        "converged": converged(fit.results),
    }
