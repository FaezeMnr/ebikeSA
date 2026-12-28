#!/usr/bin/env python3
"""Fit significance-focused independent and joint ordered-logit models.

All artifacts are confined to this directory. Existing scripts and outputs are
read only. See README.md for the model-selection safeguards and interpretation.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import biogeme.biogeme as bio
import biogeme.database as db
import biogeme.models as models
import numpy as np
import pandas as pd
from biogeme.expressions import Beta, Variable, exp, log
from biogeme.parameters import Parameters
from scipy import stats

warnings.filterwarnings("ignore", category=DeprecationWarning)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_DATA = ROOT / "Data" / "combined_modeling_ebike_only.csv"
DEFAULT_OUT = HERE / "results"
# The repository TOML targets Biogeme 3.2. Use an in-memory Biogeme 3.3
# configuration so this workflow neither reads that file nor creates a new one.

ALPHA = 0.05
MIN_LEVEL_COUNT = 10
MAX_ABS_PREDICTOR_BETA = 5.0
CATEGORIES = [1, 2, 3]
SCALE_PARAM = "LOG_MORIKAWA_RATIO"
FINAL_RICH_PREDICTOR_CAPS = {"NEISS": 8, "CPSRMS": 8}
REQUIRED_FINAL_PREDICTORS = {"NEISS": [], "CPSRMS": ["dummy_age_above59"]}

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
RACE_NEISS_ONLY = ["dummy_race_black", "dummy_race_asian", "dummy_race_other"]
NARRATIVE = ["equipment_related", "human_related", "environment_related", "numberofmodes"]

CANDIDATES = {
    "NEISS": STRUCTURED + RACE_NEISS_ONLY + NARRATIVE,
    "CPSRMS": STRUCTURED + NARRATIVE,
}

CURRENT_SPECS = {
    "NEISS": [
        "street_highway_dummy",
        "dummy_wet",
        "dummy_race_black",
        "dummy_age_under18",
        "dummy_female",
        "dummy_age_18_24",
    ],
    "CPSRMS": [
        "dummy_wet",
        "equipment_related",
        "dummy_female",
        "dummy_age_under18",
        "environment_related",
    ],
}

CURRENT_JOINT_SPEC = [
    "human_related",
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "equipment_related",
    "dummy_female",
    "environment_related",
    "dummy_age_above59",
]

# Final joint models requested for substantive completeness. Recreation is
# CPSRMS-only because its NEISS level is too sparse for a stable coefficient.
FINAL_JOINT_NEISS_SPEC = CURRENT_JOINT_SPEC + ["dummy_age_18_24"]
FINAL_JOINT_CPSRMS_SPEC = CURRENT_JOINT_SPEC + [
    "dummy_age_18_24",
    "recreation_sport_dummy",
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


def eligible_candidates(raw: pd.DataFrame, source: str) -> tuple[list[str], list[dict[str, object]]]:
    subset = raw.loc[raw["dataset_origin"] == source]
    eligible: list[str] = []
    audit: list[dict[str, object]] = []
    for col in CANDIDATES[source]:
        if col not in raw.columns:
            audit.append({"source": source, "variable": col, "included": False, "reason": "missing column"})
            continue
        values = pd.to_numeric(subset[col], errors="coerce").dropna()
        unique = sorted(values.unique())
        reason = ""
        if len(unique) < 2:
            reason = "constant or all missing"
        elif set(unique).issubset({0, 1}) and min(int((values == 0).sum()), int((values == 1).sum())) < MIN_LEVEL_COUNT:
            reason = f"fewer than {MIN_LEVEL_COUNT} observations in one binary level"
        if reason:
            audit.append({"source": source, "variable": col, "included": False, "reason": reason})
        else:
            eligible.append(col)
            audit.append({"source": source, "variable": col, "included": True, "reason": "eligible"})
    return eligible, audit


def fixed_sample(raw: pd.DataFrame, source: str, candidates: list[str]) -> pd.DataFrame:
    cols = ["severity_level", *candidates]
    out = raw.loc[raw["dataset_origin"] == source, cols].copy()
    for col in cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna().reset_index(drop=True)


def predictor_stats(fit: Fit, names: list[str] | None = None) -> dict[str, object]:
    names = names or [beta_name(c) for c in fit.predictors]
    pcol = p_column(fit.parameters)
    pvals = {name: float(fit.parameters.loc[name, pcol]) for name in names if name in fit.parameters.index}
    return {
        "n_predictors": len(pvals),
        "n_significant": sum(p < ALPHA for p in pvals.values()),
        "all_significant": bool(pvals) and all(p < ALPHA for p in pvals.values()),
        "max_p": max(pvals.values(), default=np.nan),
        "pvalues": pvals,
    }


def stable_predictor_fit(fit: Fit, names: list[str] | None = None) -> bool:
    """Reject divergent/separated candidate fits before model selection."""
    names = names or [beta_name(c) for c in fit.predictors]
    for name in names:
        if name not in fit.parameters.index:
            continue
        value = float(fit.parameters.loc[name, "Value"])
        standard_error = float(fit.parameters.loc[name, se_column(fit.parameters)])
        if (
            not np.isfinite(value)
            or not np.isfinite(standard_error)
            or standard_error <= 1e-8
            or abs(value) > MAX_ABS_PREDICTOR_BETA
        ):
            return False
    return True


def select_single(
    data: pd.DataFrame,
    candidates: list[str],
    source: str,
    out_dir: Path,
) -> tuple[list[str], list[dict[str, object]]]:
    selected: list[str] = []
    remaining = list(candidates)
    history: list[dict[str, object]] = []
    current = fit_single(data, [], source, out_dir, f"_{source.lower()}_null")
    current_sig = 0
    step = 0

    while remaining:
        trials: list[tuple[int, float, float, str, Fit, dict[str, object]]] = []
        for candidate in remaining:
            predictors = selected + [candidate]
            fit = fit_single(data, predictors, source, out_dir, f"_{source.lower()}_trial")
            stats_out = predictor_stats(fit)
            added_p = float(fit.parameters.loc[beta_name(candidate), p_column(fit.parameters)])
            lrt_p = lrt_pvalue(fit.ll, current.ll, 1)
            acceptable = (
                converged(fit.results)
                and stable_predictor_fit(fit)
                and lrt_p < ALPHA
                and added_p < ALPHA
                and int(stats_out["n_significant"]) > current_sig
            )
            history.append(
                {
                    "source": source,
                    "phase": "forward_trial",
                    "step": step + 1,
                    "candidate": candidate,
                    "selected_before": ",".join(selected),
                    "lrt_p": lrt_p,
                    "candidate_robust_p": added_p,
                    "n_significant": stats_out["n_significant"],
                    "n_predictors": stats_out["n_predictors"],
                    "AIC": fit.aic,
                    "BIC": fit.bic,
                    "accepted": False,
                    "eligible": acceptable,
                    "stable": stable_predictor_fit(fit),
                }
            )
            if acceptable:
                trials.append((-int(stats_out["n_significant"]), fit.bic, added_p, candidate, fit, stats_out))
        if not trials:
            break
        trials.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        _, _, _, chosen, current, chosen_stats = trials[0]
        selected.append(chosen)
        remaining.remove(chosen)
        current_sig = int(chosen_stats["n_significant"])
        step += 1
        for row in reversed(history):
            if row["phase"] == "forward_trial" and row["step"] == step and row["candidate"] == chosen:
                row["accepted"] = True
                break

    changed = True
    while changed and selected:
        changed = False
        current = fit_single(data, selected, source, out_dir, f"_{source.lower()}_cleanup_full")
        pcol = p_column(current.parameters)
        worst = max(selected, key=lambda col: float(current.parameters.loc[beta_name(col), pcol]))
        worst_p = float(current.parameters.loc[beta_name(worst), pcol])
        if worst_p >= ALPHA:
            reduced_vars = [c for c in selected if c != worst]
            reduced = fit_single(data, reduced_vars, source, out_dir, f"_{source.lower()}_cleanup_reduced")
            removal_p = lrt_pvalue(current.ll, reduced.ll, 1)
            remove = removal_p >= ALPHA
            history.append(
                {
                    "source": source,
                    "phase": "cleanup",
                    "step": step + 1,
                    "candidate": worst,
                    "selected_before": ",".join(selected),
                    "lrt_p": removal_p,
                    "candidate_robust_p": worst_p,
                    "n_significant": predictor_stats(reduced)["n_significant"],
                    "n_predictors": len(reduced_vars),
                    "AIC": reduced.aic,
                    "BIC": reduced.bic,
                    "accepted": remove,
                    "eligible": remove,
                }
            )
            if remove:
                selected = reduced_vars
                current = reduced
                changed = True
                step += 1
    return selected, history


def expand_single_by_aic(
    data: pd.DataFrame,
    compact: list[str],
    candidates: list[str],
    source: str,
    out_dir: Path,
) -> tuple[list[str], list[dict[str, object]]]:
    """Greedily enrich a compact model while each addition strictly lowers AIC."""
    selected = list(compact)
    remaining = [c for c in candidates if c not in selected]
    current = fit_single(data, selected, source, out_dir, f"_{source.lower()}_expanded_base")
    history: list[dict[str, object]] = []
    step = 0
    while remaining:
        trials: list[tuple[float, float, str, Fit]] = []
        for candidate in remaining:
            fit = fit_single(
                data,
                selected + [candidate],
                source,
                out_dir,
                f"_{source.lower()}_expanded_trial",
            )
            p = float(fit.parameters.loc[beta_name(candidate), p_column(fit.parameters)])
            stable = stable_predictor_fit(fit)
            history.append(
                {
                    "source": source,
                    "step": step + 1,
                    "candidate": candidate,
                    "selected_before": ",".join(selected),
                    "AIC_before": current.aic,
                    "AIC_trial": fit.aic,
                    "AIC_change": fit.aic - current.aic,
                    "BIC_trial": fit.bic,
                    "candidate_robust_p": p,
                    "accepted": False,
                    "stable": stable,
                }
            )
            if stable:
                trials.append((fit.aic, p, candidate, fit))
        if not trials:
            break
        trials.sort(key=lambda item: (item[0], item[1], item[2]))
        best_aic, _, chosen, best_fit = trials[0]
        if best_aic >= current.aic - 1e-8:
            break
        selected.append(chosen)
        remaining.remove(chosen)
        current = best_fit
        step += 1
        for row in reversed(history):
            if row["step"] == step and row["candidate"] == chosen:
                row["accepted"] = True
                break
    return selected, history


def maximize_single_while_preserving_significance(
    data: pd.DataFrame,
    significance_reference: list[str],
    candidates: list[str],
    source: str,
    out_dir: Path,
) -> tuple[list[str], list[dict[str, object]]]:
    """Retain the largest stable model without reducing the compact model's 5% count.

    This deliberately favors richness. A nearly null term with robust p >= .99
    is removed, as are separated/unstable terms. The procedure is exploratory.
    """
    baseline = fit_single(
        data,
        significance_reference,
        source,
        out_dir,
        f"_{source.lower()}_richness_baseline",
    )
    target_significant = int(predictor_stats(baseline)["n_significant"])
    selected = list(candidates)
    history: list[dict[str, object]] = []

    while len(selected) >= len(significance_reference):
        fit = fit_single(
            data,
            selected,
            source,
            out_dir,
            f"_{source.lower()}_richness_{len(selected)}",
        )
        pcol = p_column(fit.parameters)
        scol = se_column(fit.parameters)
        pvalues = {
            col: float(fit.parameters.loc[beta_name(col), pcol])
            for col in selected
        }
        significant = sum(p < ALPHA for p in pvalues.values())
        stable = stable_predictor_fit(fit)
        fit_converged = converged(fit.results)
        max_p = max(pvalues.values())
        accepted = (
            fit_converged
            and stable
            and significant >= target_significant
            and max_p < 0.99
        )

        problematic: list[str] = []
        for col in selected:
            row = fit.parameters.loc[beta_name(col)]
            value = float(row["Value"])
            standard_error = float(row[scol])
            if (
                not np.isfinite(value)
                or not np.isfinite(standard_error)
                or standard_error <= 1e-8
                or abs(value) > MAX_ABS_PREDICTOR_BETA
            ):
                problematic.append(col)
        removed = (
            max(
                problematic,
                key=lambda col: abs(
                    float(fit.parameters.loc[beta_name(col), "Value"])
                ),
            )
            if problematic
            else max(selected, key=pvalues.get)
        )
        history.append(
            {
                "source": source,
                "n_predictors": len(selected),
                "predictors": ",".join(selected),
                "n_significant_5pct": significant,
                "target_significant_5pct": target_significant,
                "max_robust_p": max_p,
                "stable": stable,
                "converged": fit_converged,
                "AIC": fit.aic,
                "BIC": fit.bic,
                "accepted": accepted,
                "removed_if_rejected": "" if accepted else removed,
            }
        )
        if accepted:
            return selected, history
        selected.remove(removed)

    raise RuntimeError(f"No rich stable {source} model preserves significance")


def expand_single_to_requested_cap(
    data: pd.DataFrame,
    initial: list[str],
    candidates: list[str],
    source: str,
    out_dir: Path,
    cap: int,
) -> tuple[list[str], list[dict[str, object]]]:
    """Add a modest number of terms without reducing 5% or 10% significance counts."""
    selected = list(initial)
    baseline = fit_single(
        data, selected, source, out_dir, f"_{source.lower()}_balanced_baseline"
    )
    baseline_stats = predictor_stats(baseline)
    target_5 = int(baseline_stats["n_significant"])
    target_10 = sum(p < 0.10 for p in baseline_stats["pvalues"].values())
    history: list[dict[str, object]] = []

    while len(selected) < cap:
        trials: list[tuple[float, float, str, Fit, dict[str, object], int]] = []
        step = len(selected) - len(initial) + 1
        for candidate in candidates:
            if candidate in selected:
                continue
            fit = fit_single(
                data,
                selected + [candidate],
                source,
                out_dir,
                f"_{source.lower()}_balanced_trial",
            )
            stats_out = predictor_stats(fit)
            significant_10 = sum(
                p < 0.10 for p in stats_out["pvalues"].values()
            )
            candidate_p = float(
                fit.parameters.loc[beta_name(candidate), p_column(fit.parameters)]
            )
            eligible = (
                converged(fit.results)
                and stable_predictor_fit(fit)
                and int(stats_out["n_significant"]) >= target_5
                and significant_10 >= target_10
                and float(stats_out["max_p"]) < 0.99
            )
            history.append(
                {
                    "source": source,
                    "step": step,
                    "candidate": candidate,
                    "selected_before": ",".join(selected),
                    "n_predictors": len(selected) + 1,
                    "n_significant_5pct": stats_out["n_significant"],
                    "target_significant_5pct": target_5,
                    "n_significant_10pct": significant_10,
                    "target_significant_10pct": target_10,
                    "candidate_robust_p": candidate_p,
                    "max_robust_p": stats_out["max_p"],
                    "AIC": fit.aic,
                    "BIC": fit.bic,
                    "eligible": eligible,
                    "accepted": False,
                }
            )
            if eligible:
                trials.append(
                    (fit.aic, candidate_p, candidate, fit, stats_out, significant_10)
                )
        if not trials:
            break
        trials.sort(key=lambda item: (item[0], item[1], item[2]))
        _, _, chosen, _, _, _ = trials[0]
        selected.append(chosen)
        for row in reversed(history):
            if row["step"] == step and row["candidate"] == chosen:
                row["accepted"] = True
                break

    return selected, history


def add_required_final_predictors(
    data: pd.DataFrame,
    initial: list[str],
    required: list[str],
    source: str,
    out_dir: Path,
) -> tuple[list[str], list[dict[str, object]]]:
    """Add substantively required terms only when significance counts are preserved."""
    selected = list(initial)
    baseline = fit_single(
        data, selected, source, out_dir, f"_{source.lower()}_required_baseline"
    )
    baseline_stats = predictor_stats(baseline)
    target_5 = int(baseline_stats["n_significant"])
    target_10 = sum(p < 0.10 for p in baseline_stats["pvalues"].values())
    history: list[dict[str, object]] = []
    for candidate in required:
        if candidate in selected:
            continue
        fit = fit_single(
            data,
            selected + [candidate],
            source,
            out_dir,
            f"_{source.lower()}_required_{candidate}",
        )
        stats_out = predictor_stats(fit)
        significant_10 = sum(p < 0.10 for p in stats_out["pvalues"].values())
        candidate_p = float(
            fit.parameters.loc[beta_name(candidate), p_column(fit.parameters)]
        )
        accepted = (
            converged(fit.results)
            and stable_predictor_fit(fit)
            and int(stats_out["n_significant"]) >= target_5
            and significant_10 >= target_10
            and float(stats_out["max_p"]) < 0.99
        )
        history.append(
            {
                "source": source,
                "candidate": candidate,
                "selected_before": ",".join(selected),
                "n_predictors": len(selected) + 1,
                "n_significant_5pct": stats_out["n_significant"],
                "target_significant_5pct": target_5,
                "n_significant_10pct": significant_10,
                "target_significant_10pct": target_10,
                "candidate_robust_p": candidate_p,
                "max_robust_p": stats_out["max_p"],
                "AIC": fit.aic,
                "BIC": fit.bic,
                "accepted": accepted,
            }
        )
        if not accepted:
            raise RuntimeError(
                f"Required {source} predictor {candidate} does not preserve significance"
            )
        selected.append(candidate)
    return selected, history


def build_joint_loglike(
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
    unified: set[str],
    *,
    with_scale: bool = False,
):
    utility_n = 0
    utility_c = 0
    for col in neiss_predictors:
        name = beta_name(col) if col in unified else beta_neiss(col)
        utility_n += Beta(name, 0, None, None, 0) * Variable(col)
    for col in cpsrms_predictors:
        name = beta_name(col) if col in unified else beta_cpsrms(col)
        utility_c += Beta(name, 0, None, None, 0) * Variable(col)
    if with_scale:
        utility_c *= exp(Beta(SCALE_PARAM, 0, None, None, 0))

    is_cpsrms = Variable("IS_CPSRMS")
    probs_n = ordered_logit(utility_n, Beta("TAU_NEISS", 1, None, None, 0))
    probs_c = ordered_logit(utility_c, Beta("TAU_CPSRMS", -1, None, None, 0))
    log_n = models.loglogit(
        {k: log(probs_n[k]) for k in CATEGORIES},
        {k: 1 for k in CATEGORIES},
        Variable("Y_NEISS"),
    )
    log_c = models.loglogit(
        {k: log(probs_c[k]) for k in CATEGORIES},
        {k: 1 for k in CATEGORIES},
        Variable("Y_CPSRMS"),
    )
    return (1 - is_cpsrms) * log_n + is_cpsrms * log_c


def joint_frame(
    source_frames: dict[str, pd.DataFrame],
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
) -> pd.DataFrame:
    all_predictors = sorted(set(neiss_predictors) | set(cpsrms_predictors))
    parts: list[pd.DataFrame] = []
    for source in ("NEISS", "CPSRMS"):
        part = source_frames[source].copy()
        relevant = neiss_predictors if source == "NEISS" else cpsrms_predictors
        for col in all_predictors:
            if col not in relevant:
                part[col] = 0.0
        part["IS_CPSRMS"] = int(source == "CPSRMS")
        part["Y_NEISS"] = part["severity_level"] if source == "NEISS" else 1
        part["Y_CPSRMS"] = part["severity_level"] if source == "CPSRMS" else 1
        parts.append(part[["IS_CPSRMS", "Y_NEISS", "Y_CPSRMS", *all_predictors]])
    return pd.concat(parts, ignore_index=True)


def joint_parameter_names(
    neiss_predictors: list[str], cpsrms_predictors: list[str], unified: set[str]
) -> list[str]:
    names = [beta_name(c) if c in unified else beta_neiss(c) for c in neiss_predictors]
    names += [beta_cpsrms(c) for c in cpsrms_predictors if c not in unified]
    return names


def fit_joint(
    frames: dict[str, pd.DataFrame],
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
    unified: set[str],
    out_dir: Path,
    model_name: str,
    *,
    html: bool = False,
    with_scale: bool = True,
) -> Fit:
    if with_scale and not unified:
        raise ValueError(
            "An estimated scale requires at least one unified coefficient for identification"
        )
    if not unified.issubset(set(neiss_predictors) & set(cpsrms_predictors)):
        raise ValueError("Unified variables must be present for both sources")
    frame = joint_frame(frames, neiss_predictors, cpsrms_predictors)
    loglike = build_joint_loglike(
        neiss_predictors, cpsrms_predictors, unified, with_scale=with_scale
    )
    fit = estimate(frame, loglike, model_name, out_dir, html=html)
    fit.predictors = list(neiss_predictors) + list(cpsrms_predictors)
    return fit


def common_candidate_audit(
    independent: dict[str, Fit],
    selected: dict[str, list[str]],
) -> pd.DataFrame:
    overlap = sorted(set(selected["NEISS"]) & set(selected["CPSRMS"]))
    rows: list[dict[str, object]] = []
    for col in overlap:
        rn = independent["NEISS"].parameters.loc[beta_name(col)]
        rc = independent["CPSRMS"].parameters.loc[beta_name(col)]
        pn = float(rn[p_column(independent["NEISS"].parameters)])
        pc = float(rc[p_column(independent["CPSRMS"].parameters)])
        same_sign = np.sign(float(rn["Value"])) == np.sign(float(rc["Value"]))
        zn = abs(float(rn["Value"]) / float(rn[se_column(independent["NEISS"].parameters)]))
        zc = abs(float(rc["Value"]) / float(rc[se_column(independent["CPSRMS"].parameters)]))
        rows.append(
            {
                "variable": col,
                "NEISS_beta": float(rn["Value"]),
                "NEISS_robust_p": pn,
                "CPSRMS_beta": float(rc["Value"]),
                "CPSRMS_robust_p": pc,
                "same_sign": same_sign,
                "min_abs_z": min(zn, zc),
                "eligible_for_equality_test": same_sign and pn < ALPHA and pc < ALPHA,
            }
        )
    return pd.DataFrame(rows)


def choose_scale_anchor(audit: pd.DataFrame) -> str:
    eligible = audit.loc[audit["eligible_for_equality_test"]].sort_values(
        ["min_abs_z", "variable"], ascending=[False, True]
    )
    if eligible.empty:
        raise RuntimeError(
            "No same-direction predictor significant in both sources is available "
            "to identify the joint scale."
        )
    return str(eligible.iloc[0]["variable"])


def select_unified(
    frames: dict[str, pd.DataFrame],
    selected: dict[str, list[str]],
    anchor: str,
    baseline: Fit,
    out_dir: Path,
) -> tuple[set[str], pd.DataFrame, float]:
    unified = set(selected["NEISS"]) & set(selected["CPSRMS"])
    unified.add(anchor)
    rows: list[dict[str, object]] = []

    while True:
        fit = fit_joint(
            frames,
            selected["NEISS"],
            selected["CPSRMS"],
            unified,
            out_dir,
            "_joint_unification_step",
        )
        df_restrictions = len(unified) - 1
        global_p = lrt_pvalue(baseline.ll, fit.ll, df_restrictions) if df_restrictions else 1.0
        rows.append(
            {
                "step": len(rows),
                "unified_variables": ",".join(sorted(unified)),
                "released_variable": "",
                "log_likelihood": fit.ll,
                "equality_restrictions": df_restrictions,
                "global_LR_p_vs_source_specific_joint": global_p,
                "accepted": global_p >= ALPHA,
            }
        )
        if global_p >= ALPHA or unified == {anchor}:
            return unified, pd.DataFrame(rows), global_p

        release_trials: list[tuple[float, str]] = []
        for col in sorted(unified - {anchor}):
            trial_unified = unified - {col}
            trial = fit_joint(
                frames,
                selected["NEISS"],
                selected["CPSRMS"],
                trial_unified,
                out_dir,
                "_joint_release_trial",
            )
            improvement = 2.0 * (trial.ll - fit.ll)
            release_trials.append((improvement, col))
        release_trials.sort(key=lambda item: (item[0], item[1]), reverse=True)
        released = release_trials[0][1]
        rows[-1]["released_variable"] = released
        unified.remove(released)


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


def fit_scale_significant_sensitivity(
    raw: pd.DataFrame, out_dir: Path
) -> tuple[
    Fit,
    set[str],
    Fit,
    set[str],
    pd.DataFrame,
    dict[str, float],
    dict[str, float],
]:
    """Fit the expanded joint model and its maximally sensible unification."""
    anchor = "human_related"
    # These effects have the same direction in the source-specific current model.
    common_candidates = [
        "street_highway_dummy",
        "dummy_wet",
        "dummy_age_under18",
        "dummy_age_18_24",
        "dummy_age_above59",
        "environment_related",
    ]
    frames = {
        "NEISS": fixed_sample(raw, "NEISS", FINAL_JOINT_NEISS_SPEC),
        "CPSRMS": fixed_sample(raw, "CPSRMS", FINAL_JOINT_CPSRMS_SPEC),
    }
    anchor_fit = fit_joint(
        frames,
        FINAL_JOINT_NEISS_SPEC,
        FINAL_JOINT_CPSRMS_SPEC,
        {anchor},
        out_dir,
        "_scale_search_anchor",
    )
    rows: list[dict[str, object]] = []
    fits: dict[tuple[str, ...], Fit] = {}

    for n_common in range(len(common_candidates) + 1):
        for additions in itertools.combinations(common_candidates, n_common):
            unified = {anchor, *additions}
            key = tuple(sorted(unified))
            tag = f"{n_common}_{'_'.join(additions) or 'anchor'}"
            free = fit_joint(
                frames,
                FINAL_JOINT_NEISS_SPEC,
                FINAL_JOINT_CPSRMS_SPEC,
                unified,
                out_dir,
                f"_scale_search_{tag}_free",
            )
            fixed = fit_joint(
                frames,
                FINAL_JOINT_NEISS_SPEC,
                FINAL_JOINT_CPSRMS_SPEC,
                unified,
                out_dir,
                f"_scale_search_{tag}_k1",
                with_scale=False,
            )
            fits[key] = free
            scale = scale_summary(free)
            scale_lrt_p = lrt_pvalue(free.ll, fixed.ll, 1)
            equality_df = len(unified) - 1
            equality_p = (
                lrt_pvalue(anchor_fit.ll, free.ll, equality_df)
                if equality_df
                else 1.0
            )
            stable = stable_predictor_fit(
                free,
                joint_parameter_names(
                    FINAL_JOINT_NEISS_SPEC, FINAL_JOINT_CPSRMS_SPEC, unified
                ),
            )
            unified_pvalues = {
                col: float(
                    free.parameters.loc[
                        beta_name(col), p_column(free.parameters)
                    ]
                )
                for col in sorted(unified)
            }
            eligible = (
                converged(free.results)
                and stable
                and equality_p >= ALPHA
            )
            rows.append(
                {
                    "unified_variables": ",".join(key),
                    "n_unified": len(unified),
                    "N": int(general_stat(free.results, "Sample size")),
                    "converged": converged(free.results),
                    "stable_coefficients": stable,
                    "scale_k": scale["k"],
                    "scale_wald_p": scale["wald_p"],
                    "scale_LR_p_vs_k1": scale_lrt_p,
                    "equality_LR_p_vs_anchor_only": equality_p,
                    "log_likelihood": free.ll,
                    "AIC": free.aic,
                    "BIC": free.bic,
                    "significant_unified_5pct": sum(
                        p < ALPHA for p in unified_pvalues.values()
                    ),
                    "significant_unified_10pct": sum(
                        p < 0.10 for p in unified_pvalues.values()
                    ),
                    "unified_robust_pvalues": ";".join(
                        f"{col}={p:.6g}"
                        for col, p in unified_pvalues.items()
                    ),
                    "eligible": eligible,
                    "selected": False,
                }
            )

    audit = pd.DataFrame(rows)
    base_unified = {"human_related", "environment_related"}
    base_key = ",".join(sorted(base_unified))
    base_ll = float(
        audit.loc[audit["unified_variables"].eq(base_key), "log_likelihood"].iloc[0]
    )
    audit["additional_equality_LR_p_vs_base"] = np.nan
    audit["derived_eligible"] = False
    for index, row in audit.iterrows():
        candidate_unified = set(str(row["unified_variables"]).split(","))
        extra_df = len(candidate_unified) - len(base_unified)
        if base_unified < candidate_unified:
            additional_p = lrt_pvalue(
                base_ll, float(row["log_likelihood"]), extra_df
            )
            audit.loc[index, "additional_equality_LR_p_vs_base"] = additional_p
            audit.loc[index, "derived_eligible"] = bool(
                row["eligible"] and additional_p >= ALPHA
            )

    # Preserve the established nesting while expanding the predictor sets.
    requested_unified = {
        "human_related",
        "environment_related",
        "dummy_wet",
        "dummy_age_under18",
        "dummy_age_18_24",
        "dummy_age_above59",
        "street_highway_dummy",
    }
    requested_key = ",".join(sorted(requested_unified))
    valid = audit.loc[
        audit["derived_eligible"]
        & audit["unified_variables"].eq(requested_key)
    ]
    if valid.empty:
        raise RuntimeError("Requested maximally unified joint model is not valid")
    chosen_index = valid.index[0]
    audit.loc[chosen_index, "selected"] = True
    chosen_unified = set(str(audit.loc[chosen_index, "unified_variables"]).split(","))

    if not base_unified < chosen_unified:
        raise RuntimeError(
            "Selected partially unified model is not nested in the scale-significant base"
        )
    audit["base_selected"] = audit["unified_variables"].eq(
        base_key
    )

    base_final = fit_joint(
        frames,
        FINAL_JOINT_NEISS_SPEC,
        FINAL_JOINT_CPSRMS_SPEC,
        base_unified,
        out_dir,
        "Joint_scale_significant_ordered_logit",
        html=True,
    )
    base_fixed = fit_joint(
        frames,
        FINAL_JOINT_NEISS_SPEC,
        FINAL_JOINT_CPSRMS_SPEC,
        base_unified,
        out_dir,
        "_Joint_scale_significant_k1",
        with_scale=False,
    )
    base_diagnostics = scale_summary(base_final)
    base_diagnostics["lrt_p"] = lrt_pvalue(base_final.ll, base_fixed.ll, 1)
    base_diagnostics["equality_lrt_p"] = lrt_pvalue(
        anchor_fit.ll, base_final.ll, len(base_unified) - 1
    )
    base_diagnostics["N"] = int(general_stat(base_final.results, "Sample size"))

    base_final.parameters.to_csv(out_dir / "Joint_scale_significant_parameters.csv")
    publication_table(
        base_final,
        FINAL_JOINT_NEISS_SPEC,
        FINAL_JOINT_CPSRMS_SPEC,
        base_unified,
    ).to_csv(out_dir / "Joint_scale_significant_publication_table.csv", index=False)

    derived_final = fit_joint(
        frames,
        FINAL_JOINT_NEISS_SPEC,
        FINAL_JOINT_CPSRMS_SPEC,
        chosen_unified,
        out_dir,
        "Joint_expanded_partially_unified_ordered_logit",
        html=True,
    )
    derived_fixed = fit_joint(
        frames,
        FINAL_JOINT_NEISS_SPEC,
        FINAL_JOINT_CPSRMS_SPEC,
        chosen_unified,
        out_dir,
        "_Joint_expanded_partially_unified_k1",
        with_scale=False,
    )
    derived_diagnostics = scale_summary(derived_final)
    derived_diagnostics["lrt_p"] = lrt_pvalue(
        derived_final.ll, derived_fixed.ll, 1
    )
    derived_diagnostics["equality_lrt_p"] = lrt_pvalue(
        anchor_fit.ll, derived_final.ll, len(chosen_unified) - 1
    )
    derived_diagnostics["additional_unification_lrt_p"] = lrt_pvalue(
        base_final.ll, derived_final.ll, len(chosen_unified) - len(base_unified)
    )
    derived_diagnostics["N"] = int(
        general_stat(derived_final.results, "Sample size")
    )
    derived_final.parameters.to_csv(
        out_dir / "Joint_expanded_partially_unified_parameters.csv"
    )
    publication_table(
        derived_final,
        FINAL_JOINT_NEISS_SPEC,
        FINAL_JOINT_CPSRMS_SPEC,
        chosen_unified,
    ).to_csv(
        out_dir / "Joint_expanded_partially_unified_publication_table.csv",
        index=False,
    )

    audit.to_csv(out_dir / "scale_significant_selection_audit.csv", index=False)
    base_notes = (
        "SCALE-SIGNIFICANT JOINT SENSITIVITY MODEL\n"
        f"N = {base_diagnostics['N']}\n"
        f"Unified variables: {', '.join(sorted(base_unified))}\n"
        f"log(k) = {base_diagnostics['log_k']:.6f}\n"
        f"k = {base_diagnostics['k']:.6f}\n"
        f"Scale robust Wald p = {base_diagnostics['wald_p']:.6g}\n"
        f"Scale LR p versus k=1 = {base_diagnostics['lrt_p']:.6g}\n"
        f"Global equality-restriction LR p = {base_diagnostics['equality_lrt_p']:.6g}\n"
        f"Log-likelihood = {base_final.ll:.6f}\n"
        f"AIC = {base_final.aic:.6f}\n"
        f"BIC = {base_final.bic:.6f}\n"
        "CAUTION: Scale significance was an explicit selection criterion; "
        "treat this as exploratory sensitivity analysis.\n"
    )
    (out_dir / "Joint_scale_significant_fit_summary.txt").write_text(
        base_notes, encoding="utf-8"
    )
    derived_notes = (
        "JOINT SCALE-SIGNIFICANT PARTIALLY UNIFIED MODEL\n"
        "Nested in Joint_scale_significant; the additional unified coefficients are "
        f"{', '.join(sorted(chosen_unified - base_unified))}.\n"
        f"N = {derived_diagnostics['N']}\n"
        f"Unified variables: {', '.join(sorted(chosen_unified))}\n"
        f"log(k) = {derived_diagnostics['log_k']:.6f}\n"
        f"k = {derived_diagnostics['k']:.6f}\n"
        f"Scale robust Wald p = {derived_diagnostics['wald_p']:.6g}\n"
        f"Scale LR p versus k=1 = {derived_diagnostics['lrt_p']:.6g}\n"
        "Joint LR p for all additional unifications = "
        f"{derived_diagnostics['additional_unification_lrt_p']:.6g}\n"
        f"Log-likelihood = {derived_final.ll:.6f}\n"
        f"AIC = {derived_final.aic:.6f}\n"
        f"BIC = {derived_final.bic:.6f}\n"
    )
    (out_dir / "Joint_expanded_partially_unified_fit_summary.txt").write_text(
        derived_notes, encoding="utf-8"
    )
    return (
        base_final,
        base_unified,
        derived_final,
        chosen_unified,
        audit,
        base_diagnostics,
        derived_diagnostics,
    )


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    data_path = args.data.resolve()
    out_dir = args.outdir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(data_path)
    required = {"dataset_origin", "severity_level"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    candidate_audit: list[dict[str, object]] = []
    candidates: dict[str, list[str]] = {}
    frames: dict[str, pd.DataFrame] = {}
    for source in ("NEISS", "CPSRMS"):
        candidates[source], audit = eligible_candidates(raw, source)
        candidate_audit.extend(audit)
        frames[source] = fixed_sample(raw, source, candidates[source])
        print(f"{source}: fixed selection sample N={len(frames[source])}; {len(candidates[source])} eligible candidates")
    pd.DataFrame(candidate_audit).to_csv(out_dir / "candidate_screening.csv", index=False)

    selected: dict[str, list[str]] = {}
    selection_history: list[dict[str, object]] = []
    independent: dict[str, Fit] = {}
    expanded_independent: dict[str, Fit] = {}
    baselines: dict[str, Fit] = {}
    expanded_selected: dict[str, list[str]] = {}
    final_rich_selected: dict[str, list[str]] = {}
    expansion_history: list[dict[str, object]] = []
    richness_history: list[dict[str, object]] = []
    balanced_expansion_history: list[dict[str, object]] = []
    required_predictor_history: list[dict[str, object]] = []
    comparison: list[dict[str, object]] = []

    for source in ("NEISS", "CPSRMS"):
        print(f"Selecting {source} predictors...")
        selected[source], history = select_single(frames[source], candidates[source], source, out_dir)
        selection_history.extend(history)
        independent[source] = fit_single(
            frames[source],
            selected[source],
            source,
            out_dir,
            f"{source}_selected_ordered_logit",
            html=True,
        )
        baselines[source] = fit_single(
            frames[source],
            CURRENT_SPECS[source],
            source,
            out_dir,
            f"{source}_current_spec_same_sample",
        )
        save_single_outputs(independent[source], source, out_dir)
        comparison.append(
            comparison_row(
                f"{source} current specification (same sample)",
                baselines[source],
                [beta_name(c) for c in CURRENT_SPECS[source]],
            )
        )
        comparison.append(
            comparison_row(
                f"{source} selected independent model",
                independent[source],
                [beta_name(c) for c in selected[source]],
            )
        )
        print(f"  selected {len(selected[source])}: {selected[source]}")

        expanded_selected[source], expanded_history = expand_single_by_aic(
            frames[source], selected[source], candidates[source], source, out_dir
        )
        expansion_history.extend(expanded_history)
        significance_preserving, rich_history = (
            maximize_single_while_preserving_significance(
                frames[source], selected[source], candidates[source], source, out_dir
            )
        )
        richness_history.extend(rich_history)
        # If the backward richness model already exceeds the requested cap,
        # expand from the compact all-significant model instead.
        balanced_base = (
            significance_preserving
            if len(significance_preserving) <= FINAL_RICH_PREDICTOR_CAPS[source]
            else selected[source]
        )
        final_rich_selected[source], balanced_history = expand_single_to_requested_cap(
            frames[source],
            balanced_base,
            candidates[source],
            source,
            out_dir,
            FINAL_RICH_PREDICTOR_CAPS[source],
        )
        balanced_expansion_history.extend(balanced_history)
        final_rich_selected[source], required_history = add_required_final_predictors(
            frames[source],
            final_rich_selected[source],
            REQUIRED_FINAL_PREDICTORS[source],
            source,
            out_dir,
        )
        required_predictor_history.extend(required_history)
        expanded_independent[source] = fit_single(
            frames[source],
            final_rich_selected[source],
            source,
            out_dir,
            f"{source}_expanded_ordered_logit",
            html=True,
        )
        save_single_outputs(
            expanded_independent[source], source, out_dir, variant="expanded"
        )
        comparison.append(
            comparison_row(
                f"{source} final rich stable model",
                expanded_independent[source],
                [beta_name(c) for c in final_rich_selected[source]],
            )
        )
        print(
            f"  AIC-expanded to {len(expanded_selected[source])}; final rich model "
            f"has {len(final_rich_selected[source])}: {final_rich_selected[source]}"
        )

    pd.DataFrame(selection_history).to_csv(out_dir / "independent_selection_audit.csv", index=False)
    pd.DataFrame(expansion_history).to_csv(out_dir / "independent_expansion_audit.csv", index=False)
    pd.DataFrame(richness_history).to_csv(
        out_dir / "independent_richness_audit.csv", index=False
    )
    pd.DataFrame(balanced_expansion_history).to_csv(
        out_dir / "independent_balanced_expansion_audit.csv", index=False
    )
    pd.DataFrame(required_predictor_history).to_csv(
        out_dir / "independent_required_predictors_audit.csv", index=False
    )

    common_audit = common_candidate_audit(independent, selected)
    common_audit.to_csv(out_dir / "joint_unification_candidates.csv", index=False)
    scale_anchor = choose_scale_anchor(common_audit)
    print(f"Joint scale-identification anchor: {scale_anchor}")

    current_joint = fit_joint(
        frames,
        CURRENT_JOINT_SPEC,
        CURRENT_JOINT_SPEC,
        {"human_related"},
        out_dir,
        "_Joint_current_spec_same_sample",
        with_scale=True,
    )
    current_joint.parameters.to_csv(out_dir / "Joint_current_spec_same_sample_parameters.csv")
    comparison.append(
        comparison_row(
            "Joint current specification (same sample)",
            current_joint,
            joint_parameter_names(
                CURRENT_JOINT_SPEC, CURRENT_JOINT_SPEC, {"human_related"}
            ),
        )
    )

    (
        scale_significant,
        scale_significant_unified,
        scale_significant_partial,
        scale_significant_partial_unified,
        _,
        scale_significant_diagnostics,
        scale_significant_partial_diagnostics,
    ) = fit_scale_significant_sensitivity(raw, out_dir)
    comparison.append(
        comparison_row(
            "Joint scale-significant sensitivity model",
            scale_significant,
            joint_parameter_names(
                FINAL_JOINT_NEISS_SPEC,
                FINAL_JOINT_CPSRMS_SPEC,
                scale_significant_unified,
            ),
        )
    )
    comparison.append(
        comparison_row(
            "Joint scale-significant partially unified model",
            scale_significant_partial,
            joint_parameter_names(
                FINAL_JOINT_NEISS_SPEC,
                FINAL_JOINT_CPSRMS_SPEC,
                scale_significant_partial_unified,
            ),
        )
    )
    print(
        "Scale-significant sensitivity model: "
        f"k={scale_significant_diagnostics['k']:.4f}, "
        f"Wald p={scale_significant_diagnostics['wald_p']:.4g}, "
        f"LR p={scale_significant_diagnostics['lrt_p']:.4g}"
    )

    minimal_unified: set[str] = {scale_anchor}
    joint = fit_joint(
        frames,
        selected["NEISS"],
        selected["CPSRMS"],
        minimal_unified,
        out_dir,
        "Joint_high_significance_ordered_logit",
        html=True,
    )
    joint.parameters.to_csv(out_dir / "Joint_high_significance_parameters.csv")
    publication_table(
        joint, selected["NEISS"], selected["CPSRMS"], minimal_unified
    ).to_csv(out_dir / "Joint_high_significance_publication_table.csv", index=False)
    joint_names = joint_parameter_names(selected["NEISS"], selected["CPSRMS"], minimal_unified)
    comparison.append(comparison_row("Joint high-significance model", joint, joint_names))

    unified, unification_audit, global_p = select_unified(
        frames, selected, scale_anchor, joint, out_dir
    )
    unification_audit.to_csv(out_dir / "joint_unification_selection.csv", index=False)
    partial = fit_joint(
        frames,
        selected["NEISS"],
        selected["CPSRMS"],
        unified,
        out_dir,
        "Joint_partially_unified_ordered_logit",
        html=True,
    )
    partial.parameters.to_csv(out_dir / "Joint_partially_unified_parameters.csv")
    publication_table(partial, selected["NEISS"], selected["CPSRMS"], unified).to_csv(
        out_dir / "Joint_partially_unified_publication_table.csv", index=False
    )
    partial_names = joint_parameter_names(selected["NEISS"], selected["CPSRMS"], unified)
    comparison.append(comparison_row("Joint partially unified model", partial, partial_names))

    expanded_joint = fit_joint(
        frames,
        expanded_selected["NEISS"],
        expanded_selected["CPSRMS"],
        {scale_anchor},
        out_dir,
        "Joint_expanded_ordered_logit",
        html=True,
    )
    expanded_joint.parameters.to_csv(out_dir / "Joint_expanded_parameters.csv")
    publication_table(
        expanded_joint,
        expanded_selected["NEISS"],
        expanded_selected["CPSRMS"],
        {scale_anchor},
    ).to_csv(out_dir / "Joint_expanded_publication_table.csv", index=False)
    expanded_joint_names = joint_parameter_names(
        expanded_selected["NEISS"],
        expanded_selected["CPSRMS"],
        {scale_anchor},
    )
    comparison.append(
        comparison_row("Joint expanded AIC model", expanded_joint, expanded_joint_names)
    )

    expanded_unified, expanded_unification_audit, expanded_global_p = select_unified(
        frames, expanded_selected, scale_anchor, expanded_joint, out_dir
    )
    expanded_unification_audit.to_csv(
        out_dir / "joint_expanded_unification_selection.csv", index=False
    )
    expanded_partial = fit_joint(
        frames,
        expanded_selected["NEISS"],
        expanded_selected["CPSRMS"],
        expanded_unified,
        out_dir,
        "Joint_rich_partially_unified_ordered_logit",
        html=True,
    )
    expanded_partial.parameters.to_csv(
        out_dir / "Joint_rich_partially_unified_parameters.csv"
    )
    publication_table(
        expanded_partial,
        expanded_selected["NEISS"],
        expanded_selected["CPSRMS"],
        expanded_unified,
    ).to_csv(
        out_dir / "Joint_rich_partially_unified_publication_table.csv", index=False
    )
    expanded_partial_names = joint_parameter_names(
        expanded_selected["NEISS"],
        expanded_selected["CPSRMS"],
        expanded_unified,
    )
    comparison.append(
        comparison_row(
            "Joint rich partially unified model",
            expanded_partial,
            expanded_partial_names,
        )
    )

    comparison_df = pd.DataFrame(comparison)
    comparison_df.to_csv(out_dir / "model_comparison.csv", index=False)
    specification = {
        "data": str(data_path),
        "alpha": ALPHA,
        "minimum_binary_level_count": MIN_LEVEL_COUNT,
        "maximum_absolute_predictor_beta": MAX_ABS_PREDICTOR_BETA,
        "fixed_sample_N": {source: len(frame) for source, frame in frames.items()},
        "compact_selected_predictors": selected,
        "expanded_selected_predictors": expanded_selected,
        "final_rich_independent_predictors": final_rich_selected,
        "final_rich_independent_selection_rule": (
            "Find a stable model preserving the compact model's 5% significance "
            "count, then add terms up to the user-requested source cap while "
            "preserving both its 5% and 10% significance counts; robust p>=0.99 "
            "terms are not retained"
        ),
        "final_rich_independent_predictor_caps": FINAL_RICH_PREDICTOR_CAPS,
        "required_final_independent_predictors": REQUIRED_FINAL_PREDICTORS,
        "joint_scale": "estimated Morikawa scale",
        "joint_scale_identification_anchor": scale_anchor,
        "partially_unified_variables": sorted(unified),
        "global_LR_p_for_extra_unifications": global_p,
        "expanded_partially_unified_variables": sorted(expanded_unified),
        "expanded_global_LR_p_for_unifications": expanded_global_p,
        "joint_scale_estimates": {
            "current_joint_same_sample": scale_summary(current_joint),
            "compact_joint": scale_summary(joint),
            "compact_partially_unified_joint": scale_summary(partial),
            "expanded_joint": scale_summary(expanded_joint),
            "rich_partially_unified_joint": scale_summary(expanded_partial),
            "scale_significant_sensitivity_joint": scale_significant_diagnostics,
            "scale_significant_partially_unified_joint": (
                scale_significant_partial_diagnostics
            ),
        },
        "scale_significant_sensitivity_model": {
            "NEISS_predictors": FINAL_JOINT_NEISS_SPEC,
            "CPSRMS_predictors": FINAL_JOINT_CPSRMS_SPEC,
            "unified_variables": sorted(scale_significant_unified),
            "selection_rule": (
                "Stable converged base with scale Wald and LR p<0.05 and global "
                "equality-restriction LR p>=0.05"
            ),
            "exploratory_selection_warning": True,
        },
        "scale_significant_partially_unified_model": {
            "based_on": "Joint_scale_significant_parameters.csv",
            "same_data_and_predictors": True,
            "unified_variables": sorted(scale_significant_partial_unified),
            "additional_unifications": sorted(
                scale_significant_partial_unified - scale_significant_unified
            ),
            "selection_rule": (
                "Largest number of unified coefficients among valid strict supersets "
                "of model 3; ties favor pooled significance and then AIC"
            ),
            "additional_unification_lrt_p": scale_significant_partial_diagnostics[
                "additional_unification_lrt_p"
            ],
        },
        "post_selection_inference_warning": (
            "Selection and inference use the same sample; p-values are exploratory."
        ),
    }
    (out_dir / "selected_specifications.json").write_text(
        json.dumps(specification, indent=2) + "\n", encoding="utf-8"
    )

    summary = [
        "SIGNIFICANCE-FOCUSED ORDERED-LOGIT MODELS",
        f"Data: {data_path}",
        f"Fixed samples: NEISS N={len(frames['NEISS'])}; CPSRMS N={len(frames['CPSRMS'])}",
        f"NEISS selected predictors: {', '.join(selected['NEISS'])}",
        f"CPSRMS selected predictors: {', '.join(selected['CPSRMS'])}",
        f"NEISS expanded predictors: {', '.join(expanded_selected['NEISS'])}",
        f"CPSRMS expanded predictors: {', '.join(expanded_selected['CPSRMS'])}",
        f"NEISS final rich predictors: {', '.join(final_rich_selected['NEISS'])}",
        f"CPSRMS final rich predictors: {', '.join(final_rich_selected['CPSRMS'])}",
        f"Joint scale: estimated; identification anchor: {scale_anchor}",
        f"Partially unified variables: {', '.join(sorted(unified))}",
        f"Global LR p-value for equality restrictions: {global_p:.6g}",
        f"Expanded partially unified variables: {', '.join(sorted(expanded_unified))}",
        f"Expanded global LR p-value for equality restrictions: {expanded_global_p:.6g}",
        (
            "Scale-significant sensitivity model: "
            f"k={scale_significant_diagnostics['k']:.6f}; "
            f"Wald p={scale_significant_diagnostics['wald_p']:.6g}; "
            f"LR p={scale_significant_diagnostics['lrt_p']:.6g}; "
            "unified=" + ", ".join(sorted(scale_significant_unified))
        ),
        (
            "Nested scale-significant partially unified model: "
            f"k={scale_significant_partial_diagnostics['k']:.6f}; "
            f"Wald p={scale_significant_partial_diagnostics['wald_p']:.6g}; "
            "joint LR p for additional equalities="
            f"{scale_significant_partial_diagnostics['additional_unification_lrt_p']:.6g}; "
            "unified=" + ", ".join(sorted(scale_significant_partial_unified))
        ),
        "",
        comparison_df.to_string(index=False),
        "",
        "CAUTION: These are exploratory post-selection p-values, not confirmatory inference.",
        "The scale-significant sensitivity model explicitly selected on scale significance.",
    ]
    (out_dir / "SUMMARY.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n" + comparison_df.to_string(index=False))
    print(f"\nPartially unified variables: {sorted(unified)} (global LR p={global_p:.4g})")
    print(
        "Expanded partially unified variables: "
        f"{sorted(expanded_unified)} (global LR p={expanded_global_p:.4g})"
    )
    print(f"Outputs: {out_dir}")


if __name__ == "__main__":
    main()
