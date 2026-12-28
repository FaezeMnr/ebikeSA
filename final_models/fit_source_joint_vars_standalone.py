#!/usr/bin/env python3
"""Source-specific ordered logit using the joint-model predictor set."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import biogeme.biogeme as bio
import biogeme.database as db
import biogeme.models as models
import pandas as pd
from biogeme.expressions import Beta, Variable, log

warnings.filterwarnings("ignore", category=DeprecationWarning)

CATEGORIES = [1, 2, 3]

PREDICTORS: list[str] = [
    "human_related",
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "equipment_related",
    "dummy_female",
    "environment_related",
    "dummy_age_above59",
]

VARIABLE_LABELS: dict[str, str] = {
    "human_related": "Human-related factor",
    "street_highway_dummy": "Street/highway location",
    "dummy_wet": "Wet road (vs dry)",
    "dummy_age_under18": "Age under 18 (vs 25-44)",
    "equipment_related": "Equipment-related factor",
    "dummy_female": "Female (vs male)",
    "environment_related": "Environment-related factor",
    "dummy_age_above59": "Age 60+ (vs 25-44)",
}

REQUIRED_COLUMNS = ["dataset_origin", "severity_level", *PREDICTORS]


def beta_name(col: str) -> str:
    return f"B_{col.upper()}"


def prepare_data(df: pd.DataFrame, source: str) -> pd.DataFrame:
    out = df.loc[df["dataset_origin"] == source].copy()
    for col in PREDICTORS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["severity_level"] = pd.to_numeric(out["severity_level"], errors="coerce")
    cols = ["severity_level", *PREDICTORS]
    return out[cols].dropna().copy()


def ordered_logit(utility: object, categories: list[int], tau: Beta):
    try:
        return models.ordered_logit(utility, categories, tau)
    except TypeError:
        return models.ordered_logit(utility, 1.0, categories, tau)


def build_loglike(tau_name: str, tau_start: float):
    utility = 0
    for col in PREDICTORS:
        utility = utility + Beta(beta_name(col), 0, None, None, 0) * Variable(col)
    tau = Beta(tau_name, tau_start, None, None, 0)
    probs = ordered_logit(utility, CATEGORIES, tau)
    v = {k: log(probs[k]) for k in CATEGORIES}
    return models.loglogit(v, {k: 1 for k in CATEGORIES}, Variable("severity_level"))


def general_stat(results, key: str) -> float:
    attr_map = {
        "Final log likelihood": "final_log_likelihood",
        "Sample size": "sample_size",
        "Akaike Information Criterion": "akaike_information_criterion",
        "Bayesian Information Criterion": "bayesian_information_criterion",
        "Number of estimated parameters": "number_of_parameters",
    }
    attr = attr_map.get(key)
    if attr is not None and hasattr(results, attr):
        return float(getattr(results, attr))
    getter = getattr(results, "getGeneralStatistics", None) or getattr(
        results, "get_general_statistics", None
    )
    if getter is None:
        raise AttributeError(f"Cannot read statistic '{key}' from Biogeme results")
    val = getter()[key]
    return float(val.value if hasattr(val, "value") else val)


def get_estimated_parameters(results) -> pd.DataFrame:
    if hasattr(results, "getEstimatedParameters"):
        est = results.getEstimatedParameters()
    elif hasattr(results, "get_estimated_parameters"):
        est = results.get_estimated_parameters()
    else:
        raise AttributeError("Cannot extract estimated parameters from Biogeme results")
    if "Name" in est.columns:
        est = est.set_index("Name")
    return est


def find_col(est: pd.DataFrame, *needles: str) -> str:
    lowered = {c: str(c).lower() for c in est.columns}
    for needle in needles:
        for col, low in lowered.items():
            if needle in low:
                return col
    return est.columns[-1]


def p_col(est: pd.DataFrame) -> str:
    return find_col(est, "p-value", "p_value")


def se_col(est: pd.DataFrame) -> str:
    return find_col(est, "std err", "std_err")


def has_converged(results) -> bool:
    flag = results.algorithm_has_converged
    return bool(flag() if callable(flag) else flag)


def estimate(
    data: pd.DataFrame,
    model_name: str,
    tau_name: str,
    tau_start: float,
    *,
    save_html: bool = False,
    out_dir: Path,
) -> tuple[object, pd.DataFrame]:
    database = db.Database(model_name, data)
    loglike = build_loglike(tau_name, tau_start)
    algorithms = ["simple_bounds", "scipy"]
    last_exc: Exception | None = None
    results = None
    html_name: str | None = None

    for algo in algorithms:
        try:
            bg = bio.BIOGEME(
                database,
                loglike,
                generate_html=save_html,
                optimization_algorithm=algo,
            )
            if hasattr(bg, "model_name"):
                bg.model_name = model_name
            else:
                bg.modelName = model_name
            results = bg.estimate()
            html_name = getattr(bg, "html_filename", None)
            break
        except Exception as exc:
            last_exc = exc

    if results is None:
        raise RuntimeError(f"Biogeme estimation failed for {model_name}") from last_exc

    est = get_estimated_parameters(results)
    if save_html:
        if hasattr(results, "writeHtml"):
            results.writeHtml()
        html_src = Path(html_name) if html_name else Path.cwd() / f"{model_name}.html"
        if not html_src.is_file():
            html_src = Path.cwd() / f"{model_name}.html"
        if html_src.is_file():
            out_dir.mkdir(parents=True, exist_ok=True)
            html_src.replace(out_dir / f"{model_name}.html")
    return results, est


def sig_stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.1:
        return "*"
    return ""


def print_specification(data_path: Path, source: str) -> None:
    print("=" * 72)
    print(f"{source} ORDERED LOGIT — JOINT PREDICTOR SET")
    print("=" * 72)
    print("\nPredictors (same 8 as the joint model):")
    for i, col in enumerate(PREDICTORS, 1):
        print(f"  {i}. {col:<28} {VARIABLE_LABELS[col]}")
        print(f"     Parameter: {beta_name(col)}")
    print(f"\nData file: {data_path}")
    print(f"Source filter: dataset_origin == '{source}'")


def print_coefficients(est: pd.DataFrame) -> None:
    pcol = p_col(est)
    scol = se_col(est)
    print("\n" + "=" * 72)
    print("ESTIMATED COEFFICIENTS")
    print("=" * 72)
    print(f"{'Variable':<42} {'Beta':>9} {'Rob.SE':>9} {'p-value':>10} {'Sig':>4}")
    print("-" * 72)
    for col in PREDICTORS:
        bname = beta_name(col)
        if bname not in est.index:
            continue
        r = est.loc[bname]
        p = float(r[pcol])
        print(
            f"{VARIABLE_LABELS[col]:<42} {float(r['Value']):9.4f} "
            f"{float(r[scol]):9.4f} {p:10.4g} {sig_stars(p):>4}"
        )
    print("-" * 72)
    print("Thresholds:")
    for name, row in est.iterrows():
        if str(name).startswith("TAU"):
            p = float(row[pcol])
            print(
                f"  {name:<40} {float(row['Value']):9.4f} "
                f"{float(row[scol]):9.4f} {p:10.4g} {sig_stars(p):>4}"
            )


def print_all_parameters(est: pd.DataFrame) -> None:
    pcol = p_col(est)
    scol = se_col(est)
    print("\n" + "=" * 80)
    print("ALL ESTIMATED PARAMETERS (Biogeme output)")
    print("=" * 80)
    print(f"{'Parameter':<40} {'Beta':>10} {'Rob.SE':>10} {'p-value':>12}")
    print("-" * 80)
    for name, row in est.iterrows():
        print(
            f"{name:<40} {float(row['Value']):10.4f} "
            f"{float(row[scol]):10.4f} {float(row[pcol]):12.4g}"
        )


def save_fit_summary(
    out_dir: Path, results, est: pd.DataFrame, *, model_name: str, source: str
) -> None:
    pcol = p_col(est)
    n_sig = int((est[pcol] < 0.05).sum())
    conv = "converged" if has_converged(results) else "not converged"
    body = (
        f"Model: {model_name}\n"
        f"N = {int(general_stat(results, 'Sample size'))}\n"
        f"Parameters = {int(general_stat(results, 'Number of estimated parameters'))}\n"
        f"Significant at 5% = {n_sig} / {len(est)}\n"
        f"Log-likelihood = {general_stat(results, 'Final log likelihood'):.6f}\n"
        f"AIC = {general_stat(results, 'Akaike Information Criterion'):.6f}\n"
        f"BIC = {general_stat(results, 'Bayesian Information Criterion'):.6f}\n"
        f"Optimization: {conv}\n"
        f"\n{source}-only ordered logit using the joint-model predictor set.\n"
        f"Predictors: {', '.join(PREDICTORS)}.\n"
        "Reference: age 25-44, male, dry, not street/highway, no narrative factor flags.\n"
    )
    (out_dir / f"{model_name}_fit_summary.txt").write_text(body, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit source-specific ordered logit with joint-model predictors."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("combined_modeling.csv"),
        help="Path to modeling CSV",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("results"),
        help="Directory for HTML/CSV outputs",
    )
    parser.add_argument(
        "--source",
        choices=["NEISS", "CPSRMS"],
        required=True,
        help="Which dataset to estimate",
    )
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(f"Data file not found: {args.data}")

    model_name = f"{args.source}_severity_joint_vars_ordered_logit"
    tau_name = f"TAU_{args.source}"
    tau_start = 1.0 if args.source == "NEISS" else -1.0

    print_specification(args.data, args.source)
    raw = pd.read_csv(args.data)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    print(f"\nLoaded {args.data}  ({raw.shape[0]} rows, {raw.shape[1]} columns)")
    model_df = prepare_data(raw, args.source)
    print(f"Estimation sample (complete cases): N = {len(model_df)}")
    print("Outcome counts:", model_df["severity_level"].value_counts().sort_index().to_dict())
    print("Predictor means:")
    for col in PREDICTORS:
        print(f"  {col:<28} {model_df[col].mean():.4f}  (n=1: {int(model_df[col].sum())})")

    args.outdir.mkdir(parents=True, exist_ok=True)

    results, est = estimate(
        model_df,
        model_name,
        tau_name,
        tau_start,
        save_html=True,
        out_dir=args.outdir,
    )

    ll = general_stat(results, "Final log likelihood")
    n = int(general_stat(results, "Sample size"))
    aic = general_stat(results, "Akaike Information Criterion")
    bic = general_stat(results, "Bayesian Information Criterion")

    est.to_csv(args.outdir / f"{model_name}_parameters.csv")
    save_fit_summary(args.outdir, results, est, model_name=model_name, source=args.source)

    print("\n--- Fit summary ---")
    print(f"N = {n}")
    print(f"Log-likelihood = {ll:.4f}")
    print(f"AIC = {aic:.4f}")
    print(f"BIC = {bic:.4f}")

    print_coefficients(est)
    print_all_parameters(est)

    print(f"\nSaved outputs to: {args.outdir.resolve()}/")
    print(f"  {model_name}.html")
    print(f"  {model_name}_parameters.csv")
    print(f"  {model_name}_fit_summary.txt")


if __name__ == "__main__":
    main()
