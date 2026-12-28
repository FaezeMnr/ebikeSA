#!/usr/bin/env python3

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import biogeme.biogeme as bio
import biogeme.database as db
import biogeme.models as models
import numpy as np
import pandas as pd
from biogeme.expressions import Beta, Variable, exp, log
from scipy import stats

warnings.filterwarnings("ignore", category=DeprecationWarning)

MODEL_NAME = "Joint_severity_final_ordered_logit"
SCALE_PARAM = "LOG_MORIKAWA_RATIO"
NEISS_CATS = [1, 2, 3]
CPSRMS_CATS = [1, 2, 3]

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

POOLED_COLS = frozenset({"human_related"})

VARIABLE_LABELS: dict[str, str] = {
    "human_related": "Human-related factor (pooled)",
    "street_highway_dummy": "Street/highway location",
    "dummy_wet": "Wet road (vs dry)",
    "dummy_age_under18": "Age under 18 (vs 25-44)",
    "equipment_related": "Equipment-related factor",
    "dummy_female": "Female (vs male)",
    "environment_related": "Environment-related factor",
    "dummy_age_above59": "Age 60+ (vs 25-44)",
}

REQUIRED_COLUMNS = ["dataset_origin", "severity_level", *PREDICTORS]


def beta_neiss(col: str) -> str:
    return f"B_{col.upper()}_NEISS"


def beta_cpsrms(col: str) -> str:
    return f"B_{col.upper()}_CPSRMS"


def beta_unified(col: str) -> str:
    return f"B_{col.upper()}"


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in PREDICTORS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["severity_level"] = pd.to_numeric(out["severity_level"], errors="coerce")
    out["IS_CPSRMS"] = (out["dataset_origin"] == "CPSRMS").astype(int)
    out["Y_NEISS"] = np.where(out["IS_CPSRMS"] == 0, out["severity_level"], 1)
    out["Y_CPSRMS"] = np.where(out["IS_CPSRMS"] == 1, out["severity_level"], 1)
    cols = ["severity_level", "IS_CPSRMS", "Y_NEISS", "Y_CPSRMS", *PREDICTORS]
    return out[cols].dropna().copy()


def build_utilities() -> tuple[object, object]:
    uh = up = 0
    for col in PREDICTORS:
        x = Variable(col)
        if col in POOLED_COLS:
            b = Beta(beta_unified(col), 0, None, None, 0)
            uh = uh + b * x
            up = up + b * x
        else:
            uh = uh + Beta(beta_neiss(col), 0, None, None, 0) * x
            up = up + Beta(beta_cpsrms(col), 0, None, None, 0) * x
    return uh, up


def ordered_logit(utility: object, categories: list[int], tau: Beta, *, scale: object = 1.0):
    try:
        if scale != 1.0:
            return models.ordered_logit(utility / scale, categories, tau)
        return models.ordered_logit(utility, categories, tau)
    except TypeError:
        return models.ordered_logit(utility, scale, categories, tau)


def build_loglike(*, with_scale: bool = True):
    is_cpsrms = Variable("IS_CPSRMS")
    utility_h, utility_p = build_utilities()

    if with_scale:
        log_k = Beta(SCALE_PARAM, 0, None, None, 0)
        utility_p = utility_p * exp(log_k)

    tau_h = Beta("TAU_H", 1, None, None, 0)
    probs_h = ordered_logit(utility_h, NEISS_CATS, tau_h)
    log_ph = models.loglogit(
        {k: log(probs_h[k]) for k in NEISS_CATS},
        {k: 1 for k in NEISS_CATS},
        Variable("Y_NEISS"),
    )

    tau_p = Beta("TAU_P", -1, None, None, 0)
    probs_p = ordered_logit(utility_p, CPSRMS_CATS, tau_p)
    log_pp = models.loglogit(
        {k: log(probs_p[k]) for k in CPSRMS_CATS},
        {k: 1 for k in CPSRMS_CATS},
        Variable("Y_CPSRMS"),
    )

    return (1 - is_cpsrms) * log_ph + is_cpsrms * log_pp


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


def lrt_pvalue(ll_full: float, ll_reduced: float, df: int = 1) -> float:
    stat = max(2.0 * (ll_full - ll_reduced), 0.0)
    return float(1.0 - stats.chi2.cdf(stat, df))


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
    *,
    with_scale: bool = True,
    save_html: bool = False,
    out_dir: Path,
) -> tuple[object, pd.DataFrame]:
    database = db.Database(model_name, data)
    loglike = build_loglike(with_scale=with_scale)
    algorithms = ["simple_bounds"] if model_name.startswith("_") else ["simple_bounds", "scipy"]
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


def print_specification(data_path: Path) -> None:
    print("=" * 72)
    print("JOINT ORDERED LOGIT — FINAL SPECIFICATION")
    print("=" * 72)
    print("\nPredictors:")
    for i, col in enumerate(PREDICTORS, 1):
        if col in POOLED_COLS:
            betas = beta_unified(col)
            pool = " [POOLED]"
        else:
            betas = f"{beta_neiss(col)}, {beta_cpsrms(col)}"
            pool = " [separate β per source]"
        print(f"  {i}. {col:<28} {VARIABLE_LABELS[col]}")
        print(f"     Parameters: {betas}{pool}")
    print("\nMorikawa scale: LOG_MORIKAWA_RATIO (estimated, uncapped)")
    print(f"Pooled variables: {sorted(POOLED_COLS)}")
    print(f"\nData file: {data_path}")


def print_coefficients(est: pd.DataFrame) -> None:
    pcol = p_col(est)
    scol = se_col(est)
    print("\n" + "=" * 88)
    print("ESTIMATED COEFFICIENTS")
    print("=" * 88)
    print(
        f"{'Variable':<36} {'Beta_NEISS':>11} {'p_NEISS':>10} "
        f"{'Beta_CPSRMS':>12} {'p_CPSRMS':>10}"
    )
    print("-" * 88)
    for col in PREDICTORS:
        label = VARIABLE_LABELS[col][:36]
        if col in POOLED_COLS:
            b = beta_unified(col)
            v = float(est.loc[b, "Value"])
            p = float(est.loc[b, pcol])
            print(f"{label:<36} {v:11.4f} {p:10.4g} {'(pooled)':>12} {'':>10}")
        else:
            bn, bc = beta_neiss(col), beta_cpsrms(col)
            vn = float(est.loc[bn, "Value"])
            vc = float(est.loc[bc, "Value"])
            pn = float(est.loc[bn, pcol])
            pc = float(est.loc[bc, pcol])
            print(f"{label:<36} {vn:11.4f} {pn:10.4g} {vc:12.4f} {pc:10.4g}")
    print("-" * 88)
    if SCALE_PARAM in est.index:
        r = est.loc[SCALE_PARAM]
        log_k = float(r["Value"])
        k = float(np.exp(log_k))
        p = float(r[pcol])
        print(
            f"Morikawa scale: log(k) = {log_k:.4f}, k = {k:.4f}, Wald p = {p:.4g}  "
            "(hospital σ fixed at 1)"
        )
    print("\nThresholds:")
    for name, row in est.iterrows():
        if str(name).startswith("TAU"):
            print(
                f"  {name:<40} {float(row['Value']):9.4f} "
                f"{float(row[scol]):9.4f} {float(row[pcol]):10.4g} {sig_stars(float(row[pcol])):>4}"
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
    out_dir: Path,
    results,
    est: pd.DataFrame,
    *,
    log_k: float,
    k: float,
    p_wald: float,
    p_lrt: float,
) -> None:
    pcol = p_col(est)
    n_sig = int((est[pcol] < 0.05).sum())
    conv = "converged" if has_converged(results) else "not converged"
    body = (
        f"Model: {MODEL_NAME}\n"
        f"N = {int(general_stat(results, 'Sample size'))}\n"
        f"Parameters = {int(general_stat(results, 'Number of estimated parameters'))}\n"
        f"Significant at 5% = {n_sig} / {len(est)}\n"
        f"Log-likelihood = {general_stat(results, 'Final log likelihood'):.6f}\n"
        f"AIC = {general_stat(results, 'Akaike Information Criterion'):.6f}\n"
        f"BIC = {general_stat(results, 'Bayesian Information Criterion'):.6f}\n"
        f"Optimization: {conv}\n"
        f"\nJoint ordered logit — final specification.\n"
        f"human_related pooled; other predictors have separate β per source.\n"
        f"Morikawa k = {k:.4f} (log k = {log_k:.3f}; Wald p = {p_wald:.4g}; LRT p = {p_lrt:.4g}).\n"
        f"Predictors: {', '.join(PREDICTORS)}.\n"
    )
    (out_dir / f"{MODEL_NAME}_fit_summary.txt").write_text(body, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit joint NEISS/CPSRMS ordered logit severity model (Biogeme)."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("combined_modeling.csv"),
        help="Path to combined_modeling.csv (default: ./combined_modeling.csv)",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("results"),
        help="Directory for HTML/CSV outputs (default: ./results)",
    )
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(
            f"Data file not found: {args.data}\n"
            "Place combined_modeling.csv in the working directory or pass --data /path/to/file.csv"
        )

    print_specification(args.data)
    raw = pd.read_csv(args.data)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    print(f"\nLoaded {args.data}  ({raw.shape[0]} rows, {raw.shape[1]} columns)")
    model_df = prepare_data(raw)
    print(f"Estimation sample (complete cases): N = {len(model_df)}")

    args.outdir.mkdir(parents=True, exist_ok=True)

    results, est = estimate(
        model_df, MODEL_NAME, with_scale=True, save_html=True, out_dir=args.outdir
    )
    results_no, _ = estimate(
        model_df, f"_{MODEL_NAME}_nosig", with_scale=False, save_html=False, out_dir=args.outdir
    )

    ll = general_stat(results, "Final log likelihood")
    ll0 = general_stat(results_no, "Final log likelihood")
    n = int(general_stat(results, "Sample size"))
    aic = general_stat(results, "Akaike Information Criterion")

    log_k = float(est.loc[SCALE_PARAM, "Value"]) if SCALE_PARAM in est.index else 0.0
    k = float(np.exp(log_k))
    pcol = p_col(est)
    p_wald = float(est.loc[SCALE_PARAM, pcol]) if SCALE_PARAM in est.index else 1.0
    p_lrt = lrt_pvalue(ll, ll0, df=1)

    est.to_csv(args.outdir / f"{MODEL_NAME}_parameters.csv")

    save_fit_summary(
        args.outdir, results, est, log_k=log_k, k=k, p_wald=p_wald, p_lrt=p_lrt
    )

    print(f"\n--- Fit summary ---")
    print(f"N = {n}")
    print(f"Log-likelihood = {ll:.4f}")
    print(f"AIC = {aic:.4f}")
    print(f"Morikawa: log k = {log_k:.4f}, k = {k:.4f}, Wald p = {p_wald:.4g}, LRT p = {p_lrt:.4g}")

    print_coefficients(est)
    print_all_parameters(est)

    print(f"\nSaved outputs to: {args.outdir.resolve()}/")
    print(f"  {MODEL_NAME}.html")
    print(f"  {MODEL_NAME}_parameters.csv")
    print(f"  {MODEL_NAME}_fit_summary.txt")


if __name__ == "__main__":
    main()
