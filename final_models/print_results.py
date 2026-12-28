"""Console output helpers for final severity models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from biogeme_ordered_models import PARAM_LABELS, SCALE_PARAM, beta_name, sig_stars


def _pcol(est: pd.DataFrame) -> str:
    return "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]


def print_single_coefficients(est: pd.DataFrame, predictors: list[str]) -> None:
    """Print beta, robust SE, and p-value for each predictor and threshold."""
    pcol = _pcol(est)
    print("\n" + "=" * 72)
    print("ESTIMATED COEFFICIENTS (ordered logit)")
    print("=" * 72)
    print(f"{'Variable':<42} {'Beta':>9} {'Rob.SE':>9} {'p-value':>10} {'Sig':>4}")
    print("-" * 72)
    for col in predictors:
        bname = beta_name(col)
        if bname not in est.index:
            continue
        r = est.loc[bname]
        label = PARAM_LABELS.get(bname, col)
        p = float(r[pcol])
        print(
            f"{label:<42} {float(r['Value']):9.4f} {float(r['Rob. Std err']):9.4f} "
            f"{p:10.4g} {sig_stars(p):>4}"
        )
    print("-" * 72)
    print("Thresholds:")
    for idx in est.index:
        if str(idx).startswith("TAU"):
            r = est.loc[idx]
            p = float(r[pcol])
            print(
                f"  {idx:<40} {float(r['Value']):9.4f} {float(r['Rob. Std err']):9.4f} "
                f"{p:10.4g} {sig_stars(p):>4}"
            )


def print_joint_coefficients(est: pd.DataFrame, predictors: list[str], spec) -> None:
    """Print separate NEISS / CPSRMS betas, Morikawa scale, and thresholds."""
    pcol = _pcol(est)
    print("\n" + "=" * 88)
    print("ESTIMATED COEFFICIENTS (joint ordered logit, separate beta per source)")
    print("=" * 88)
    print(
        f"{'Variable':<36} {'Beta_NEISS':>11} {'p_NEISS':>10} "
        f"{'Beta_CPSRMS':>12} {'p_CPSRMS':>10}"
    )
    print("-" * 88)
    for col in predictors:
        bn = spec.beta_neiss(col)
        bc = spec.beta_cpsrms(col)
        label = PARAM_LABELS.get(bn, col)[:36]
        vn = float(est.loc[bn, "Value"]) if bn in est.index else float("nan")
        vc = float(est.loc[bc, "Value"]) if bc in est.index else float("nan")
        pn = float(est.loc[bn, pcol]) if bn in est.index else float("nan")
        pc = float(est.loc[bc, pcol]) if bc in est.index else float("nan")
        print(f"{label:<36} {vn:11.4f} {pn:10.4g} {vc:12.4f} {pc:10.4g}")
    print("-" * 88)
    if SCALE_PARAM in est.index:
        r = est.loc[SCALE_PARAM]
        log_k = float(r["Value"])
        k = float(np.exp(log_k))
        se = float(r.get("Rob. Std err", np.nan))
        is_fixed = se == 0.0 or pd.isna(float(r[pcol]))
        if is_fixed:
            print(
                "Morikawa scale (police): log(k) = 0.0000, k = 1.0000 (fixed; normalized)  "
                "(hospital σ fixed at 1)"
            )
        else:
            p = float(r[pcol])
            bound = float(r.get("Active bound", 0))
            bound_note = "  [ON UPPER BOUND]" if bound == 1.0 else ""
            print(
                f"Morikawa scale (police): log(k) = {log_k:.4f}, k = {k:.4f}, "
                f"Wald p = {p:.4g}{bound_note}  (hospital σ fixed at 1)"
            )
    else:
        print(
            "Morikawa scale (police): log(k) = 0.0000, k = 1.0000 (fixed; normalized)  "
            "(hospital σ fixed at 1)"
        )
    print("\nThresholds:")
    for idx in est.index:
        if str(idx).startswith("TAU"):
            r = est.loc[idx]
            p = float(r[pcol])
            print(
                f"  {idx:<40} {float(r['Value']):9.4f} {float(r['Rob. Std err']):9.4f} "
                f"{p:10.4g} {sig_stars(p):>4}"
            )
