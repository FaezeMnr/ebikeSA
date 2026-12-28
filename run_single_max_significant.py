#!/usr/bin/env python3
"""
Maximize significant predictors (single-source ordered logit).

For each source (NEISS, CPSRMS) run:
  Stage 1: structured-only candidate pool
  Stage 2: structured + narrative/LLM candidate pool

Selection is greedy forward:
  - At each step, try all remaining candidates.
  - Keep the model with best score:
        score = n_sig_predictors - 0.25 * n_predictors
    where n_sig_predictors counts Robust p < 0.05 among *predictor betas* only.
  - Require that adding the variable improves fit by LRT p < 0.05.

Outputs:
  - Results/<source>_severity_maxsig_<stage>_ordered_logit_parameters.csv
  - Results/<source>_severity_maxsig_<stage>_ordered_logit_pub_table.csv
  - Results/maxsig_single_history.csv
  - final_models/maxsig_single_predictors.json

Run:
  python3 run_single_max_significant.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from biogeme_ordered_models import (
    MIN_POSITIVE_EVENTS,
    RESULTS_DIR,
    _general_stat,
    beta_name,
    build_pub_table,
    filter_sparse_candidates,
    fit_cpsrms,
    fit_neiss,
    lrt_pvalue,
    save_outputs,
    spec_from_cols,
)
from prepare_combined_data import build_combined

ROOT = Path(__file__).resolve().parent
OUT_JSON = ROOT / "final_models" / "maxsig_single_predictors.json"

# Same pools as advisor workflow
STRUCTURED_SHARED = [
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
    # race dummies omitted from CPSRMS by design; handled by pool choice below
    "dummy_race_black",
    "dummy_race_asian",
    "dummy_race_other",
]

NARRATIVE = [
    "equipment_related",
    "human_related",
    "environment_related",
    "numberofmodes",
    "dummy_ebike",
]


def _pcol(est: pd.DataFrame) -> str:
    return "Rob. p-value" if "Rob. p-value" in est.columns else est.columns[-1]


def _score_predictors(est: pd.DataFrame, predictors: list[str]) -> dict[str, float]:
    pcol = _pcol(est)
    pvals = []
    for col in predictors:
        b = beta_name(col)
        if b in est.index:
            pvals.append(float(est.loc[b, pcol]))
    n_tot = len(pvals)
    n_sig = int(sum(p < 0.05 for p in pvals))
    score = float(n_sig - 0.25 * n_tot)
    return {"n_sig": n_sig, "n_tot": n_tot, "score": score}


def forward_maxsig(
    df: pd.DataFrame,
    pool: list[str],
    *,
    fit_fn,
    source: str,
    alpha: float = 0.05,
) -> tuple[list[str], list[dict]]:
    selected: list[str] = []
    remaining = list(pool)
    history: list[dict] = []

    null_spec = spec_from_cols([])
    null_res, _ = fit_fn(df, null_spec, model_name=f"_{source}_maxsig_null")
    best_ll = _general_stat(null_res, "Final log likelihood")
    history.append(
        {
            "source": source,
            "step": 0,
            "added": "",
            "predictors": "",
            "ll": best_ll,
            "aic": _general_stat(null_res, "Akaike Information Criterion"),
            "n_sig": 0,
            "n_tot": 0,
            "score": 0.0,
        }
    )

    step = 0
    while remaining:
        trials: list[tuple[float, float, float, str, dict]] = []
        for var in remaining:
            trial = selected + [var]
            try:
                res, est = fit_fn(df, spec_from_cols(trial), model_name=f"_{source}_maxsig_try")
            except Exception:
                continue
            ll = _general_stat(res, "Final log likelihood")
            p_lrt = lrt_pvalue(ll, best_ll, df=1)
            if p_lrt >= alpha:
                continue
            sc = _score_predictors(est, trial)
            trials.append((-sc["score"], _general_stat(res, "Akaike Information Criterion"), p_lrt, var, {**sc, "ll": ll}))

        if not trials:
            break
        trials.sort(key=lambda t: (t[0], t[1]))
        _, aic, p_lrt, var, info = trials[0]
        selected.append(var)
        remaining.remove(var)
        best_ll = float(info["ll"])
        step += 1
        history.append(
            {
                "source": source,
                "step": step,
                "added": var,
                "predictors": ",".join(selected),
                "ll": best_ll,
                "aic": float(aic),
                "lrt_p_add": float(p_lrt),
                "n_sig": int(info["n_sig"]),
                "n_tot": int(info["n_tot"]),
                "score": float(-trials[0][0]),
            }
        )

    return selected, history


def fit_and_save(df: pd.DataFrame, predictors: list[str], *, source: str, stage: str) -> None:
    model_name = f"{source}_severity_maxsig_{stage}_ordered_logit"
    fit_fn = fit_neiss if source == "NEISS" else fit_cpsrms
    res, est = fit_fn(df, spec_from_cols(predictors), model_name=model_name, save=True)
    save_outputs(
        model_name,
        res,
        est,
        notes=f"{source} max-sig {stage} model. Predictors: {', '.join(predictors)}.",
    )
    build_pub_table(est, spec_from_cols(predictors)).to_csv(
        RESULTS_DIR / f"{model_name}_pub_table.csv", index=False
    )
    est.to_csv(RESULTS_DIR / f"{model_name}_parameters.csv")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_combined()

    out: dict[str, dict[str, list[str]]] = {"structured": {}, "structured_plus_narrative": {}}
    all_hist: list[dict] = []

    for source in ("NEISS", "CPSRMS"):
        sub = df[df["dataset_origin"] == source].copy()
        fit_fn = fit_neiss if source == "NEISS" else fit_cpsrms

        # pools
        structured_pool = list(STRUCTURED_SHARED)
        if source == "CPSRMS":
            structured_pool = [c for c in structured_pool if not c.startswith("dummy_race_")]

        # Stage 1
        pool1, _ = filter_sparse_candidates(
            sub, structured_pool, sources=(source,), min_positive=MIN_POSITIVE_EVENTS
        )
        s1, hist1 = forward_maxsig(sub, pool1, fit_fn=fit_fn, source=source)
        fit_and_save(sub, s1, source=source, stage="structured")
        out["structured"][source] = s1
        all_hist.extend(hist1)

        # Stage 2
        pool2_raw = structured_pool + NARRATIVE
        pool2, _ = filter_sparse_candidates(
            sub, pool2_raw, sources=(source,), min_positive=MIN_POSITIVE_EVENTS
        )
        s2, hist2 = forward_maxsig(sub, pool2, fit_fn=fit_fn, source=source)
        fit_and_save(sub, s2, source=source, stage="structured_plus_narrative")
        out["structured_plus_narrative"][source] = s2
        all_hist.extend(hist2)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    pd.DataFrame(all_hist).to_csv(RESULTS_DIR / "maxsig_single_history.csv", index=False)
    print(f"Saved: {OUT_JSON}")


if __name__ == "__main__":
    main()

