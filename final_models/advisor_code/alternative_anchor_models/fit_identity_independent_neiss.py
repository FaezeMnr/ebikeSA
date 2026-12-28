#!/usr/bin/env python3
"""Fit the standalone NEISS model used by the identical-data validation."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import biogeme.biogeme as bio
import biogeme.database as db
import pandas as pd
from biogeme.distributions import logisticcdf
from biogeme.expressions import Beta, Elem, Variable, log
from biogeme.parameters import Parameters


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
DATA_FILE = PROJECT_ROOT / "Data" / "combined_modeling_ebike_only.csv"
OUTPUT_DIR = HERE / "identity_test_results"
MODEL_NAME = "NEISS_identity_independent_model"

VARIABLES = [
    "environment_related",
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_above59",
    "dummy_female",
    "dummy_rural",
]


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    path.mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def main() -> None:
    raw = pd.read_csv(DATA_FILE)
    columns = ["severity_level", *VARIABLES]
    data = raw.loc[raw["dataset_origin"] == "NEISS", columns].copy()
    for column in columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna().reset_index(drop=True)
    database = db.Database("NEISS_identity_independent", data)

    outcome = Variable("severity_level")
    utility = sum(
        Beta(f"B_{variable.upper()}", 0, None, None, 0)
        * Variable(variable)
        for variable in VARIABLES
    )
    tau1 = Beta("TAU1", 1, None, None, 0)
    delta2 = Beta("DELTA2", 1, 0, None, 0)
    tau2 = tau1 + delta2
    cdf1 = logisticcdf(utility - tau1)
    cdf2 = logisticcdf(utility - tau2)
    log_probabilities = {
        1: log(1 - cdf1),
        2: log(cdf1 - cdf2),
        3: log(cdf2),
    }

    with working_directory(OUTPUT_DIR):
        for pattern in (f"{MODEL_NAME}*.html", f"{MODEL_NAME}*.pickle"):
            for old_file in OUTPUT_DIR.glob(pattern):
                old_file.unlink()
        model = bio.BIOGEME(
            database,
            Elem(log_probabilities, outcome),
            parameters=Parameters(),
            optimization_algorithm="simple_bounds",
            generate_html=False,
            generate_yaml=False,
            save_iterations=False,
        )
        if hasattr(model, "model_name"):
            model.model_name = MODEL_NAME
        else:
            model.modelName = MODEL_NAME
        results = model.estimate()
        for old_html in OUTPUT_DIR.glob(f"{MODEL_NAME}*.html"):
            old_html.unlink()
        html_writer = getattr(results, "writeHtml", None) or getattr(
            results, "write_html", None
        )
        if html_writer:
            html_writer()

    getter = getattr(results, "getEstimatedParameters", None) or getattr(
        results, "get_estimated_parameters"
    )
    parameters = getter()
    if "Name" in parameters.columns:
        parameters = parameters.set_index("Name")
    parameters.to_csv(OUTPUT_DIR / f"{MODEL_NAME}_parameters.csv")
    pd.DataFrame(
        [
            {
                "observations": len(data),
                "log_likelihood": float(results.data.logLike),
                "number_parameters": len(parameters),
                "converged": bool(results.data.convergence),
            }
        ]
    ).to_csv(OUTPUT_DIR / f"{MODEL_NAME}_summary.csv", index=False)
    print(f"Observations: {len(data)}")
    print(f"Log-likelihood: {float(results.data.logLike):.6f}")
    print(OUTPUT_DIR / f"{MODEL_NAME}_parameters.csv")


if __name__ == "__main__":
    main()
