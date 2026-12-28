"""Load stepwise-selected predictors written by run_biogeme_models.py."""

from __future__ import annotations

import json
from pathlib import Path

SELECTED_JSON = Path(__file__).resolve().parent / "selected_predictors.json"


def load_predictors(model_key: str) -> list[str]:
    if not SELECTED_JSON.exists():
        raise FileNotFoundError(
            f"Missing {SELECTED_JSON}. Run: python3 run_biogeme_models.py"
        )
    data = json.loads(SELECTED_JSON.read_text())
    if model_key not in data:
        raise KeyError(f"Model key {model_key!r} not in {SELECTED_JSON}")
    return list(data[model_key])
