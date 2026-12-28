"""CPSRMS severity: 7-level police coding collapsed to 3 ordered bins (Scheme A)."""

from __future__ import annotations

import pandas as pd

# Original CPSRMS pv_severitytypename -> 7 ordered levels.
SEVERITY_LEVEL_7_MAP = {
    "Incident, No Injury": 1,
    "No First Aid or Medical Attention Received": 2,
    "First Aid Received by Non-Medical Professional": 3,
    "Seen by Medical Professional": 4,
    "Emergency Department Treatment Received": 5,
    "Hospital Admission": 6,
    "Death": 7,
}

# Scheme A: minor | outpatient/ED | serious (hospitalization or death).
SEVERITY_7_TO_3 = {
    1: 1,
    2: 1,
    3: 2,
    4: 2,
    5: 2,
    6: 3,
    7: 3,
}

SEVERITY_3_LABELS = {
    1: "Minor (no injury or no medical care)",
    2: "Outpatient/ED (not hospitalized)",
    3: "Serious (hospitalization or death)",
}


def assign_cpsrms_severity(df: pd.DataFrame) -> pd.DataFrame:
    """Map pv_severitytypename to 7 levels, then collapse to 3 for modeling."""
    out = df.copy()
    out["severity_level_detail"] = out["pv_severitytypename"].map(SEVERITY_LEVEL_7_MAP)
    out["severity_label_detail"] = out["pv_severitytypename"]
    out["severity_level"] = out["severity_level_detail"].map(SEVERITY_7_TO_3)
    out["severity_label"] = out["severity_level"].map(SEVERITY_3_LABELS)
    return out
