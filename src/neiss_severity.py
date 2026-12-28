"""Map NEISS disposition codes to harmonized 3-level hospital severity."""

from __future__ import annotations

import pandas as pd

# NEISS disposition: 1/2 treated-released or transferred; 4 admitted;
# 5 held for observation; 6 left without being seen; 8 fatality in ED.
DISP_TO_SEVERITY: dict[int, tuple[int, str]] = {
    1: (1, "Mild"),
    2: (1, "Mild"),
    4: (2, "Moderate"),
    5: (3, "Severe"),
    6: (3, "Severe"),
    8: (3, "Severe"),
}


def assign_neiss_severity(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    mapped = out["disp"].map(DISP_TO_SEVERITY)
    out["severity_level"] = mapped.map(lambda item: item[0] if item else pd.NA)
    out["severity_label"] = mapped.map(lambda item: item[1] if item else pd.NA)
    return out
