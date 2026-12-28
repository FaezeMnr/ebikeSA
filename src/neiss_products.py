"""NEISS product code labels for harmonized product descriptions."""

from __future__ import annotations

import pandas as pd

_PRODUCT_NAMES: dict[int, str] = {
    3215: "Electric Bike",
    5040: "Motorized Vehicle",
    1901: "Floors or Flooring Materials",
    1903: "Stairs or Steps",
    1910: "Escalators",
    1842: "Bicycles or Accessories",
    3299: "Not Elsewhere Classified",
}


def product_code_label(code: object) -> str:
    if pd.isna(code):
        return ""
    try:
        code_int = int(code)
    except (TypeError, ValueError):
        return ""
    return _PRODUCT_NAMES.get(code_int, f"Product {code_int}")


def product_description_from_row(row: pd.Series) -> str:
    parts: list[str] = []
    for field in ("prod1", "prod2", "prod3"):
        label = product_code_label(row.get(field))
        if label and label not in parts:
            parts.append(label)
    return "; ".join(parts)
