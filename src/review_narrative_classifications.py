"""
Row-by-row audit of CPSRMS narrative factor classifications.

Reads the filtered CPSRMS CSV, re-runs classify_narrative on each row, and
writes a review file with one row per incident.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from build_cpsrms_from_original import combined_incident_text
from cpsrms_narrative_classifier import classify_narrative

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "Data" / "CPSRMS_from_original_filtered.csv"
OUTPUT_PATH = ROOT / "Data" / "CPSRMS_narrative_review.csv"


def factor_label(human: int, equipment: int, environment: int) -> str:
    labels = []
    if human:
        labels.append("human")
    if equipment:
        labels.append("equipment")
    if environment:
        labels.append("environment")
    return "|".join(labels) if labels else "none"


def review_status(row: pd.Series) -> str:
    if row["factor_category"] == "none":
        return "needs_review"
    return "confirmed"


def review_all(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for _, source in df.iterrows():
        narr = str(source.get("ir_incidentnarrative") or "")
        prod = str(source.get("pp_productdescription") or "")
        result = classify_narrative(
            combined_incident_text(source),
            narrative=narr,
            product=prod,
        )
        human = int(result["human_related"])
        equipment = int(result["equipment_related"])
        environment = int(result["environment_related"])
        category = factor_label(human, equipment, environment)

        row = {
            "ir_incidentreportid": source.get("ir_incidentreportid"),
            "ir_incidentreportnumber": source.get("ir_incidentreportnumber"),
            "incident_year": source.get("incident_year"),
            "severity_label": source.get("severity_label"),
            "human_related": human,
            "equipment_related": equipment,
            "environment_related": environment,
            "factor_category": category,
            "stored_factor_category": source.get("factor_category"),
            "vehicle_type_narr": result["vehicle_type_narr"],
            "is_moped_scooter": int(result["is_moped_scooter"]),
            "classification_notes": result["classification_notes"],
            "pp_productdescription": prod,
            "ir_incidentnarrative": narr,
        }
        row["review_status"] = review_status(pd.Series(row))
        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    source = pd.read_csv(INPUT_PATH)
    reviewed = review_all(source)
    reviewed.to_csv(OUTPUT_PATH, index=False)

    print(f"Reviewed {len(reviewed)} narratives")
    print(f"Saved: {OUTPUT_PATH}")
    print("\nFactor category distribution:")
    print(reviewed["factor_category"].value_counts().to_string())
    print("\nReview status:")
    print(reviewed["review_status"].value_counts().to_string())

    needs = reviewed[reviewed["review_status"] != "confirmed"]
    if len(needs):
        print(f"\nRows needing attention: {len(needs)}")
        for _, r in needs.iterrows():
            print(f"\n[{r.review_status}] {r.ir_incidentreportnumber}")
            print(f"  category: {r.factor_category} | notes: {r.classification_notes}")
            print(f"  narr: {str(r.ir_incidentnarrative)[:200]}")


if __name__ == "__main__":
    main()
