#!/usr/bin/env python3
"""Build a journal-style comparison table for the four revised models."""

from __future__ import annotations

import csv
import html
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUTPUT = RESULTS / "Revised_4_models_publication_table.html"

FILES = {
    "m1": "Model_1_NEISS_revised_parameters.csv",
    "m2": "Model_2_CPSRMS_revised_parameters.csv",
    "m3": "Model_3_Joint_revised_parameters.csv",
    "m4": "Model_4_Joint_revised_parameters.csv",
}


def load(filename: str) -> dict[str, dict[str, str]]:
    with (RESULTS / filename).open(newline="", encoding="utf-8") as stream:
        return {row[""]: row for row in csv.DictReader(stream)}


MODELS = {model: load(filename) for model, filename in FILES.items()}

# label, Model 1 key, Model 2 key, Model 3 display specification,
# Model 4 display specification.
ROWS = [
    ("Human related", None, "B_HUMAN_RELATED", ("c", "B_HUMAN_RELATED_CPSRMS"), ("c", "B_HUMAN_RELATED_CPSRMS")),
    ("Environment related", "B_ENVIRONMENT_RELATED", "B_ENVIRONMENT_RELATED", ("u", "B_ENVIRONMENT_RELATED"), ("u", "B_ENVIRONMENT_RELATED")),
    ("Street/highway", "B_STREET_HIGHWAY_DUMMY", None, ("n", "B_STREET_HIGHWAY_DUMMY_NEISS"), ("n", "B_STREET_HIGHWAY_DUMMY_NEISS")),
    ("Wet condition", "B_DUMMY_WET", "B_DUMMY_WET", ("s", "B_DUMMY_WET_NEISS", "B_DUMMY_WET_CPSRMS"), ("u", "B_DUMMY_WET")),
    ("Age under 18", "B_DUMMY_AGE_UNDER18", "B_DUMMY_AGE_UNDER18", ("s", "B_DUMMY_AGE_UNDER18_NEISS", "B_DUMMY_AGE_UNDER18_CPSRMS"), ("s", "B_DUMMY_AGE_UNDER18_NEISS", "B_DUMMY_AGE_UNDER18_CPSRMS")),
    ("Age 18–24", "B_DUMMY_AGE_18_24", "B_DUMMY_AGE_18_24", ("s", "B_DUMMY_AGE_18_24_NEISS", "B_DUMMY_AGE_18_24_CPSRMS"), ("u", "B_DUMMY_AGE_18_24")),
    ("Age above 59", "B_DUMMY_AGE_ABOVE59", "B_DUMMY_AGE_ABOVE59", ("n", "B_DUMMY_AGE_ABOVE59_NEISS"), ("n", "B_DUMMY_AGE_ABOVE59_NEISS")),
    ("Female", "B_DUMMY_FEMALE", None, ("n", "B_DUMMY_FEMALE_NEISS"), ("n", "B_DUMMY_FEMALE_NEISS")),
    ("Equipment related", None, "B_EQUIPMENT_RELATED", ("c", "B_EQUIPMENT_RELATED_CPSRMS"), ("c", "B_EQUIPMENT_RELATED_CPSRMS")),
    ("Recreation/sport", None, "B_RECREATION_SPORT_DUMMY", ("c", "B_RECREATION_SPORT_DUMMY_CPSRMS"), ("c", "B_RECREATION_SPORT_DUMMY_CPSRMS")),
    ("Rural", "B_DUMMY_RURAL", None, ("n", "B_DUMMY_RURAL_NEISS"), ("n", "B_DUMMY_RURAL_NEISS")),
    ("Black race", "B_DUMMY_RACE_BLACK", None, None, None),
    ("Spring season", None, "B_DUMMY_SEASON_SPRING", ("c", "B_DUMMY_SEASON_SPRING_CPSRMS"), ("c", "B_DUMMY_SEASON_SPRING_CPSRMS")),
    ("Weekend", None, "B_DUMMY_WEEKEND", ("c", "B_DUMMY_WEEKEND_CPSRMS"), ("c", "B_DUMMY_WEEKEND_CPSRMS")),
    ("Threshold 1", "TAU_NEISS", "TAU_CPSRMS", ("s", "TAU_NEISS", "TAU_CPSRMS"), ("s", "TAU_NEISS", "TAU_CPSRMS")),
    ("Threshold difference 2", "TAU_NEISS_diff_2", "TAU_CPSRMS_diff_2", ("s", "TAU_NEISS_diff_2", "TAU_CPSRMS_diff_2"), ("s", "TAU_NEISS_diff_2", "TAU_CPSRMS_diff_2")),
    ("log(μ<sub>CPSRMS</sub>/μ<sub>NEISS</sub>) scale", None, None, ("u", "LOG_MORIKAWA_RATIO"), ("u", "LOG_MORIKAWA_RATIO")),
]


def stars(p_value: float) -> str:
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""


def coeff(row: dict[str, str]) -> str:
    return f'{float(row["Value"]):.3f}{stars(float(row["Rob. p-value"]))}'


def tstat(row: dict[str, str]) -> str:
    return f'{float(row["Rob. t-test"]):.2f}'


def independent(model: str, key: str | None) -> str:
    if key is None:
        return "<td></td><td></td>"
    row = MODELS[model][key]
    return f"<td>{coeff(row)}</td><td>{tstat(row)}</td>"


def joint(model: str, spec: tuple[str, ...] | None) -> str:
    if spec is None:
        return "<td></td><td></td>"
    kind, *keys = spec
    if kind == "u":
        row = MODELS[model][keys[0]]
        return f"<td>{coeff(row)}</td><td>{tstat(row)}</td>"
    if kind == "n":
        pairs = [("N", MODELS[model][keys[0]])]
    elif kind == "c":
        pairs = [("C", MODELS[model][keys[0]])]
    else:
        pairs = [("N", MODELS[model][keys[0]]), ("C", MODELS[model][keys[1]])]
    coefficients = "".join(
        f'<div><span>{prefix}:</span> {coeff(row)}</div>' for prefix, row in pairs
    )
    tstats = "".join(
        f'<div><span>{prefix}:</span> {tstat(row)}</div>' for prefix, row in pairs
    )
    return f"<td>{coefficients}</td><td>{tstats}</td>"


def main() -> None:
    with (RESULTS / "age_under18_equality_LR_test.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        under18_lr_p = float(next(csv.DictReader(stream))["p_value"])
    body = []
    for label, m1, m2, m3, m4 in ROWS:
        body.append(
            f"<tr><th>{label}</th>{independent('m1', m1)}{independent('m2', m2)}"
            f"{joint('m3', m3)}{joint('m4', m4)}</tr>"
        )

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Revised final ordered-logit models</title>
<style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 26px 34px; color: #111; font-family: "Times New Roman", Times, serif; }}
.title {{ margin: 0 0 9px; font-size: 17px; font-weight: bold; }}
table {{ width: 100%; border-collapse: collapse; table-layout: fixed; border-top: 1.6px solid #000; border-bottom: 1.6px solid #000; font-size: 13px; }}
col.variable {{ width: 29%; }} col.number {{ width: 8.875%; }}
thead {{ border-bottom: 1.3px solid #000; }}
thead th {{ text-align: center; vertical-align: bottom; padding: 3px 2px; }}
thead tr:first-child th {{ padding-top: 7px; font-size: 14px; }}
thead tr:nth-child(2) th {{ font-weight: normal; }}
thead .variable {{ text-align: left; padding-left: 8px; font-size: 13px !important; font-weight: normal; }}
tbody th, tbody td {{ padding: 4px; vertical-align: middle; }}
tbody th {{ text-align: left; padding-left: 8px; font-weight: normal; }}
tbody td {{ text-align: center; white-space: nowrap; font-variant-numeric: tabular-nums; }}
td div {{ min-height: 16px; line-height: 1.2; }} td div span {{ display: inline-block; min-width: 13px; text-align: right; }}
.notes {{ margin: 7px 0 0; font-size: 10px; line-height: 1.35; }}
@media print {{
  @page {{ size: A4 landscape; margin: 8mm 9mm; }}
  body {{ padding: 0; }} .title {{ font-size: 12px; margin-bottom: 5px; }}
  table {{ font-size: 8.2px; }} thead tr:first-child th {{ font-size: 9px; padding-top: 4px; }}
  thead .variable {{ font-size: 8.2px !important; }} thead th {{ padding: 2px; }}
  tbody th, tbody td {{ padding: 2.2px 2px; }} td div {{ min-height: 10px; line-height: 1.15; }}
  .notes {{ font-size: 6.7px; margin-top: 4px; }}
}}
</style></head><body>
<p class="title">Table. Estimation results for the revised final ordered-logit models</p>
<table><colgroup><col class="variable">{''.join('<col class="number">' for _ in range(8))}</colgroup>
<thead>
<tr><th class="variable" rowspan="3">Model information</th><th colspan="2">Model 1</th><th colspan="2">Model 2</th><th colspan="2">Model 3</th><th colspan="2">Model 4</th></tr>
<tr><th colspan="2">NEISS only</th><th colspan="2">CPSRMS only</th><th colspan="2">Joint (environment unified + scale)</th><th colspan="2">Joint (partial unification + scale)</th></tr>
<tr><th>Coeff.</th><th>Robust t-stat</th><th>Coeff.</th><th>Robust t-stat</th><th>Coeff.</th><th>Robust t-stat</th><th>Coeff.</th><th>Robust t-stat</th></tr>
</thead><tbody>{''.join(body)}</tbody></table>
<p class="notes"><i>Notes:</i> N = NEISS; C = CPSRMS. Joint coefficients shown once without an N/C prefix are unified. Model 4 unifies environment, wet condition, and age 18–24; age under 18 remains separate (equality LR p={under18_lr_p:.3f}). Black race is excluded from the joint models to preserve sample size. Robust significance: * p&lt;0.10, ** p&lt;0.05, *** p&lt;0.01. Blank cells indicate exclusion.</p>
</body></html>"""
    OUTPUT.write_text(document, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
