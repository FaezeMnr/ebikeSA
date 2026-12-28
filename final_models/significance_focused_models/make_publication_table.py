#!/usr/bin/env python3
"""Create a publication-style HTML table for the four final models."""

from __future__ import annotations

import csv
import html
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUTPUT = RESULTS / "Final_4_models_publication_table.html"

FILES = {
    "m1": "NEISS_expanded_parameters.csv",
    "m2": "CPSRMS_expanded_parameters.csv",
    "m3": "Joint_scale_significant_parameters.csv",
    "m4": "Joint_expanded_partially_unified_parameters.csv",
}


def load(filename: str) -> dict[str, dict[str, str]]:
    with (RESULTS / filename).open(newline="", encoding="utf-8") as stream:
        return {row["Name"]: row for row in csv.DictReader(stream)}


MODELS = {model: load(filename) for model, filename in FILES.items()}

# The joint-model specification is either:
# ("unified", key), ("separate", NEISS key, CPSRMS key),
# ("neiss", key), ("cpsrms", key), or None.
ROWS = [
    ("Human related", None, "B_HUMAN_RELATED", ("unified", "B_HUMAN_RELATED"), ("unified", "B_HUMAN_RELATED")),
    ("Environment related", "B_ENVIRONMENT_RELATED", "B_ENVIRONMENT_RELATED", ("unified", "B_ENVIRONMENT_RELATED"), ("unified", "B_ENVIRONMENT_RELATED")),
    ("Street/highway", None, None, ("separate", "B_STREET_HIGHWAY_DUMMY_NEISS", "B_STREET_HIGHWAY_DUMMY_CPSRMS"), ("unified", "B_STREET_HIGHWAY_DUMMY")),
    ("Wet condition", None, None, ("separate", "B_DUMMY_WET_NEISS", "B_DUMMY_WET_CPSRMS"), ("unified", "B_DUMMY_WET")),
    ("Equipment related", None, "B_EQUIPMENT_RELATED", ("separate", "B_EQUIPMENT_RELATED_NEISS", "B_EQUIPMENT_RELATED_CPSRMS"), ("separate", "B_EQUIPMENT_RELATED_NEISS", "B_EQUIPMENT_RELATED_CPSRMS")),
    ("Recreation/sport", None, "B_RECREATION_SPORT_DUMMY", ("cpsrms", "B_RECREATION_SPORT_DUMMY_CPSRMS"), ("cpsrms", "B_RECREATION_SPORT_DUMMY_CPSRMS")),
    ("Age under 18", "B_DUMMY_AGE_UNDER18", "B_DUMMY_AGE_UNDER18", ("separate", "B_DUMMY_AGE_UNDER18_NEISS", "B_DUMMY_AGE_UNDER18_CPSRMS"), ("unified", "B_DUMMY_AGE_UNDER18")),
    ("Age 18–24", "B_DUMMY_AGE_18_24", "B_DUMMY_AGE_18_24", ("separate", "B_DUMMY_AGE_18_24_NEISS", "B_DUMMY_AGE_18_24_CPSRMS"), ("unified", "B_DUMMY_AGE_18_24")),
    ("Age above 59", "B_DUMMY_AGE_ABOVE59", "B_DUMMY_AGE_ABOVE59", ("separate", "B_DUMMY_AGE_ABOVE59_NEISS", "B_DUMMY_AGE_ABOVE59_CPSRMS"), ("unified", "B_DUMMY_AGE_ABOVE59")),
    ("Female", "B_DUMMY_FEMALE", None, ("separate", "B_DUMMY_FEMALE_NEISS", "B_DUMMY_FEMALE_CPSRMS"), ("separate", "B_DUMMY_FEMALE_NEISS", "B_DUMMY_FEMALE_CPSRMS")),
    ("Rural", "B_DUMMY_RURAL", None, None, None),
    ("Black race", "B_DUMMY_RACE_BLACK", None, None, None),
    ("Number of modes", "B_NUMBEROFMODES", None, None, None),
    ("Spring season", None, "B_DUMMY_SEASON_SPRING", None, None),
    ("Weekend", None, "B_DUMMY_WEEKEND", None, None),
    ("Threshold 1", "TAU_NEISS", "TAU_CPSRMS", ("separate", "TAU_NEISS", "TAU_CPSRMS"), ("separate", "TAU_NEISS", "TAU_CPSRMS")),
    ("Threshold difference 2", "TAU_NEISS_diff_2", "TAU_CPSRMS_diff_2", ("separate", "TAU_NEISS_diff_2", "TAU_CPSRMS_diff_2"), ("separate", "TAU_NEISS_diff_2", "TAU_CPSRMS_diff_2")),
    ("log(μ<sub>CPSRMS</sub>/μ<sub>NEISS</sub>) scale", None, None, ("unified", "LOG_MORIKAWA_RATIO"), ("unified", "LOG_MORIKAWA_RATIO")),
]


def stars(p_value: float) -> str:
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""


def coefficient(result: dict[str, str]) -> str:
    value = float(result["Value"])
    p_value = float(result["Robust p-value"])
    return f"{value:.3f}{stars(p_value)}"


def t_stat(result: dict[str, str]) -> str:
    return f'{float(result["Robust t-stat."]):.2f}'


def independent_cells(model: str, key: str | None) -> str:
    if key is None:
        return "<td></td><td></td>"
    result = MODELS[model][key]
    return f"<td>{coefficient(result)}</td><td>{t_stat(result)}</td>"


def stacked(lines: list[tuple[str, dict[str, str]]], formatter) -> str:
    return "".join(
        f'<div><span class="prefix">{html.escape(prefix)}:</span> {formatter(result)}</div>'
        for prefix, result in lines
    )


def joint_cells(model: str, specification: tuple[str, ...] | None) -> str:
    if specification is None:
        return "<td></td><td></td>"

    kind, *keys = specification
    if kind == "unified":
        result = MODELS[model][keys[0]]
        return f"<td>{coefficient(result)}</td><td>{t_stat(result)}</td>"

    if kind == "separate":
        results = [("N", MODELS[model][keys[0]]), ("C", MODELS[model][keys[1]])]
    elif kind == "neiss":
        results = [("N", MODELS[model][keys[0]])]
    elif kind == "cpsrms":
        results = [("C", MODELS[model][keys[0]])]
    else:
        raise ValueError(f"Unknown joint cell type: {kind}")

    return f"<td>{stacked(results, coefficient)}</td><td>{stacked(results, t_stat)}</td>"


def main() -> None:
    body = []
    for label, m1_key, m2_key, m3_spec, m4_spec in ROWS:
        body.append(
            "<tr>"
            f'<th scope="row">{label}</th>'
            f'{independent_cells("m1", m1_key)}'
            f'{independent_cells("m2", m2_key)}'
            f'{joint_cells("m3", m3_spec)}'
            f'{joint_cells("m4", m4_spec)}'
            "</tr>"
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Estimation results for the final ordered-logit models</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 26px 34px; background: #fff; color: #111; font-family: "Times New Roman", Times, serif; }}
    .table-title {{ margin: 0 0 10px; font-size: 17px; font-weight: bold; }}
    table {{ width: 100%; border-collapse: collapse; table-layout: fixed; border-top: 1.6px solid #000; border-bottom: 1.6px solid #000; font-size: 13px; }}
    col.variable {{ width: 29%; }}
    col.number {{ width: 8.875%; }}
    thead {{ border-bottom: 1.3px solid #000; }}
    thead th {{ text-align: center; vertical-align: bottom; padding: 4px 3px; }}
    thead tr:first-child th {{ padding-top: 7px; padding-bottom: 2px; font-size: 14px; }}
    thead tr:nth-child(2) th {{ padding-top: 1px; padding-bottom: 3px; font-weight: normal; }}
    thead tr:last-child th {{ padding-top: 1px; padding-bottom: 5px; }}
    thead .variable-head {{ text-align: left; padding-left: 8px; font-size: 13px !important; font-weight: normal; }}
    tbody th, tbody td {{ padding: 4px 4px; vertical-align: middle; }}
    tbody th {{ text-align: left; padding-left: 8px; font-weight: normal; }}
    tbody td {{ text-align: center; font-variant-numeric: tabular-nums; white-space: nowrap; }}
    tbody tr:nth-last-child(3) th, tbody tr:nth-last-child(3) td {{ padding-top: 8px; }}
    tbody tr:last-child th, tbody tr:last-child td {{ padding-bottom: 7px; }}
    td div {{ min-height: 16px; line-height: 1.2; }}
    .prefix {{ display: inline-block; min-width: 13px; text-align: right; }}
    .notes {{ margin: 7px 0 0; font-size: 10px; line-height: 1.35; }}
    @media print {{
      @page {{ size: A4 landscape; margin: 8mm 9mm; }}
      body {{ padding: 0; }}
      .table-title {{ font-size: 12px; margin-bottom: 5px; }}
      table {{ font-size: 8.2px; }}
      thead tr:first-child th {{ font-size: 9px; padding-top: 4px; }}
      thead .variable-head {{ font-size: 8.2px !important; }}
      thead th {{ padding: 2px 2px; }}
      tbody th, tbody td {{ padding: 2.2px 2px; }}
      td div {{ min-height: 10px; line-height: 1.15; }}
      .notes {{ font-size: 6.7px; margin-top: 4px; }}
    }}
  </style>
</head>
<body>
  <p class="table-title">Table. Estimation results for the four final ordered-logit models</p>
  <table>
    <colgroup><col class="variable">{''.join('<col class="number">' for _ in range(8))}</colgroup>
    <thead>
      <tr>
        <th class="variable-head" rowspan="3">Model information</th>
        <th colspan="2">Model 1</th>
        <th colspan="2">Model 2</th>
        <th colspan="2">Model 3</th>
        <th colspan="2">Model 4</th>
      </tr>
      <tr>
        <th colspan="2">NEISS only</th>
        <th colspan="2">CPSRMS only</th>
        <th colspan="2">Joint (2 unified + scale)</th>
        <th colspan="2">Joint (7 unified + scale)</th>
      </tr>
      <tr>
        <th>Coeff.</th><th>Robust t-stat</th>
        <th>Coeff.</th><th>Robust t-stat</th>
        <th>Coeff.</th><th>Robust t-stat</th>
        <th>Coeff.</th><th>Robust t-stat</th>
      </tr>
    </thead>
    <tbody>{''.join(body)}</tbody>
  </table>
  <p class="notes"><i>Notes:</i> N = NEISS; C = CPSRMS. In joint-model columns, coefficients shown once without an N/C prefix are unified across datasets. Robust significance levels: * p&lt;0.10, ** p&lt;0.05, *** p&lt;0.01. Blank cells indicate that the variable was not included in that model.</p>
</body>
</html>
"""
    OUTPUT.write_text(document, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
