#!/usr/bin/env python3
"""Create one aligned comparison table for the four final models."""

from __future__ import annotations

import csv
import html
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUTPUT = RESULTS / "Final_4_models_combined_table.html"

MODEL_FILES = {
    "m1": "NEISS_expanded_parameters.csv",
    "m2": "CPSRMS_expanded_parameters.csv",
    "m3": "Joint_scale_significant_parameters.csv",
    "m4": "Joint_expanded_partially_unified_parameters.csv",
}


def load(filename: str) -> dict[str, dict[str, str]]:
    with (RESULTS / filename).open(newline="", encoding="utf-8") as stream:
        return {row["Name"]: row for row in csv.DictReader(stream)}


MODELS = {name: load(filename) for name, filename in MODEL_FILES.items()}

# label, dataset, Model 1 key, Model 2 key, Model 3 key, Model 4 key,
# models in which the displayed coefficient is unified across both datasets.
ROWS = [
    ("Human related", "NEISS", None, None, "B_HUMAN_RELATED", "B_HUMAN_RELATED", {"m3", "m4"}),
    ("Human related", "CPSRMS", None, "B_HUMAN_RELATED", "B_HUMAN_RELATED", "B_HUMAN_RELATED", {"m3", "m4"}),
    ("Environment related", "NEISS", "B_ENVIRONMENT_RELATED", None, "B_ENVIRONMENT_RELATED", "B_ENVIRONMENT_RELATED", {"m3", "m4"}),
    ("Environment related", "CPSRMS", None, "B_ENVIRONMENT_RELATED", "B_ENVIRONMENT_RELATED", "B_ENVIRONMENT_RELATED", {"m3", "m4"}),
    ("Street/highway", "NEISS", None, None, "B_STREET_HIGHWAY_DUMMY_NEISS", "B_STREET_HIGHWAY_DUMMY", {"m4"}),
    ("Street/highway", "CPSRMS", None, None, "B_STREET_HIGHWAY_DUMMY_CPSRMS", "B_STREET_HIGHWAY_DUMMY", {"m4"}),
    ("Wet condition", "NEISS", None, None, "B_DUMMY_WET_NEISS", "B_DUMMY_WET", {"m4"}),
    ("Wet condition", "CPSRMS", None, None, "B_DUMMY_WET_CPSRMS", "B_DUMMY_WET", {"m4"}),
    ("Age under 18", "NEISS", "B_DUMMY_AGE_UNDER18", None, "B_DUMMY_AGE_UNDER18_NEISS", "B_DUMMY_AGE_UNDER18", {"m4"}),
    ("Age under 18", "CPSRMS", None, "B_DUMMY_AGE_UNDER18", "B_DUMMY_AGE_UNDER18_CPSRMS", "B_DUMMY_AGE_UNDER18", {"m4"}),
    ("Age 18–24", "NEISS", "B_DUMMY_AGE_18_24", None, "B_DUMMY_AGE_18_24_NEISS", "B_DUMMY_AGE_18_24", {"m4"}),
    ("Age 18–24", "CPSRMS", None, "B_DUMMY_AGE_18_24", "B_DUMMY_AGE_18_24_CPSRMS", "B_DUMMY_AGE_18_24", {"m4"}),
    ("Age above 59", "NEISS", "B_DUMMY_AGE_ABOVE59", None, "B_DUMMY_AGE_ABOVE59_NEISS", "B_DUMMY_AGE_ABOVE59", {"m4"}),
    ("Age above 59", "CPSRMS", None, "B_DUMMY_AGE_ABOVE59", "B_DUMMY_AGE_ABOVE59_CPSRMS", "B_DUMMY_AGE_ABOVE59", {"m4"}),
    ("Female", "NEISS", "B_DUMMY_FEMALE", None, "B_DUMMY_FEMALE_NEISS", "B_DUMMY_FEMALE_NEISS", set()),
    ("Female", "CPSRMS", None, None, "B_DUMMY_FEMALE_CPSRMS", "B_DUMMY_FEMALE_CPSRMS", set()),
    ("Equipment related", "NEISS", None, None, "B_EQUIPMENT_RELATED_NEISS", "B_EQUIPMENT_RELATED_NEISS", set()),
    ("Equipment related", "CPSRMS", None, "B_EQUIPMENT_RELATED", "B_EQUIPMENT_RELATED_CPSRMS", "B_EQUIPMENT_RELATED_CPSRMS", set()),
    ("Recreation/sport", "CPSRMS", None, "B_RECREATION_SPORT_DUMMY", "B_RECREATION_SPORT_DUMMY_CPSRMS", "B_RECREATION_SPORT_DUMMY_CPSRMS", set()),
    ("Rural", "NEISS", "B_DUMMY_RURAL", None, None, None, set()),
    ("Black race", "NEISS", "B_DUMMY_RACE_BLACK", None, None, None, set()),
    ("Number of modes", "NEISS", "B_NUMBEROFMODES", None, None, None, set()),
    ("Spring season", "CPSRMS", None, "B_DUMMY_SEASON_SPRING", None, None, set()),
    ("Weekend", "CPSRMS", None, "B_DUMMY_WEEKEND", None, None, set()),
    ("Threshold 1", "NEISS", "TAU_NEISS", None, "TAU_NEISS", "TAU_NEISS", set()),
    ("Threshold difference 2", "NEISS", "TAU_NEISS_diff_2", None, "TAU_NEISS_diff_2", "TAU_NEISS_diff_2", set()),
    ("Threshold 1", "CPSRMS", None, "TAU_CPSRMS", "TAU_CPSRMS", "TAU_CPSRMS", set()),
    ("Threshold difference 2", "CPSRMS", None, "TAU_CPSRMS_diff_2", "TAU_CPSRMS_diff_2", "TAU_CPSRMS_diff_2", set()),
    ("Log scale ratio", "Joint", None, None, "LOG_MORIKAWA_RATIO", "LOG_MORIKAWA_RATIO", set()),
]


def number(value: str) -> float:
    return float(value)


def compact(value: str) -> str:
    result = number(value)
    if result == 0:
        return "0"
    if abs(result) < 0.001:
        return f"{result:.2e}"
    return f"{result:.3f}"


def cell(model: str, key: str | None, unified: set[str]) -> str:
    if key is None or key not in MODELS[model]:
        return '<td class="missing">—</td>'
    row = MODELS[model][key]
    p_value = number(row["Robust p-value"])
    css_class = " significant" if p_value < 0.05 else ""
    marker = '<sup title="Unified across NEISS and CPSRMS">U</sup>' if model in unified else ""
    return (
        f'<td class="estimate{css_class}">'
        f'<span class="beta">{compact(row["Value"])}{marker}</span> '
        f'<span class="se">({compact(row["Robust std err."])})</span>'
        f'<br><span class="pvalue">p={compact(row["Robust p-value"])}</span>'
        "</td>"
    )


def main() -> None:
    body = []
    previous_label = None
    for label, dataset, m1, m2, m3, m4, unified in ROWS:
        group_class = " group-start" if label != previous_label else ""
        body.append(
            f'<tr class="{group_class.strip()}">'
            f'<th scope="row">{html.escape(label)}</th>'
            f'<td class="dataset">{html.escape(dataset)}</td>'
            f'{cell("m1", m1, unified)}'
            f'{cell("m2", m2, unified)}'
            f'{cell("m3", m3, unified)}'
            f'{cell("m4", m4, unified)}'
            "</tr>"
        )
        previous_label = label

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Comparison of four final ordered-logit models</title>
  <style>
    :root {{ --border: #9da8b4; --header: #dce6f2; --subhead: #edf2f7; --sig: #ddf3e3; --scale: #e5f0ff; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 20px; color: #17202a; font-family: Arial, sans-serif; }}
    h1 {{ margin: 0 0 4px; font-size: 20px; }}
    .note {{ margin: 0 0 10px; color: #4b5966; font-size: 11px; }}
    table {{ width: 100%; border-collapse: collapse; table-layout: fixed; font-size: 10px; }}
    col.variable {{ width: 16%; }}
    col.dataset {{ width: 8%; }}
    col.model {{ width: 19%; }}
    th, td {{ border: 1px solid var(--border); padding: 3px 4px; vertical-align: middle; }}
    thead th {{ background: var(--header); text-align: center; font-weight: 700; }}
    thead .detail {{ display: block; margin-top: 2px; font-size: 8px; font-weight: 400; }}
    tbody th {{ background: var(--subhead); text-align: left; }}
    .dataset {{ text-align: center; font-weight: 600; }}
    .estimate {{ text-align: center; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
    .significant {{ background: var(--sig); }}
    .missing {{ color: #8a949e; text-align: center; }}
    .se, .pvalue {{ color: #425466; }}
    sup {{ color: #175caa; font: bold 7px Arial, sans-serif; padding-left: 1px; }}
    tr.group-start > * {{ border-top-width: 1.5px; border-top-color: #536170; }}
    tr:last-child > * {{ background-color: var(--scale); }}
    @media print {{
      @page {{ size: A4 landscape; margin: 6mm; }}
      body {{ padding: 0; }}
      h1 {{ font-size: 14px; }}
      .note {{ font-size: 7px; margin-bottom: 5px; }}
      table {{ font-size: 6.7px; }}
      th, td {{ padding: 1.2px 2px; }}
      thead .detail {{ font-size: 5.5px; }}
      .pvalue {{ font-size: 6px; }}
      sup {{ font-size: 5px; }}
    }}
  </style>
</head>
<body>
  <h1>Final ordered-logit models — combined comparison</h1>
  <p class="note"><b>Cell format:</b> estimate (robust SE), p-value. Green = p&lt;0.05. <sup>U</sup> = coefficient unified across NEISS and CPSRMS. — = not included in that model.</p>
  <table>
    <colgroup><col class="variable"><col class="dataset"><col class="model"><col class="model"><col class="model"><col class="model"></colgroup>
    <thead>
      <tr>
        <th>Variable</th>
        <th>Dataset</th>
        <th>Model 1<span class="detail">NEISS independent</span></th>
        <th>Model 2<span class="detail">CPSRMS independent</span></th>
        <th>Model 3<span class="detail">Joint, 2 unified</span></th>
        <th>Model 4<span class="detail">Joint, 7 unified</span></th>
      </tr>
    </thead>
    <tbody>{''.join(body)}</tbody>
  </table>
</body>
</html>
"""
    OUTPUT.write_text(document, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
