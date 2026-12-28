#!/usr/bin/env python3
"""Build one self-contained HTML comparison of the four final model tables."""

from __future__ import annotations

import csv
import html
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUTPUT = RESULTS / "Final_4_models_side_by_side.html"

MODELS = [
    ("Model 1 — NEISS independent", "NEISS_expanded_parameters.csv"),
    ("Model 2 — CPSRMS independent", "CPSRMS_expanded_parameters.csv"),
    ("Model 3 — Joint, 2 unified", "Joint_scale_significant_parameters.csv"),
    (
        "Model 4 — Joint, 7 unified",
        "Joint_expanded_partially_unified_parameters.csv",
    ),
]


def numeric(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def formatted(value: str) -> str:
    number = numeric(value)
    if number is None:
        return html.escape(str(value))
    if number == 0:
        return "0"
    if abs(number) < 0.001:
        return f"{number:.3g}"
    return f"{number:.3f}".rstrip("0").rstrip(".")


def read_rows(filename: str) -> list[dict[str, str]]:
    with (RESULTS / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def table(title: str, filename: str) -> str:
    rows = read_rows(filename)
    body: list[str] = []
    for index, row in enumerate(rows):
        name = row.get("Name", "")
        p_value = row.get("Robust p-value", row.get("Robust p-value.", ""))
        p_number = numeric(p_value)
        classes = []
        if p_number is not None and p_number < 0.05:
            classes.append("significant")
        if name == "LOG_MORIKAWA_RATIO":
            classes.append("scale")
        class_attribute = f' class="{" ".join(classes)}"' if classes else ""
        body.append(
            f"<tr{class_attribute}>"
            f"<td>{index}</td>"
            f"<td class=\"parameter\">{html.escape(name)}</td>"
            f"<td>{formatted(row.get('Value', ''))}</td>"
            f"<td>{formatted(row.get('Robust std err.', ''))}</td>"
            f"<td>{formatted(row.get('Robust t-stat.', ''))}</td>"
            f"<td>{formatted(p_value)}</td>"
            "</tr>"
        )
    return f"""
    <section class="model-card">
      <h2>{html.escape(title)}</h2>
      <p class="count">{len(rows)} estimated parameters</p>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Id</th><th>Name</th><th>Value</th><th>Robust std err.</th><th>Robust t-stat.</th><th>Robust p-value</th></tr></thead>
          <tbody>{''.join(body)}</tbody>
        </table>
      </div>
    </section>
    """


def main() -> None:
    independent_cards = "".join(
        table(title, filename) for title, filename in MODELS[:2]
    )
    joint_cards = "".join(table(title, filename) for title, filename in MODELS[2:])
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Final ordered-logit models — side-by-side results</title>
  <style>
    :root {{ color-scheme: light; --border: #aab2bd; --head: #e9eef5; --sig: #e7f6eb; --scale: #e8f2ff; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 24px; background: #f4f6f8; color: #17202a; font-family: Arial, sans-serif; }}
    h1 {{ margin: 0 0 8px; font-size: 24px; }}
    .legend {{ margin: 0 0 20px; color: #52616b; }}
    .comparison-page {{ margin-bottom: 18px; }}
    .page-title {{ margin: 0 0 10px; font-size: 18px; }}
    .models {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; align-items: start; }}
    .model-card {{ min-width: 0; background: white; border: 1px solid #ccd2d9; border-radius: 8px; padding: 14px; box-shadow: 0 2px 7px rgba(20,30,40,.08); }}
    h2 {{ margin: 0; font-size: 17px; }}
    .count {{ margin: 4px 0 10px; color: #68737d; font-size: 13px; }}
    .table-scroll {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font: 12px/1.3 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
    th, td {{ border: 1px solid var(--border); padding: 5px 6px; text-align: right; white-space: nowrap; }}
    th {{ background: var(--head); font-weight: 700; }}
    th:nth-child(2), td.parameter {{ text-align: left; }}
    tr.significant td {{ background: var(--sig); }}
    tr.scale td {{ box-shadow: inset 0 0 0 9999px rgba(215,234,255,.62); }}
    @media (max-width: 1100px) {{ .models {{ grid-template-columns: 1fr; }} }}
    @media print {{
      @page {{ size: A4 landscape; margin: 6mm; }}
      body {{ padding: 0; background: white; }}
      h1 {{ font-size: 16px; margin-bottom: 3px; }}
      .legend {{ font-size: 9px; margin-bottom: 6px; }}
      .comparison-page {{ break-after: page; page-break-after: always; margin: 0; }}
      .comparison-page:last-child {{ break-after: auto; page-break-after: auto; }}
      .page-title {{ font-size: 12px; margin-bottom: 5px; }}
      .models {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }}
      .model-card {{ box-shadow: none; padding: 7px; break-inside: avoid; }}
      h2 {{ font-size: 11px; }}
      .count {{ font-size: 8px; margin: 2px 0 5px; }}
      table {{ table-layout: auto; font-size: 6.5px; line-height: 1.15; }}
      th, td {{ padding: 1.5px 2px; }}
    }}
  </style>
</head>
<body>
  <h1>Final ordered-logit model results</h1>
  <p class="legend">Green rows are significant at 5%. Blue marks the estimated Morikawa scale parameter.</p>
  <main>
    <section class="comparison-page">
      <h2 class="page-title">Independent models</h2>
      <div class="models">{independent_cards}</div>
    </section>
    <section class="comparison-page">
      <h2 class="page-title">Joint models</h2>
      <div class="models">{joint_cards}</div>
    </section>
  </main>
</body>
</html>
"""
    OUTPUT.write_text(document, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
