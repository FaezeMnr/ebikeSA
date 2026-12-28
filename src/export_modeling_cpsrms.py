#!/usr/bin/env python3
"""Export slim CPSRMS and NEISS CSVs for severity modeling."""

from __future__ import annotations

import argparse

from modeling_columns import DEFAULT_OUTPUTS, DEFAULT_SOURCES, export_modeling_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=("CPSRMS", "NEISS", "both"),
        default="both",
        help="Which dataset to export (default: both)",
    )
    args = parser.parse_args()

    sources = ("CPSRMS", "NEISS") if args.source == "both" else (args.source,)
    for source in sources:
        out = export_modeling_dataset(source)
        print(f"{source}: {len(out)} rows -> {DEFAULT_OUTPUTS[source]}")


if __name__ == "__main__":
    main()
