#!/usr/bin/env python3
"""Wrapper — runs the self-contained joint model script."""

from __future__ import annotations

import sys
from pathlib import Path

FINAL_MODELS = Path(__file__).resolve().parent
if str(FINAL_MODELS) not in sys.path:
    sys.path.insert(0, str(FINAL_MODELS))

from fit_joint_final_standalone import main  # noqa: E402

if __name__ == "__main__":
    main()
