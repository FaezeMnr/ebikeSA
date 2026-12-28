#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

FINAL_MODELS = Path(__file__).resolve().parent
if str(FINAL_MODELS) not in sys.path:
    sys.path.insert(0, str(FINAL_MODELS))

from fit_cpsrms_final_standalone import main

if __name__ == "__main__":
    main()
