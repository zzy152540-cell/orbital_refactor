"""Frozen-runtime defaults for the headless Party-A estimator."""

from pathlib import Path
import os
import sys


os.environ.setdefault("MPLBACKEND", "Agg")
if "MPLCONFIGDIR" not in os.environ:
    cache = Path(sys.executable).resolve().parent / ".matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
