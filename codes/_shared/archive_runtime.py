"""Portable paths and local map resources shared by the figure scripts."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FIGURES = Path(os.environ.get("GRL_OUTPUT_DIR", str(ROOT / "figures"))).expanduser().resolve()
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import cartopy
cartopy.config["pre_existing_data_dir"] = DATA / "geography"
cartopy.config["data_dir"] = DATA / "geography"

def export_dpi(default=600):
    value = int(os.environ.get("GRL_DPI", str(default)))
    if value < 72:
        raise ValueError("GRL_DPI must be at least 72")
    return value
