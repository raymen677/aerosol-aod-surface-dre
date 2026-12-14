"""Locate the common DRE inputs and calculate global grid-cell weights."""
from pathlib import Path

import numpy as np


from archive_runtime import DATA
PROJECT_ROOT = DATA
DATA_ROOT = PROJECT_ROOT / "data_dre"
BASELINE = DATA_ROOT / "m" / "dre_m_2023.nc"
PREFIXES = {
    "europe": ("europe",),
    "east_asia": ("east_asia",),
    "north_america": ("north_america", "noth_america"),
    "other": ("other", "other_regions"),
    "other_regions": ("other", "other_regions"),
}


def find_data_root(start=None):
    """Accept a project, figure folder, or the data_dre directory itself."""
    origin = Path(start).expanduser().resolve() if start is not None else PROJECT_ROOT
    for parent in (origin, *origin.parents):
        for candidate in (parent / "data_dre", parent):
            if (candidate / "m" / "dre_m_2023.nc").is_file():
                return candidate
    raise FileNotFoundError(f"Cannot locate data_dre/m/dre_m_2023.nc from {origin}")


def source_file(region, scenario, year, data_root=DATA_ROOT):
    """Resolve exactly one filename, including the supplied noth_america spelling."""
    data_root = Path(data_root)
    if region == "all":
        candidates = [data_root / scenario / f"dre_{scenario}_{year}.nc"]
    else:
        folder_region = "other" if region in ("other", "other_regions") else region
        folder = data_root / f"dre_{folder_region}_{scenario}"
        candidates = [folder / f"{prefix}_{scenario}_{year}_dre.nc"
                      for prefix in PREFIXES[region]]
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one input for {region}/{scenario}/{year}: {found}")
    return found[0]


def global_cell_weights(lat, lon):
    """Give every longitude the same weight at each latitude centre."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon)
    if lat.ndim != 1 or lon.ndim != 1 or not np.all(np.abs(lat) < 90):
        raise ValueError("Expected 1-D model grid centres inside the poles")
    return np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], (lat.size, lon.size))


def equal_month_weights(dates):
    """Return equal weights after verifying January to December of meteorological year 2023."""
    if [(d.year, d.month) for d in dates] != [(2023, m) for m in range(1, 13)]:
        raise ValueError("Expected January to December 2023 in order")
    return np.full(12, 1.0 / 12, dtype=np.float64)


def annual_field(field):
    """Equal-month mean of an xarray DataArray or Dataset."""
    time = field["time"]
    if not np.all(time.dt.year.values == 2023) or not np.array_equal(time.dt.month.values, np.arange(1, 13)):
        raise ValueError("Expected January to December 2023 in order")
    return field.mean("time", skipna=False)
