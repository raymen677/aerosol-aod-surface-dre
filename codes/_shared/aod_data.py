"""Global Delta AOD: one data directory, one M-2023 baseline, 12 equal months.

Spatial means weight each grid cell by the cosine of its centre latitude.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import xarray as xr

from archive_runtime import DATA
PROJECT_ROOT = DATA
DATA_ROOT = PROJECT_ROOT / "data_aod"
BASE_SCENARIO = "m"
BASE_YEAR = 2023
BASE_RELATIVE = Path(BASE_SCENARIO) / f"aod_{BASE_SCENARIO}_{BASE_YEAR}.nc"
BASE_FILE = DATA_ROOT / BASE_RELATIVE
YEARS = tuple(range(2030, 2101, 10))
SCENARIOS = ("h", "hl", "m", "ml", "l", "ln", "vl")
SOURCE_SCENARIOS = ("h", "m", "l")
SOURCE_REGIONS = ("europe", "north_america", "east_asia", "other_regions")


def find_data_root(start=None):
    start = Path(start if start is not None else PROJECT_ROOT).expanduser().resolve()
    # Accept a project, a figure subdirectory, or the data directory itself.
    for parent in (start, *start.parents):
        candidate = parent if parent.name == "data_aod" else parent / "data_aod"
        if candidate.is_dir():
            if (candidate / BASE_RELATIVE).is_file():
                return candidate
            raise FileNotFoundError(candidate / BASE_RELATIVE)
    raise FileNotFoundError(f"Cannot locate data_aod/{BASE_RELATIVE} from {start}")


def load_monthly(path, variables):
    variables = tuple(variables)
    with xr.open_dataset(path) as source:
        if source.sizes.get("time") != 12:
            raise ValueError(f"Expected all 12 monthly fields: {path}")
        np.testing.assert_array_equal(source.time.dt.month.values, np.arange(1, 13))
        for variable in variables:
            if source[variable].dims != ("time", "lat", "lon"):
                raise ValueError(f"Unexpected dimensions: {path}: {variable}")
            if source[variable].attrs.get("units") != "1":
                raise ValueError(f"Unexpected AOD units: {path}: {variable}")
        result = source[list(variables)].astype("float64").load()
    for variable in variables:
        if not np.isfinite(result[variable].values).all():
            raise ValueError(f"Nonfinite monthly input: {path}: {variable}")
    return result


def cell_area_weights(field):
    """Weight each longitude equally and each latitude by cos(lat in radians)."""
    lat = np.asarray(field.lat.values, dtype=np.float64)
    weights = xr.DataArray(np.cos(np.deg2rad(lat)), dims="lat", coords={"lat": field.lat})
    return xr.broadcast(weights, field.lon)[0]


def annual_mean(field):
    """Give each of the twelve validated monthly fields weight 1/12."""
    if field.sizes.get("time") != 12:
        raise ValueError("Expected twelve monthly fields")
    return field.mean("time", skipna=False)


def global_annual_mean(field):
    return global_mean(annual_mean(field))


@lru_cache(maxsize=16)
def _baseline(data_root, variables):
    return load_monthly(Path(data_root) / BASE_RELATIVE, variables)


def annual_delta(path, variables=("RadAOD550nm_PM",), data_root=DATA_ROOT):
    """Subtract matching months in float64, then take a 12-month arithmetic mean."""
    variables = tuple(variables)
    baseline = _baseline(str(Path(data_root).resolve()), variables)
    experiment = load_monthly(path, variables)
    experiment, aligned_base = xr.align(experiment, baseline, join="exact")
    result = annual_mean(experiment - aligned_base)
    result.attrs.update({"quantity": "scenario minus Base(M-2023)",
                         "annual_average": "12 equally weighted monthly differences",
                         "study_domain": "global"})
    return result


def global_mean(field):
    return field.weighted(cell_area_weights(field)).mean(("lat", "lon"), skipna=False)


def experiment_file(region, scenario, year, data_root=DATA_ROOT):
    data_root = Path(data_root)
    if region == "all":
        path = data_root / scenario / f"aod_{scenario}_{year}.nc"
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    folder_region = "other" if region in ("other", "other_regions") else region
    if folder_region == "north_america":
        prefixes = ("north_america", "noth_america")
    elif folder_region == "other":
        prefixes = ("other", "other_regions")
    else:
        prefixes = (folder_region,)
    candidates = [data_root / f"aod_{folder_region}_{scenario}" / f"{prefix}_{scenario}_{year}_aod.nc" for prefix in prefixes]
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise ValueError(f"Expected one source experiment for {region}/{scenario}/{year}: {found}")
    return found[0]
