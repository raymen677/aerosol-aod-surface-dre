"""Figure S5. MERRA-2 total and component AOD spatial comparisons.

Rebuild the matched MERRA-2 and model fields from the evaluation inputs.

Run from the archive root with python codes/supplementary/figs5_merra2_spatial.py
Default output stem is figures/supplementary/figs5_merra2_spatial.
"""
from __future__ import annotations

# Resolve all inputs and outputs relative to this archive, from any directory.
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "_shared"))
from archive_runtime import ROOT as ARCHIVE_ROOT, DATA, FIGURES, export_dpi

import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
from conservative_regrid import cosine_weights
import pandas as pd
import xarray as xr

from conservative_regrid import (
    conservative_area_average as _conservative_area_average,
    grid_cell_area_weights as _shared_grid_cell_area_weights,
)
from validation_common import (
    metrics_frame,
    normalize_longitudes,
    plot_scatter_panels,
    plot_spatial_panels,
    valid_point_table,
)

COMPONENTS = OrderedDict([
    ("Total AOD", {"model": "RadAOD550nm_PM", "obs": "TOTEXTTAU"}),
    ("Dust", {"model": "RadAOD550nm_DU", "obs": "DUEXTTAU"}),
    ("Sea salt", {"model": "RadAOD550nm_SS", "obs": "SSEXTTAU"}),
    ("Organic carbon", {"model": "RadAOD550nm_OA", "obs": "OCEXTTAU"}),
    ("Black carbon", {"model": "RadAOD550nm_BC", "obs": "BCEXTTAU"}),
    ("Sulfate", {"model": "RadAOD550nm_SU", "obs": "SUEXTTAU"}),
])


def common_month_indices(
    model_time, obs_time, year: int
) -> tuple[np.ndarray, np.ndarray, list[pd.Period]]:
    """Return indices for the exact common calendar months in ``year``.

    The MERRA-2 file is not guaranteed to be chronologically ordered, so the
    matching is done by calendar period rather than by array position.
    """
    model_period = pd.DatetimeIndex(model_time).to_period("M")
    obs_period = pd.DatetimeIndex(obs_time).to_period("M")
    common = sorted(
        set(model_period[model_period.year == year])
        & set(obs_period[obs_period.year == year])
    )
    if not common:
        raise ValueError(f"No common model/MERRA-2 months found for {year}")

    def one_index(periods: pd.PeriodIndex, period: pd.Period) -> int:
        matches = np.flatnonzero(periods == period)
        if matches.size != 1:
            raise ValueError(
                f"Expected one record for {period}, found {matches.size}; "
                "duplicate monthly records cannot be paired unambiguously"
            )
        return int(matches[0])

    midx = np.array([one_index(model_period, period) for period in common], dtype=int)
    oidx = np.array([one_index(obs_period, period) for period in common], dtype=int)
    return midx, oidx, common


def area_average_to_model_grid(
    native: xr.DataArray,
    model_lat: np.ndarray,
    model_lon: np.ndarray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Conservatively aggregate monthly MERRA-2 fields to model 4 x 5 cells.

    Exact spherical source/target overlap areas are used.  A native MERRA-2
    pixel crossing a target boundary is split between all affected model cells;
    it is never assigned wholesale by nearest centre.  The coverage field is
    finite MERRA-2 overlap area divided by full target-cell area.
    """
    if set(native.dims) != {"time", "lat", "lon"}:
        raise ValueError(
            f"MERRA-2 field must have exactly time/lat/lon dimensions; got {native.dims}"
        )
    return _conservative_area_average(
        native,
        model_lat,
        model_lon,
        field_name="MERRA2_monthly_mean_on_model_grid",
        coverage_name="MERRA2_monthly_valid_area_fraction_on_model_grid",
    )


def model_grid_area_weights(
    full_model_lat: np.ndarray,
    full_model_lon: np.ndarray,
    selected_lat: np.ndarray,
    selected_lon: np.ndarray,
) -> xr.DataArray:
    """Return exact spherical areas for selected native model grid cells."""
    full_model_lat = np.asarray(full_model_lat, dtype=float)
    full_model_lon = normalize_longitudes(full_model_lon)
    selected_lat = np.asarray(selected_lat, dtype=float)
    selected_lon = normalize_longitudes(selected_lon)

    full_area = _shared_grid_cell_area_weights(full_model_lat, full_model_lon)
    lat_lookup = {round(float(value), 10): index for index, value in enumerate(full_model_lat)}
    lon_lookup = {round(float(value), 10): index for index, value in enumerate(full_model_lon)}
    try:
        lat_indices = np.array(
            [lat_lookup[round(float(value), 10)] for value in selected_lat], dtype=int
        )
        lon_indices = np.array(
            [lon_lookup[round(float(value), 10)] for value in selected_lon], dtype=int
        )
    except KeyError as exc:
        raise ValueError("Selected coordinates are not on the full model grid") from exc

    area = full_area[np.ix_(lat_indices, lon_indices)]
    return xr.DataArray(
        area,
        dims=("lat", "lon"),
        coords={"lat": selected_lat, "lon": selected_lon},
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DATA / "data_aod/m/aod_m_2023.nc")
    parser.add_argument("--merra2", type=Path, default=(DATA / "evaluation" / "raw" / "DATA_MERRA2_MONTHLY.nc"))
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--lat-min", type=float, default=-90.0)
    parser.add_argument(
        "--min-monthly-spatial-coverage",
        type=float,
        default=1.0,
        help=(
            "Minimum finite MERRA-2 source-area fraction required in every "
            "month (default: 1.0; incomplete source cells are discarded)"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=(FIGURES / "supplementary" / "derived" / "figs5_merra2_spatial"))
    return parser.parse_args()


def write_method_file(
    args: argparse.Namespace, common: list[pd.Period]
) -> None:
    text = f"""MERRA-2 validation method
==========================

1. GEOS-Chem and MERRA-2 monthly data are paired by calendar month for
   {args.year} ({len(common)} common months: {common[0]} to {common[-1]}).
2. MERRA-2 is remapped from its native 0.5 x 0.625 degree grid to the full
   GEOS-Chem grid separately for every common month.
3. The remapping is a conservative spherical-area average. Exact source/target
   cell overlaps are used, including pixels split by a 4 x 5 degree model-grid
   boundary. The finite source-area fraction is retained for QC.
4. A model grid-cell/month is valid only when both products are finite and
   non-negative and the MERRA-2 finite source-area fraction is at least
   {args.min_monthly_spatial_coverage:.0%}.
5. A grid cell is retained only when it is valid in every common month.  Thus,
   a missing month in either product removes that cell from the comparison.
6. The retained monthly values are averaged with equal weight over the common
   monthly records at each grid cell.
7. The same complete-month point table is used by the scatter and Robinson
   plots.  Each point also carries its cos(latitude) weight.
8. Reported NMB, RMSE, regression slope and Pearson R are area-weighted by
   the target model-cell area, not simple unweighted point averages.
9. Bias is model minus MERRA-2. No value-based outlier removal is applied.
10. Spatial-figure columns are GEOS-Chem (model), MERRA-2 (reference), and
    GEOS-Chem minus MERRA-2, from left to right.
11. Figures use a 170 mm final double-column width. The six-component spatial
    and scatter figures are respectively 216 mm and 212 mm high. Text is
    6 pt (7 pt for headings/panel letters), with embedded TrueType PDF fonts.
12. PNG previews and uncompressed CMYK TIFF submission copies are 600 dpi.
    PDFs retain vector text/lines and 600 dpi rasterized data artists. Canvas
    dimensions are preserved without tight cropping. TIFF conversion is not
    ICC-profiled press proofing; inspect the CMYK file before submission.
13. Spatial statistics sit between each third-column map and its colorbar:
    N and R on the first line, NMB and RMSE on the second line.
"""
    (args.output_dir / "validation_method.txt").write_text(text, encoding="utf-8")
    caption = (
        f"Spatial distributions of {args.year} mean aerosol optical depth (AOD) "
        "at 550 nm from GEOS-Chem (left column) and the MERRA-2 reanalysis "
        "(middle column), and their differences (GEOS-Chem minus MERRA-2; "
        "right column). Rows show total AOD, dust, sea salt, organic carbon, "
        "black carbon, and sulfate, respectively. MERRA-2 monthly fields "
        "are conservatively remapped to the native GEOS-Chem 4 degrees by "
        "5 degrees grid before averaging over the calendar months common "
        "to both datasets. Only grid cells with valid paired values in every "
        "common month are retained. The first two columns share a color scale "
        "within each row; the difference maps use a diverging color scale "
        "centered on zero. Statistics between each difference map and its "
        "colorbar report the number of valid grid-cell pairs "
        "(N), Pearson correlation (R), normalized mean bias (NMB), and root "
        "mean square error (RMSE); R, NMB, and RMSE are weighted by spherical "
        "model grid-cell area. Maps are displayed in the Robinson projection.\n"
    )
    (args.output_dir / f"spatial_time_mean_robinson_{args.year}_caption.txt").write_text(
        caption, encoding="utf-8"
    )


def plot_merra2_figures(panels, output_dir, year):
    plot_spatial_panels(
        panels, FIGURES / "supplementary" / "figs5_merra2_spatial",
        column_order=("model", "obs", "bias"),
        column_titles=("Model", "MERRA-2", "Model \u2212 MERRA-2"),
        grl=True, metrics_below_maps=True, parenthesized_labels=True,
    )



def main() -> None:
    args = parse_args()
    if not 0.0 < args.min_monthly_spatial_coverage <= 1.0:
        raise ValueError("--min-monthly-spatial-coverage must be in (0, 1]")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_vars = [meta["model"] for meta in COMPONENTS.values()]
    obs_vars = [meta["obs"] for meta in COMPONENTS.values()]

    with xr.open_dataset(args.model) as ds_model, xr.open_dataset(args.merra2) as ds_obs:
        missing_model = [name for name in model_vars if name not in ds_model]
        missing_obs = [name for name in obs_vars if name not in ds_obs]
        if missing_model or missing_obs:
            raise KeyError(
                f"Missing model variables {missing_model}; "
                f"missing MERRA-2 variables {missing_obs}"
            )

        midx, oidx, common = common_month_indices(
            ds_model.time.values, ds_obs.time.values, args.year
        )

        # The files use different timestamps for the same calendar month
        # (GEOS-Chem at 00:00, MERRA-2 at 00:30).  Replace both time
        # coordinates with the common calendar-month labels before any
        # xarray arithmetic; otherwise label alignment would create an empty
        # time intersection and falsely report zero valid months.
        paired_time = np.asarray(
            [period.to_timestamp() for period in common], dtype="datetime64[ns]"
        )
        model_monthly_full = (
            ds_model[model_vars]
            .isel(time=midx)
            .load()
            .assign_coords(
                time=paired_time,
                lon=normalize_longitudes(ds_model.lon.values),
            )
            .sortby("lat")
            .sortby("lon")
        )
        obs_native = (
            ds_obs[obs_vars]
            .isel(time=oidx)
            .load()
            .assign_coords(
                time=paired_time,
                lon=normalize_longitudes(ds_obs.lon.values),
            )
            .sortby("lat")
            .sortby("lon")
        )

    full_model_lat = np.asarray(model_monthly_full.lat.values, dtype=float)
    full_model_lon = np.asarray(model_monthly_full.lon.values, dtype=float)
    selected_model = model_monthly_full.sel(lat=slice(args.lat_min, 90.0))
    selected_lat = np.asarray(selected_model.lat.values, dtype=float)
    selected_lon = np.asarray(selected_model.lon.values, dtype=float)
    if selected_lat.size == 0 or selected_lon.size == 0:
        raise ValueError("The requested latitude domain contains no model grid cells")

    # MERRA-2 is remapped on the full grid before applying the plotting domain,
    # preventing source pixels outside --lat-min from being folded into the
    # first retained model row.
    merra_fields: dict[str, xr.DataArray] = {}
    merra_coverages: dict[str, xr.DataArray] = {}
    for variable in obs_vars:
        native = obs_native[variable].where(obs_native[variable] >= 0.0)
        mean_on_full, coverage_on_full = area_average_to_model_grid(
            native, full_model_lat, full_model_lon
        )
        merra_fields[variable] = mean_on_full.sel(lat=slice(args.lat_min, 90.0))
        merra_coverages[variable] = coverage_on_full.sel(
            lat=slice(args.lat_min, 90.0)
        )

    model_monthly = selected_model
    model_area = xr.DataArray(cosine_weights(selected_lat, selected_lon),
                              coords={"lat": selected_lat, "lon": selected_lon}, dims=("lat", "lon"))
    lon2d, lat2d = np.meshgrid(selected_lon, selected_lat)

    panels = []
    all_tables = []
    matched = xr.Dataset(coords={"lat": selected_lat, "lon": selected_lon})
    matched["model_cell_area_weight"] = model_area.astype("float32")
    matched["model_cell_area_weight"].attrs.update({
        "long_name": "cos(latitude) weight",
        "weight_definition": "cos(latitude in radians)",
        "relative_units": "dimensionless",
    })
    for key, meta in COMPONENTS.items():
        mod_monthly = model_monthly[meta["model"]]
        obs_monthly = merra_fields[meta["obs"]]
        coverage_monthly = merra_coverages[meta["obs"]]

        valid_month = (
            np.isfinite(mod_monthly)
            & np.isfinite(obs_monthly)
            & (mod_monthly >= 0.0)
            & (obs_monthly >= 0.0)
            & np.isfinite(coverage_monthly)
            & (coverage_monthly >= args.min_monthly_spatial_coverage - 1.0e-12)
        )
        valid_month_count = valid_month.sum("time").astype("int16")
        complete_month_support = valid_month.all("time")

        # No skipna=True here: a missing monthly value must not silently turn
        # into a shorter time mean.  The complete-month mask is applied after
        # the strict mean so only fully matched grid cells survive.
        mod_time_mean = mod_monthly.mean("time", skipna=False).where(
            complete_month_support
        )
        obs_time_mean = obs_monthly.mean("time", skipna=False).where(
            complete_month_support
        )
        mean_spatial_coverage = coverage_monthly.where(valid_month).mean(
            "time", skipna=True
        )

        final_mask = np.asarray(complete_month_support.values, dtype=bool)
        final_mask &= np.isfinite(mod_time_mean.values)
        final_mask &= np.isfinite(obs_time_mean.values)
        final_mask &= (mod_time_mean.values >= 0.0)
        final_mask &= (obs_time_mean.values >= 0.0)

        points = valid_point_table(
            obs_time_mean.values,
            mod_time_mean.values,
            lon2d,
            lat2d,
            extra_mask=final_mask,
        )
        ilat, ilon = np.indices(mod_time_mean.shape)
        points.insert(0, "mean_MERRA2_valid_area_fraction", mean_spatial_coverage.values[final_mask])
        points.insert(0, "valid_month_count", valid_month_count.values[final_mask])
        points.insert(0, "area_weight", model_area.values[final_mask])
        points.insert(0, "ilon", ilon[final_mask].ravel())
        points.insert(0, "ilat", ilat[final_mask].ravel())
        points.insert(0, "spatial_regridding", "conservative spherical-area average")
        points.insert(0, "target_grid", "GEOS-Chem 4x5")
        points.insert(0, "dataset", key)
        all_tables.append(points)
        panels.append({
            "label": key,
            "points": points,
            "unit": "",
            "field_label": r"AOD$_{550}$",
        })

        short = meta["obs"].replace("EXTTAU", "") or "TOTAL"
        matched[f"MERRA2_{short}_time_mean"] = obs_time_mean.astype("float32")
        matched[f"model_{short}_time_mean"] = mod_time_mean.astype("float32")
        matched[f"model_minus_MERRA2_{short}"] = (
            mod_time_mean - obs_time_mean
        ).astype("float32")
        matched[f"{short}_valid_month_count"] = valid_month_count
        matched[f"{short}_mean_MERRA2_valid_area_fraction"] = (
            mean_spatial_coverage.astype("float32")
        )
        matched[f"{short}_complete_month_support"] = complete_month_support.astype(
            "uint8"
        )

    point_table = pd.concat(all_tables, ignore_index=True)
    metrics = metrics_frame(panels)
    point_table.to_csv(
        args.output_dir / f"time_mean_validation_points_{args.year}.csv", index=False
    )
    metrics.to_csv(
        args.output_dir / f"validation_metrics_{args.year}.csv",
        index=False,
        float_format="%.8g",
    )

    matched.attrs.update({
        "year": args.year,
        "target_grid": "GEOS-Chem native global 4 x 5 degree grid",
        "target_grid_dimensions": f"{selected_lat.size} latitude x {selected_lon.size} longitude",
        "latitude_domain": (
            "global (-90 to 90 degrees latitude)"
            if args.lat_min <= -90
            else f"{args.lat_min:g} to 90 degrees north"
        ),
        "common_months": ", ".join(str(period) for period in common),
        "temporal_aggregation": (
            "equal-weight mean over common monthly records; grid cells with "
            "any missing month are excluded"
        ),
        "spatial_pairing": (
            "MERRA-2 native 0.5 x 0.625 degree fields conservatively area-averaged "
            "to the GEOS-Chem 4 x 5 degree grid separately for every common month"
        ),
        "minimum_monthly_MERRA2_finite_source_area_fraction": args.min_monthly_spatial_coverage,
        "metrics": "area-weighted by cos(latitude)",
        "point_support": "only cells finite in both products for every common month",
        "outlier_filter": "none; filtering is based only on complete temporal support and physical non-negative AOD",
    })
    matched.to_netcdf(
        args.output_dir / f"time_mean_matched_fields_{args.year}.nc"
    )
    write_method_file(args, common)

    plot_merra2_figures(panels, args.output_dir, args.year)

    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        f"Common months: {len(common)}; complete-month, area-weighted "
        f"component-points: {len(point_table):,}"
    )
    print("MERRA-2 spatial matching: exact conservative area average on the model 4 x 5 grid")
    print("Spatial metrics: spherical model-cell-area weighted")
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
