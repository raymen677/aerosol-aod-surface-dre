"""Figure S3. MODIS spatial comparison.

Rebuild the matched MODIS and model fields from the evaluation inputs.

Run from the archive root with python codes/supplementary/figs3_modis_spatial.py
Default output stem is figures/supplementary/figs3_modis_spatial.
"""
from __future__ import annotations

# Resolve all inputs and outputs relative to this archive, from any directory.
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "_shared"))
from archive_runtime import ROOT as ARCHIVE_ROOT, DATA, FIGURES, export_dpi

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
import cartopy.crs as ccrs
import numpy as np
from conservative_regrid import cosine_weights
import pandas as pd
from PIL import Image
import xarray as xr

from conservative_regrid import (
    conservative_area_average as _conservative_area_average,
    grid_cell_area_weights as _shared_grid_cell_area_weights,
)
from validation_common import (
    BIAS_CMAP,
    FIELD_CMAP,
    FIT_COLOR,
    MODEL_4X5_LAT_EDGES,
    MODEL_4X5_LON_EDGES,
    OBS_COLOR,
    ONE_TO_ONE_COLOR,
    _scatter_limits,
    _setup_robinson_axis,
    metric_text,
    metrics_for_table,
    metrics_frame,
    model_4x5_field,
    normalize_longitudes,
    valid_point_table,
)

EARTH_RADIUS_KM = 6371.0088

# Set dimensions at the intended print size, rather than shrinking a large
# canvas in the manuscript (which would also shrink the text and linework).
SPATIAL_FIGURE_WIDTH_MM = 170.0
SPATIAL_FIGURE_HEIGHT_MM = 60.0
SCATTER_FIGURE_WIDTH_MM = 85.0
SCATTER_FIGURE_HEIGHT_MM = 85.0
EXPORT_DPI = export_dpi(600)
BASE_FONT_SIZE = 8.0
TITLE_FONT_SIZE = 9.0
PANEL_FONT_SIZE = 10.0
PUBLICATION_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": BASE_FONT_SIZE,
    "axes.labelsize": BASE_FONT_SIZE,
    "axes.titlesize": TITLE_FONT_SIZE,
    "axes.linewidth": 0.65,
    "xtick.labelsize": BASE_FONT_SIZE,
    "ytick.labelsize": BASE_FONT_SIZE,
    "legend.fontsize": BASE_FONT_SIZE,
    "legend.frameon": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": None,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
}


def common_month_indices(
    model_time, obs_time, year: int
) -> tuple[np.ndarray, np.ndarray, list[pd.Period]]:
    """Return unique monthly records shared by both datasets in ``year``."""

    def lookup(time_values, label: str) -> dict[pd.Period, int]:
        periods = pd.DatetimeIndex(time_values).to_period("M")
        selected = np.flatnonzero(periods.year == year)
        year_periods = periods[selected]
        duplicated = year_periods[year_periods.duplicated(keep=False)]
        if len(duplicated):
            duplicate_text = ", ".join(str(item) for item in sorted(set(duplicated)))
            raise ValueError(f"Duplicate {label} monthly records for {duplicate_text}")
        return {period: int(index) for period, index in zip(year_periods, selected)}

    model_lookup = lookup(model_time, "model")
    obs_lookup = lookup(obs_time, "MODIS")
    common = sorted(set(model_lookup) & set(obs_lookup))
    if not common:
        raise ValueError(f"No common model/MODIS months found for {year}")
    midx = np.array([model_lookup[period] for period in common], dtype=int)
    oidx = np.array([obs_lookup[period] for period in common], dtype=int)
    return midx, oidx, common


def _latitude_bounds(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Infer latitude bounds and return them with the center sort order.

    GEOS-Chem's global 4 x 5 grid has 2-degree polar boxes, so midpoint bounds
    between adjacent centers are not correct there.  For a global grid we use
    the defining relation that each center is the midpoint of its two bounds,
    starting at -90 degrees.  A midpoint fallback is retained for non-global
    inputs.
    """
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 1 or centers.size == 0 or not np.all(np.isfinite(centers)):
        raise ValueError("Latitude coordinates must be a finite one-dimensional array")
    order = np.argsort(centers)
    sorted_centers = centers[order]
    if np.any(np.diff(sorted_centers) <= 0.0):
        raise ValueError("Latitude coordinates must be unique")

    global_bounds = np.empty(sorted_centers.size + 1, dtype=float)
    global_bounds[0] = -90.0
    for index, center in enumerate(sorted_centers):
        global_bounds[index + 1] = 2.0 * center - global_bounds[index]
    is_global = (
        np.isclose(global_bounds[-1], 90.0, atol=1.0e-6)
        and np.all(np.diff(global_bounds) > 0.0)
        and np.all(sorted_centers > global_bounds[:-1])
        and np.all(sorted_centers < global_bounds[1:])
    )
    if is_global:
        global_bounds[0], global_bounds[-1] = -90.0, 90.0
        return global_bounds, order

    bounds = np.empty(sorted_centers.size + 1, dtype=float)
    if sorted_centers.size == 1:
        bounds[:] = (-90.0, 90.0)
    else:
        bounds[1:-1] = 0.5 * (sorted_centers[:-1] + sorted_centers[1:])
        bounds[0] = sorted_centers[0] - (bounds[1] - sorted_centers[0])
        bounds[-1] = sorted_centers[-1] + (sorted_centers[-1] - bounds[-2])
        bounds = np.clip(bounds, -90.0, 90.0)
    if np.any(np.diff(bounds) <= 0.0):
        raise ValueError("Could not infer valid latitude bounds")
    return bounds, order


def _periodic_longitude_intervals(
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return continuous 0-360-periodic cell intervals and center sort order."""
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 1 or centers.size == 0 or not np.all(np.isfinite(centers)):
        raise ValueError("Longitude coordinates must be a finite one-dimensional array")
    wrapped = np.mod(centers, 360.0)
    order = np.argsort(wrapped)
    sorted_centers = wrapped[order]
    if np.any(np.diff(sorted_centers) <= 1.0e-10):
        raise ValueError("Longitude coordinates must be unique modulo 360 degrees")

    edges = np.empty(sorted_centers.size + 1, dtype=float)
    if sorted_centers.size == 1:
        edges[:] = (sorted_centers[0] - 180.0, sorted_centers[0] + 180.0)
    else:
        edges[0] = 0.5 * (sorted_centers[-1] - 360.0 + sorted_centers[0])
        edges[1:-1] = 0.5 * (sorted_centers[:-1] + sorted_centers[1:])
        edges[-1] = edges[0] + 360.0
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("Could not infer valid periodic longitude bounds")
    return edges, order


def _latitude_overlap_matrix(
    source_lat: np.ndarray, target_lat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Spherical meridional overlap factors, sin(phi_north)-sin(phi_south)."""
    source_bounds, source_order = _latitude_bounds(source_lat)
    target_bounds, target_order = _latitude_bounds(target_lat)
    sorted_overlap = np.zeros((target_order.size, source_order.size), dtype=float)
    for target_index in range(target_order.size):
        south = np.maximum(target_bounds[target_index], source_bounds[:-1])
        north = np.minimum(target_bounds[target_index + 1], source_bounds[1:])
        good = north > south
        sorted_overlap[target_index, good] = (
            np.sin(np.deg2rad(north[good])) - np.sin(np.deg2rad(south[good]))
        )

    overlap = np.zeros_like(sorted_overlap)
    overlap[np.ix_(target_order, source_order)] = sorted_overlap
    target_factor_sorted = (
        np.sin(np.deg2rad(target_bounds[1:]))
        - np.sin(np.deg2rad(target_bounds[:-1]))
    )
    target_factor = np.empty_like(target_factor_sorted)
    target_factor[target_order] = target_factor_sorted
    return overlap, target_factor


def _longitude_overlap_matrix(
    source_lon: np.ndarray, target_lon: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Periodic zonal overlap widths in radians."""
    source_edges, source_order = _periodic_longitude_intervals(source_lon)
    target_edges, target_order = _periodic_longitude_intervals(target_lon)
    sorted_overlap = np.zeros((target_order.size, source_order.size), dtype=float)
    for target_index in range(target_order.size):
        target_west = target_edges[target_index]
        target_east = target_edges[target_index + 1]
        for source_index in range(source_order.size):
            source_west = source_edges[source_index]
            source_east = source_edges[source_index + 1]
            overlap_degrees = 0.0
            for shift in (-360.0, 0.0, 360.0):
                overlap_degrees += max(
                    0.0,
                    min(target_east, source_east + shift)
                    - max(target_west, source_west + shift),
                )
            sorted_overlap[target_index, source_index] = np.deg2rad(overlap_degrees)

    overlap = np.zeros_like(sorted_overlap)
    overlap[np.ix_(target_order, source_order)] = sorted_overlap
    target_width_sorted = np.deg2rad(np.diff(target_edges))
    target_width = np.empty_like(target_width_sorted)
    target_width[target_order] = target_width_sorted
    return overlap, target_width


def grid_cell_area_weights(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Exact spherical grid-cell areas on a unit sphere (steradians)."""
    return _shared_grid_cell_area_weights(lat, lon)


def area_average_to_model_grid(
    native: xr.DataArray,
    model_lat: np.ndarray,
    model_lon: np.ndarray,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Conservatively area-average one fine-resolution field to 4 x 5 degrees.

    Exact spherical source/target overlap areas are used, so source pixels cut
    by a GEOS-Chem boundary are split between target cells.  The returned
    coverage is finite source area divided by the full target-cell area.
    """
    if set(native.dims) != {"lat", "lon"}:
        raise ValueError(
            "area_average_to_model_grid expects exactly one 2-D lat/lon field"
        )
    return _conservative_area_average(
        native,
        model_lat,
        model_lon,
        field_name="MODIS_monthly_AOD_550_on_model_grid",
        coverage_name="MODIS_monthly_valid_area_fraction",
    )


def model_year_time_mean(
    monthly: xr.DataArray, year: int
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """equal-month mean of all valid model months, with no MODIS mask.

    Return the complete display field, valid month count, and valid day count.
    Only the model's own nonfinite/negative values are excluded.  This mean
    must never replace the paired-month model mean in validation statistics.
    """
    if set(monthly.dims) != {"time", "lat", "lon"}:
        raise ValueError("Model monthly AOD must have time, lat, and lon dimensions")
    periods = pd.DatetimeIndex(monthly.time.values).to_period("M")
    selected = np.flatnonzero(periods.year == year)
    if selected.size == 0:
        raise ValueError(f"No model months found for {year}")
    if periods[selected].duplicated().any():
        raise ValueError(f"Duplicate model monthly records for {year}")
    field = monthly.isel(time=selected).transpose("time", "lat", "lon")
    valid = np.isfinite(field) & (field >= 0.0)
    days = xr.DataArray(
        pd.DatetimeIndex(field.time.values).days_in_month.astype(float),
        dims="time", coords={"time": field.time.values},
    )
    month_count = valid.sum("time").astype("int16")
    day_count = days.where(valid).sum("time", skipna=True)
    mean = field.where(valid).mean("time", skipna=True)
    mean.name = "model_full_time_mean_AOD_550"
    mean.attrs = {
        "long_name": "complete model time mean for display, independent of MODIS",
        "units": "1",
        "year": year,
        "model_months": ", ".join(str(period) for period in sorted(periods[selected])),
        "temporal_aggregation": "equal-month over all valid model months",
        "observation_mask_applied": "none; not used for paired validation statistics",
    }
    month_count.attrs = {"long_name": "number of valid model months used for display"}
    day_count.attrs = {"long_name": "number of model calendar days used for display"}
    return mean, month_count, day_count


def full_model_point_table(mean: xr.DataArray) -> pd.DataFrame:
    """Convert the complete model map to cells without inventing observations."""
    mean = mean.transpose("lat", "lon")
    lon, lat = np.meshgrid(mean.lon.values, mean.lat.values)
    valid = np.isfinite(mean.values) & (mean.values >= 0.0)
    return pd.DataFrame({
        "target_grid": "GEOS-Chem 4x5",
        "lon": lon[valid], "lat": lat[valid], "model": mean.values[valid],
    })


def _save_publication_figure(fig, output_stem):
    if "spatial" not in Path(output_stem).name:
        return
    stem = FIGURES / "supplementary" / "figs3_modis_spatial"
    stem.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"savefig.bbox": None}):
        for suffix in ("png", "pdf"):
            fig.savefig(stem.with_suffix("." + suffix), dpi=EXPORT_DPI,
                        bbox_inches=None, facecolor="white", edgecolor="white")



def _draw_model_grid(ax, table: pd.DataFrame, field: str, *, cmap, norm):
    """Draw true 4 x 5 cells, including 2-degree polar rows, without cell borders."""
    return ax.pcolormesh(
        MODEL_4X5_LON_EDGES, MODEL_4X5_LAT_EDGES,
        np.ma.masked_invalid(model_4x5_field(table, field)),
        transform=ccrs.PlateCarree(), shading="flat", cmap=cmap, norm=norm,
        edgecolors="none", linewidth=0.0, antialiased=False,
        rasterized=True, zorder=3,
    )


def make_modis_spatial_figure(
    matched_points: pd.DataFrame, full_model_mean: xr.DataArray
) -> plt.Figure:
    """Model (complete), observation (matched), and bias (matched), left to right."""
    complete_model = full_model_point_table(full_model_mean)
    # Shared AOD scale includes the full model field, not just MODIS-covered cells.
    values = np.concatenate([
        complete_model["model"].to_numpy(float), matched_points["obs"].to_numpy(float)
    ])
    values = values[np.isfinite(values)]
    vmax = (
        max(0.1, np.ceil(np.percentile(values, 99.0) / 0.1) * 0.1)
        if values.size else 1.0
    )
    absolute_bias = np.abs(matched_points["bias"].to_numpy(float))
    absolute_bias = absolute_bias[np.isfinite(absolute_bias)]
    bmax = (
        max(0.05, np.ceil(np.percentile(absolute_bias, 98.0) / 0.05) * 0.05)
        if absolute_bias.size else 1.0
    )
    field_norm = Normalize(vmin=0.0, vmax=vmax)
    bias_norm = TwoSlopeNorm(vmin=-bmax, vcenter=0.0, vmax=bmax)

    with mpl.rc_context(PUBLICATION_STYLE):
        fig = plt.figure(figsize=(SPATIAL_FIGURE_WIDTH_MM / 25.4,
                                  SPATIAL_FIGURE_HEIGHT_MM / 25.4))
        sources = [
            ("Model", complete_model, "model"),
            ("Observation", matched_points, "obs"),
            ("Model − observation", matched_points, "bias"),
        ]
        artists = []
        for col, (heading, table, field) in enumerate(sources):
            ax = fig.add_axes(
                [0.020 + col * 0.325, 0.385, 0.310, 0.490],
                projection=ccrs.Robinson(),
            )
            ax.set_gid(f"modis-map-{field}")
            ax.set_anchor("N")
            _setup_robinson_axis(ax)
            artist = _draw_model_grid(
                ax, table, field, cmap=FIELD_CMAP if col < 2 else BIAS_CMAP,
                norm=field_norm if col < 2 else bias_norm,
            )
            artists.append(artist)
            ax.set_title(heading, pad=5.0, fontsize=TITLE_FONT_SIZE)
            ax.text(
                0.0, 1.055, f"({chr(ord('a') + col)})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=PANEL_FONT_SIZE, fontweight="bold",
            )

        # Keep all maps and colorbars aligned, with room for two metric rows
        # between panel (c) and its colorbar at the final 8 pt print size.
        field_cax = fig.add_axes([0.045, 0.230, 0.565, 0.040])
        bias_cax = fig.add_axes([0.690, 0.230, 0.285, 0.040])
        field_cax.set_gid("modis-colorbar-aod")
        bias_cax.set_gid("modis-colorbar-bias")
        for artist, cax, label, extend in [
            (artists[0], field_cax, r"AOD$_{550}$", "max"),
            (artists[2], bias_cax, r"$\Delta$AOD$_{550}$ (model − observation)", "both"),
        ]:
            colorbar = fig.colorbar(artist, cax=cax, orientation="horizontal", extend=extend)
            colorbar.locator = MaxNLocator(nbins=4, min_n_ticks=3)
            colorbar.update_ticks()
            colorbar.set_label(label, fontsize=BASE_FONT_SIZE, labelpad=2)
            colorbar.ax.tick_params(labelsize=BASE_FONT_SIZE, length=2.5, width=0.55, pad=2)
            colorbar.outline.set_linewidth(0.55)

        metrics = metrics_for_table(matched_points)
        stats = (
            f"N = {int(metrics['N']):,}    R = {float(metrics['R']):.2f}\n"
            f"NMB = {format(float(metrics['NMB_pct']), '+.2f').replace('-', '−')}%    "
            f"RMSE = {float(metrics['RMSE']):.2f}"
        )
        fig.text(
            0.825, 0.350, stats, ha="center", va="center",
            fontsize=BASE_FONT_SIZE, linespacing=1.25,
            gid="modis-matched-metrics",
        )
    return fig


def make_modis_scatter_figure(points: pd.DataFrame) -> plt.Figure:
    """Matched-cell scatter at single-column print size with readable 8 pt text."""
    with mpl.rc_context(PUBLICATION_STYLE):
        fig = plt.figure(figsize=(SCATTER_FIGURE_WIDTH_MM / 25.4,
                                  SCATTER_FIGURE_HEIGHT_MM / 25.4))
        ax = fig.add_axes([0.180, 0.160, 0.750, 0.750])
        metrics = metrics_for_table(points)
        lo, hi = _scatter_limits(points)
        ax.scatter(
            points["obs"], points["model"], s=5.0, color=OBS_COLOR, alpha=0.5,
            edgecolors="none", rasterized=True, zorder=2,
        )
        ax.plot([lo, hi], [lo, hi], color=ONE_TO_ONE_COLOR, lw=0.7,
                ls=(0, (4, 2.4)), label="1:1", zorder=1)
        slope = float(metrics["slope_through_origin"])
        if np.isfinite(slope):
            xx = np.array([lo, hi])
            ax.plot(xx, slope * xx, color=FIT_COLOR, lw=0.9,
                    label=f"Fit: y = {slope:.3f}x", zorder=3)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=r"MODIS AOD$_{550}$",
               ylabel=r"Model AOD$_{550}$")
        ax.set_aspect("equal", adjustable="box")
        ax.set_title("MODIS AOD", pad=5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which="both", top=True, right=True, width=0.55, length=2.5, pad=2)
        ax.text(
            0.04, 0.96, metric_text(metrics), transform=ax.transAxes,
            ha="left", va="top", fontsize=BASE_FONT_SIZE, linespacing=1.2,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="#777777", linewidth=0.4, alpha=0.92),
        )
        ax.legend(loc="lower right", handlelength=1.8)
        ax.text(-0.16, 1.035, "(a)", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=PANEL_FONT_SIZE, fontweight="bold")
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DATA / "data_aod/m/aod_m_2023.nc")
    parser.add_argument("--modis", type=Path, default=(DATA / "evaluation" / "raw" / "DATA_MODIS_MONTHLY.nc"))
    parser.add_argument("--model-var", default="RadAOD550nm_PM")
    parser.add_argument("--modis-var", default="AOD_550")
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument(
        "--min-valid-months",
        type=int,
        default=6,
        help=(
            "Minimum number of valid MODIS/model monthly pairs required at a "
            "grid cell (default: 6)."
        ),
    )
    parser.add_argument(
        "--min-monthly-spatial-coverage",
        type=float,
        default=0.5,
        help=(
            "Minimum finite MODIS area fraction for a model cell/month to "
            "count as valid (default: 0.5)."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=(FIGURES / "supplementary" / "derived" / "figs3_modis_spatial"))
    return parser.parse_args()


def write_method_file(args: argparse.Namespace, common: list[pd.Period]) -> None:
    text = f"""MODIS validation method
=======================

1. GEOS-Chem and MODIS are paired using their {len(common)} common monthly records in {args.year} ({common[0]} to {common[-1]}). Duplicate months raise an error; months absent from either dataset are excluded from validation only.
2. For each month separately, MODIS is conservatively aggregated to the GEOS-Chem grid. Source/target cell overlaps use exact spherical areas: delta_longitude * [sin(latitude_north) - sin(latitude_south)]. This handles longitude cells split by model-grid boundaries and GEOS-Chem's narrower polar rows.
3. A model grid-cell/month is valid only when both values are finite and nonnegative and at least {args.min_monthly_spatial_coverage:.0%} of the full model-cell area has valid MODIS data.
4. A grid cell is retained when at least {args.min_valid_months} valid monthly pairs are available. This threshold is controlled by --min-valid-months.
5. At each retained grid cell, MODIS and GEOS-Chem are averaged over exactly the same valid months. equal monthly weights are used within that matched-month set; unmatched model months never enter the matched model mean used for validation.
6. The Robinson panels are ordered Model, Observation, Model − observation. The model panel shows the complete equal-month mean of all available valid model months in the year, with no MODIS mask or minimum matched-month threshold. The observation panel, bias panel, scatter plot, and statistics still use the exact same matched point table. The full model display mean is never substituted into validation metrics.
7. Spatial metrics and the through-origin regression are weighted by cos(latitude), so high-latitude cells are not overrepresented.
8. Metrics are:
   N    = number of retained grid-cell pairs
   R    = area-weighted Pearson spatial correlation coefficient
   NMB  = 100 * sum(area * [model - observation]) / sum(area * observation)
   RMSE = sqrt(sum(area * [model - observation]^2) / sum(area))
9. Bias is matched model mean - matched observation mean. It is not a direct subtraction of the full-year display model panel from the observation panel when the valid month sets differ. No value-based outlier removal is applied.
10. Publication export: spatial figure {SPATIAL_FIGURE_WIDTH_MM:g} x {SPATIAL_FIGURE_HEIGHT_MM:g} mm; scatter figure {SCATTER_FIGURE_WIDTH_MM:g} x {SCATTER_FIGURE_HEIGHT_MM:g} mm. Labels, ticks, colorbars and metrics use {BASE_FONT_SIZE:g} pt; titles {TITLE_FONT_SIZE:g} pt; panel labels {PANEL_FONT_SIZE:g} pt, at final size. PNG/TIFF are {EXPORT_DPI} dpi; PDF has embedded TrueType fonts and {EXPORT_DPI} dpi map/scatter layers. No tight-bbox cropping changes the canvas dimensions.
11. AOD color limits use the combined full-model and matched-observation 99th percentile, rounded up to 0.1. Bias limits are symmetric about zero, based on the absolute matched-bias 98th percentile rounded up to 0.05. Colorbar extensions identify values exceeding these display limits; these cells are not excluded from validation.
12. The spatial validation metrics are displayed between panel (c) and its colorbar: N and R on the first line, NMB and RMSE on the second. R, NMB, and RMSE are displayed to two decimal places; saved numerical metrics retain their original precision.
"""
    (args.output_dir / "validation_method.txt").write_text(text, encoding="utf-8")
    caption = (
        f"Spatial distributions of aerosol optical depth at 550 nm (AOD550) in {args.year}: "
        "(a) GEOS-Chem, (b) MODIS, and (c) GEOS-Chem minus MODIS, shown in Robinson projection "
        "on the native GEOS-Chem 4 degree latitude by 5 degree longitude grid. "
        "The model panel displays the complete equal-month mean over all available "
        "valid model months, independently of satellite coverage. MODIS is conservatively "
        "aggregated to the model grid for each month using spherical overlap areas. "
        f"The observation and difference panels retain cells with at least {args.min_valid_months} "
        f"valid paired months and at least {args.min_monthly_spatial_coverage:.0%} valid MODIS "
        "area coverage per paired month. Differences and the reported spatial statistics "
        "are calculated using model and observation means over identical valid months, "
        "equally weighted by month; spatial statistics are weighted by grid-cell area. "
        "Positive differences indicate model overestimation. White areas in the observation "
        "and difference panels indicate cells failing the paired-data criteria. The first "
        "two panels share an AOD scale; the difference scale is symmetric about zero. "
        "Colorbar extensions denote values beyond the displayed limits.\n"
    )
    (args.output_dir / f"spatial_time_mean_robinson_{args.year}_caption.txt").write_text(
        caption, encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    if not 1 <= args.min_valid_months <= 12:
        raise ValueError("--min-valid-months must be between 1 and 12")
    if not 0.0 <= args.min_monthly_spatial_coverage <= 1.0:
        raise ValueError("--min-monthly-spatial-coverage must be between 0 and 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with xr.open_dataset(args.model) as ds_model, xr.open_dataset(args.modis) as ds_modis:
        if args.model_var not in ds_model or args.modis_var not in ds_modis:
            raise KeyError(f"Required variables: {args.model_var!r}, {args.modis_var!r}")
        midx, oidx, common = common_month_indices(
            ds_model.time.values, ds_modis.time.values, args.year
        )
        if args.min_valid_months > len(common):
            raise ValueError(
                f"--min-valid-months={args.min_valid_months} exceeds the "
                f"{len(common)} common months available in {args.year}"
            )
        # Load all model months in the year for the complete model display.
        # Subselect the common months separately for the unchanged validation.
        year_indices = np.flatnonzero(
            pd.DatetimeIndex(ds_model.time.values).year == args.year
        )
        model_year_monthly = ds_model[args.model_var].isel(time=year_indices).load().sortby("lat")
        model_year_monthly = model_year_monthly.assign_coords(
            lon=normalize_longitudes(model_year_monthly.lon.values)
        ).sortby("lon")
        model_monthly = model_year_monthly.sel(time=ds_model.time.values[midx])
        modis_monthly = ds_modis[args.modis_var].isel(time=oidx).load()

    full_model_mean, full_model_month_count, full_model_day_count = model_year_time_mean(
        model_year_monthly, args.year
    )

    # The MODIS file uses negative fill/invalid values.  AOD > 5 is also outside
    # the product range used by this validation.
    modis_monthly = modis_monthly.where((modis_monthly >= 0.0) & (modis_monthly <= 5.0))

    monthly_modis_fields: list[xr.DataArray] = []
    monthly_coverage_fields: list[xr.DataArray] = []
    for month_index in range(len(common)):
        monthly_mean, monthly_coverage = area_average_to_model_grid(
            modis_monthly.isel(time=month_index),
            model_monthly.lat.values,
            model_monthly.lon.values,
        )
        monthly_modis_fields.append(monthly_mean)
        monthly_coverage_fields.append(monthly_coverage)

    paired_time = xr.DataArray(model_monthly.time.values, dims="time", name="time")
    modis_on_model = xr.concat(monthly_modis_fields, dim=paired_time)
    modis_coverage = xr.concat(monthly_coverage_fields, dim=paired_time)

    monthly_pair_valid = (
        np.isfinite(modis_on_model)
        & np.isfinite(model_monthly)
        & (modis_on_model >= 0.0)
        & (model_monthly >= 0.0)
        & (modis_coverage >= args.min_monthly_spatial_coverage)
    )
    valid_month_count = monthly_pair_valid.sum("time").astype("int16")
    enough_valid_months = valid_month_count >= args.min_valid_months
    mean_spatial_coverage = modis_coverage.where(monthly_pair_valid).mean(
        "time", skipna=True
    )
    minimum_spatial_coverage = modis_coverage.where(monthly_pair_valid).min(
        "time", skipna=True
    )

    # Retain day counts solely for coverage metadata.
    calendar_days = model_monthly.time.dt.days_in_month.astype(float)
    matched_day_count = calendar_days.where(monthly_pair_valid).sum("time", skipna=True)
    modis_time_mean = modis_on_model.where(monthly_pair_valid).mean("time", skipna=True)
    model_time_mean = model_monthly.where(monthly_pair_valid).mean("time", skipna=True)
    qc_pass = (
        enough_valid_months
        & (matched_day_count > 0.0)
        & np.isfinite(modis_time_mean)
        & np.isfinite(model_time_mean)
    )
    modis_time_mean = modis_time_mean.where(qc_pass)
    model_time_mean = model_time_mean.where(qc_pass)

    cell_area_steradians = grid_cell_area_weights(
        model_time_mean.lat.values, model_time_mean.lon.values
    )
    cell_area_km2 = cell_area_steradians * EARTH_RADIUS_KM**2
    lon2d, lat2d = np.meshgrid(model_time_mean.lon.values, model_time_mean.lat.values)
    final_mask = np.asarray(qc_pass.values, dtype=bool)
    points = valid_point_table(
        modis_time_mean.values,
        model_time_mean.values,
        lon2d,
        lat2d,
        extra_mask=final_mask,
    )
    ilat, ilon = np.indices(model_time_mean.shape)
    points.insert(0, "grid_cell_area_km2", cell_area_km2[final_mask])
    points.insert(0, "area_weight", cosine_weights(model_time_mean.lat, model_time_mean.lon)[final_mask])
    points.insert(
        0, "minimum_MODIS_spatial_coverage_for_matched_months",
        minimum_spatial_coverage.values[final_mask]
    )
    points.insert(
        0, "mean_MODIS_spatial_coverage", mean_spatial_coverage.values[final_mask]
    )
    points.insert(0, "matched_day_count", matched_day_count.values[final_mask])
    points.insert(0, "valid_month_count", valid_month_count.values[final_mask])
    points.insert(0, "ilon", ilon[final_mask])
    points.insert(0, "ilat", ilat[final_mask])
    points.insert(0, "spatial_regridding", "conservative spherical-area average")
    points.insert(0, "target_grid", "GEOS-Chem 4x5")
    points.insert(0, "dataset", "MODIS AOD")

    panels = [{
        "label": "MODIS AOD",
        "points": points,
        "unit": "",
        "field_label": r"AOD$_{550}$",
    }]
    metrics = metrics_frame(panels)
    metrics.insert(2, "minimum_valid_months", args.min_valid_months)
    metrics.insert(
        3, "minimum_monthly_spatial_coverage", args.min_monthly_spatial_coverage
    )
    points.to_csv(
        args.output_dir / f"time_mean_validation_points_{args.year}.csv", index=False
    )
    metrics.to_csv(
        args.output_dir / f"validation_metrics_{args.year}.csv",
        index=False,
        float_format="%.8g",
    )

    area_weights = points["area_weight"].to_numpy(float)
    observation_values = points["obs"].to_numpy(float)
    model_values = points["model"].to_numpy(float)
    area_weighted_means = pd.DataFrame([{
        "year": args.year,
        "target_grid": "GEOS-Chem native global 4 x 5 degree grid",
        "target_grid_dimensions": f"{model_time_mean.sizes['lat']} latitude x {model_time_mean.sizes['lon']} longitude",
        "weighting": "cos(latitude)",
        "N": len(points),
        "minimum_valid_months": args.min_valid_months,
        "minimum_monthly_spatial_coverage": args.min_monthly_spatial_coverage,
        "MODIS_AOD_550_mean": np.average(observation_values, weights=area_weights),
        "model_AOD_550_mean": np.average(model_values, weights=area_weights),
        "model_minus_MODIS_mean": np.average(
            model_values - observation_values, weights=area_weights
        ),
        "retained_area_fraction_of_globe": cell_area_steradians[final_mask].sum() / (4.0 * np.pi),
    }])
    area_weighted_means.to_csv(
        args.output_dir / f"area_weighted_field_means_{args.year}.csv",
        index=False,
        float_format="%.8g",
    )

    area_da = xr.DataArray(
        cell_area_km2,
        dims=("lat", "lon"),
        coords={"lat": model_time_mean.lat, "lon": model_time_mean.lon},
        attrs={"long_name": "GEOS-Chem grid-cell area", "units": "km2"},
    )
    matched = xr.Dataset({
        "model_full_time_mean_AOD_550": full_model_mean.astype("float32"),
        "model_valid_month_count_for_display": full_model_month_count,
        "model_day_count_for_display": full_model_day_count.astype("float32"),
        "model_time_mean_AOD_550": model_time_mean.astype("float32"),
        "MODIS_time_mean_AOD_550_on_model_grid": modis_time_mean.astype("float32"),
        "model_minus_MODIS": (model_time_mean - modis_time_mean).astype("float32"),
        "MODIS_valid_month_count": valid_month_count,
        "MODIS_mean_spatial_coverage": mean_spatial_coverage.astype("float32"),
        "MODIS_minimum_spatial_coverage_for_matched_months": minimum_spatial_coverage.astype("float32"),
        "matched_day_count": matched_day_count.astype("float32"),
        "minimum_valid_month_QC_pass": qc_pass.astype("uint8"),
        "grid_cell_area": area_da.astype("float32"),
    })
    for variable in ("model_time_mean_AOD_550", "MODIS_time_mean_AOD_550_on_model_grid"):
        matched[variable].attrs.update({
            "units": "1",
            "temporal_aggregation": "equal-month over identical valid paired months",
            "spatial_mask": "minimum_valid_month_QC_pass",
        })
    matched["model_minus_MODIS"].attrs.update({
        "long_name": "matched model mean minus matched MODIS mean",
        "units": "1",
        "comment": "uses model_time_mean_AOD_550, not the full-model display field",
    })
    matched["MODIS_valid_month_count"].attrs.update({
        "long_name": "number of valid paired months",
        "minimum_required": args.min_valid_months,
    })
    matched["MODIS_mean_spatial_coverage"].attrs.update({
        "long_name": "mean MODIS valid area fraction across valid paired months",
        "monthly_minimum_required": args.min_monthly_spatial_coverage,
    })
    matched["MODIS_minimum_spatial_coverage_for_matched_months"].attrs.update({
        "long_name": "minimum MODIS valid area fraction among matched months",
    })
    matched["matched_day_count"].attrs.update({
        "long_name": "number of calendar days represented by the matched valid months",
    })
    matched["minimum_valid_month_QC_pass"].attrs.update({
        "long_name": "final validation mask; 1 means minimum valid-month criterion passed",
    })
    matched.attrs.update({
        "year": args.year,
        "target_grid": "GEOS-Chem native global 4 x 5 degree grid",
        "target_grid_dimensions": f"{model_time_mean.sizes['lat']} latitude x {model_time_mean.sizes['lon']} longitude",
        "common_months": ", ".join(str(period) for period in common),
        "temporal_aggregation": (
            "equal-month mean over exactly the same valid MODIS/model "
            "months at each grid cell"
        ),
        "minimum_valid_months": args.min_valid_months,
        "minimum_monthly_MODIS_area_fraction": args.min_monthly_spatial_coverage,
        "spatial_pairing": (
            "monthly conservative MODIS-to-GEOS-Chem aggregation using exact "
            "spherical overlap areas"
        ),
        "metrics": "weighted by cos(latitude)",
        "model_map_display": (
            "model_full_time_mean_AOD_550 uses all valid model months in the year, "
            "independently of MODIS; model_minus_MODIS and all validation metrics "
            "use model_time_mean_AOD_550, the strictly matched mean"
        ),
        "outlier_filter": (
            "none; filtering uses only physical validity, monthly MODIS area "
            "coverage, and the minimum matched-month criterion"
        ),
    })
    matched.to_netcdf(args.output_dir / f"time_mean_matched_fields_{args.year}.nc")
    write_method_file(args, common)

    scatter_fig = make_modis_scatter_figure(points)
    try:
        _save_publication_figure(scatter_fig, args.output_dir / f"scatter_time_mean_{args.year}")
    finally:
        plt.close(scatter_fig)
    spatial_fig = make_modis_spatial_figure(points, full_model_mean)
    try:
        _save_publication_figure(spatial_fig, args.output_dir / f"spatial_time_mean_robinson_{args.year}")
    finally:
        plt.close(spatial_fig)

    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        f"Available calendar months: {len(common)}; retained grid cells require at "
        f"least {args.min_valid_months} matched months with monthly coverage >= "
        f"{args.min_monthly_spatial_coverage:.0%}"
    )
    print(f"Matched validation cells (scatter, observation and bias): {len(points):,}")
    print(f"Full model display cells: {int(np.isfinite(full_model_mean.values).sum()):,}")
    print(
        f"Spatial canvas: {SPATIAL_FIGURE_WIDTH_MM:g} x {SPATIAL_FIGURE_HEIGHT_MM:g} mm; "
        f"scatter canvas: {SCATTER_FIGURE_WIDTH_MM:g} x {SCATTER_FIGURE_HEIGHT_MM:g} mm; "
        f"{EXPORT_DPI} dpi PNG/TIFF plus embedded-font PDF"
    )
    print(area_weighted_means.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
