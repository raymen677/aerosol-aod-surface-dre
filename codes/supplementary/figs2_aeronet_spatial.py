"""Figure S2. AERONET land and MAN spatial comparisons.

Rebuild matched land and marine observations from the evaluation inputs.

Run from the archive root with python codes/supplementary/figs2_aeronet_spatial.py
Default output stem is figures/supplementary/figs2_aeronet_spatial.
"""
from __future__ import annotations

# Resolve all inputs and outputs relative to this archive, from any directory.
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "_shared"))
from archive_runtime import ROOT as ARCHIVE_ROOT, DATA, FIGURES, export_dpi

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from PIL import Image

import numpy as np
import pandas as pd
import xarray as xr

from validation_common import (
    BIAS_CMAP,
    FIELD_CMAP,
    FIT_COLOR,
    OBS_COLOR,
    ONE_TO_ONE_COLOR,
    MODEL_4X5_LAT,
    MODEL_4X5_LAT_EDGES,
    MODEL_4X5_LON,
    _robust_field_limits,
    _scatter_limits,
    metrics_for_table,
    metrics_frame,
    normalize_longitudes,
    plot_spatial_field,
)

MODEL_VAR = "RadAOD550nm_PM"
OBS_VAR = "AOD_550nm"
TARGET_GRID_LABEL = "GEOS-Chem 4x5"


# Final publication size, not an oversized canvas that must be shrunk later.
# AGU graphics guide: double-column width 105--170 mm; height <= 228 mm;
# GRL reference lettering size 6 pt (subscripts/superscripts about 4 pt).
# https://onlinelibrary.wiley.com/page/journal/21699402/homepage/graphics.htm
# https://www.agu.org/publications/authors/journals/text-graphics-requirements
FIGURE_WIDTH_MM = 170.0
SPATIAL_FIGURE_HEIGHT_MM = 100.0
SCATTER_FIGURE_HEIGHT_MM = 87.0
EXPORT_DPI = export_dpi(600)
FONT_FAMILY = "Arial"
BASE_FONT_SIZE = 6.0
TITLE_FONT_SIZE = 7.0
AXIS_LABEL_FONT_SIZE = 7.0
TICK_FONT_SIZE = 6.0
METRIC_FONT_SIZE = 6.0
LEGEND_FONT_SIZE = 6.0
PANEL_LABEL_FONT_SIZE = 8.0
MIN_LINE_WIDTH = 0.5
SPATIAL_FIELD_ORDER = ("model", "obs", "bias")
SPATIAL_COLUMN_TITLES = ("Model", "Observation", "Model − Observation")


def grl_plot_rcparams() -> dict:
    """Return AERONET-only plotting settings without changing other workflows."""
    return {
        "font.family": "sans-serif",
        "font.sans-serif": [FONT_FAMILY, "Helvetica", "DejaVu Sans"],
        "font.size": BASE_FONT_SIZE,
        "axes.titlesize": TITLE_FONT_SIZE,
        "axes.labelsize": AXIS_LABEL_FONT_SIZE,
        "axes.linewidth": 0.6,
        "xtick.labelsize": TICK_FONT_SIZE,
        "ytick.labelsize": TICK_FONT_SIZE,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.minor.size": 1.4,
        "ytick.minor.size": 1.4,
        "xtick.minor.width": MIN_LINE_WIDTH,
        "ytick.minor.width": MIN_LINE_WIDTH,
        "legend.fontsize": LEGEND_FONT_SIZE,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "figure.dpi": 100,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "savefig.bbox": None,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT_FAMILY,
        "mathtext.it": f"{FONT_FAMILY}:italic",
        "mathtext.bf": f"{FONT_FAMILY}:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }


def save_grl_figure(fig, output_stem):
    """Export the numbered spatial figure; keep diagnostic tables separately."""
    if "spatial" not in Path(output_stem).name:
        return
    stem = FIGURES / "supplementary" / "figs2_aeronet_spatial"
    stem.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(grl_plot_rcparams()):
        for suffix in ("png", "pdf"):
            fig.savefig(stem.with_suffix("." + suffix), dpi=EXPORT_DPI,
                        bbox_inches=None, facecolor="white", edgecolor="white")



def _aeronet_metric_text(points: pd.DataFrame, *, compact: bool = False) -> str:
    """Keep useful AOD precision at a legible final-size font."""
    metrics = metrics_for_table(points)
    if compact:
        return (
            f"N = {int(metrics['N']):,}   R = {float(metrics['R']):.2f}\n"
            f"NMB = {format(float(metrics['NMB_pct']), '+.2f').replace('-', '−')}%   RMSE = {float(metrics['RMSE']):.2f}"
        )
    return (
        f"N = {int(metrics['N']):,}\n"
        f"R = {float(metrics['R']):.2f}\n"
        f"NMB = {format(float(metrics['NMB_pct']), '+.2f').replace('-', '−')}%\n"
        f"RMSE = {float(metrics['RMSE']):.2f}"
    )


def _setup_aeronet_robinson_axis(ax) -> None:
    """Use publication-weight coastlines/graticules without global style changes."""
    ax.set_global()
    ax.add_feature(
        cfeature.LAND.with_scale("110m"),
        facecolor="#F2F2F2", edgecolor="none", zorder=0,
    )
    ax.coastlines(
        resolution="110m", linewidth=MIN_LINE_WIDTH, color="#303030", zorder=4,
    )
    ax.gridlines(
        crs=ccrs.PlateCarree(), draw_labels=False,
        xlocs=np.arange(-180, 181, 60), ylocs=np.arange(-60, 91, 30),
        linewidth=MIN_LINE_WIDTH, color="#777777", alpha=0.35,
        linestyle=(0, (2, 2)), zorder=1,
    )
    ax.spines["geo"].set_linewidth(0.55)
    ax.spines["geo"].set_edgecolor("#333333")


def build_aeronet_spatial_figure(panels: Sequence[dict]) -> mpl.figure.Figure:
    """Build LAND/MAN Robinson maps in model, observation, difference order."""
    if len(panels) != 2:
        raise ValueError("AERONET spatial figure requires separate LAND and MAN panels")
    with mpl.rc_context(grl_plot_rcparams()):
        fig = plt.figure(figsize=(FIGURE_WIDTH_MM / 25.4, SPATIAL_FIGURE_HEIGHT_MM / 25.4))
        # Explicit map and colorbar axes preserve the 170 mm canvas and avoid
        # constrained-layout shrinking maps or moving labels during export.
        left, right, gap = 0.092, 0.985, 0.023
        width = (right - left - 2.0 * gap) / 3.0
        row_bottoms = (0.680, 0.200)
        colorbar_bottoms = (0.570, 0.090)
        for row, panel in enumerate(panels):
            points = panel["points"]
            field_norm, bias_norm = _robust_field_limits(points)
            artists = []
            for col, field in enumerate(SPATIAL_FIELD_ORDER):
                ax = fig.add_axes(
                    [left + col * (width + gap), row_bottoms[row], width, 0.29],
                    projection=ccrs.Robinson(),
                )
                ax.set_gid(f"aeronet-map-{row}-{field}")
                ax.set_anchor("S")
                _setup_aeronet_robinson_axis(ax)
                # Longitude labels for every map; representative latitude
                # labels on the left-hand map in each row save column space.
                gridliner = ax.gridlines(
                    crs=ccrs.PlateCarree(),
                    draw_labels=True,
                    xlocs=[-120, 0, 120],
                    ylocs=[-60, 0, 60],
                    linewidth=0.0,
                    x_inline=False,
                    y_inline=False,
                )
                gridliner.top_labels = False
                gridliner.right_labels = False
                gridliner.left_labels = col == 0
                gridliner.bottom_labels = True
                gridliner.rotate_labels = False
                gridliner.xpadding = 1.5
                gridliner.ypadding = 1.5
                gridliner.xlabel_style = {"size": TICK_FONT_SIZE}
                gridliner.ylabel_style = {"size": TICK_FONT_SIZE}
                artist, _ = plot_spatial_field(
                    ax,
                    points,
                    field,
                    cmap=FIELD_CMAP if field != "bias" else BIAS_CMAP,
                    norm=field_norm if field != "bias" else bias_norm,
                )
                # Cell footprints are already fixed by their geographic
                # edges.  Remove decorative hairline borders, including the
                # rasterized collection Cartopy may create at the dateline.
                for collection in ax.collections:
                    if collection.get_rasterized():
                        collection.set_edgecolor("none")
                        collection.set_linewidth(0.0)
                artists.append(artist)
                ax.set_title(SPATIAL_COLUMN_TITLES[col], pad=4.0)
                if col == 0:
                    ax.text(
                        -0.245, 0.50, panel["label"], transform=ax.transAxes,
                        rotation=90, ha="center", va="center",
                        fontsize=TITLE_FONT_SIZE, fontweight="bold",
                    )
                ax.text(
                    0.015, 1.025, f"({chr(ord('a') + row * 3 + col)})",
                    transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=PANEL_LABEL_FONT_SIZE, fontweight="bold", zorder=8,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5),
                )
                if field == "bias":
                    # Keep statistics outside the globe: an in-map box can
                    # hide sampled cells, especially along the MAN tracks.
                    fig.text(
                        left + 2.0 * (width + gap) + width / 2.0,
                        row_bottoms[row] - 0.035,
                        _aeronet_metric_text(points, compact=True),
                        ha="center", va="top", fontsize=METRIC_FONT_SIZE,
                        linespacing=1.1, gid=f"aeronet-metrics-{row}",
                    )
            # One shared scale for model/observation within each data source;
            # a separate symmetric scale retains model minus observation.
            for is_bias, artist in ((False, artists[0]), (True, artists[2])):
                cax = fig.add_axes([
                    left + (2.0 * (width + gap) if is_bias else 0.06 * width),
                    colorbar_bottoms[row],
                    width if is_bias else 2.0 * width + gap - 0.12 * width,
                    0.023,
                ])
                cax.set_gid(f"aeronet-colorbar-{row}-{'bias' if is_bias else 'aod'}")
                cb = fig.colorbar(
                    artist, cax=cax, orientation="horizontal",
                    extend="both" if is_bias else "max",
                )
                cb.set_label(
                    SPATIAL_COLUMN_TITLES[2] if is_bias else panel.get("field_label", r"AOD$_{550}$"),
                    labelpad=2.0, fontsize=AXIS_LABEL_FONT_SIZE,
                )
                locator = MaxNLocator(nbins=4 if is_bias else 6)
                ticks = locator.tick_values(artist.norm.vmin, artist.norm.vmax)
                # TwoSlopeNorm maps out-of-range ticks to infinity; restrict
                # ticks to the plotted color range before exporting vectors.
                ticks = ticks[(ticks >= artist.norm.vmin) & (ticks <= artist.norm.vmax)]
                cb.set_ticks(ticks)
                cb.ax.tick_params(labelsize=TICK_FONT_SIZE, length=2.2, width=0.5, pad=1.5)
                cb.outline.set_linewidth(0.5)
        return fig


def build_aeronet_scatter_figure(panels: Sequence[dict]) -> mpl.figure.Figure:
    """Build the existing observation-x/model-y comparison at final print size."""
    if len(panels) != 2:
        raise ValueError("AERONET scatter figure requires separate LAND and MAN panels")
    with mpl.rc_context(grl_plot_rcparams()):
        fig, axes = plt.subplots(
            1, 2, figsize=(FIGURE_WIDTH_MM / 25.4, SCATTER_FIGURE_HEIGHT_MM / 25.4),
        )
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.905, wspace=0.28)
        for index, (ax, panel) in enumerate(zip(axes, panels)):
            ax.set_gid(f"aeronet-scatter-{index}")
            points = panel["points"]
            metrics = metrics_for_table(points)
            lo, hi = _scatter_limits(points)
            ax.scatter(
                points["obs"], points["model"], s=10.0,
                color=OBS_COLOR, alpha=0.65, edgecolors="white", linewidths=MIN_LINE_WIDTH,
                rasterized=True, zorder=2,
            )
            ax.plot([lo, hi], [lo, hi], color=ONE_TO_ONE_COLOR, lw=0.7,
                    ls=(0, (4, 2.4)), label="1:1", zorder=1)
            slope = float(metrics["slope_through_origin"])
            if np.isfinite(slope):
                xx = np.array([min(0.0, lo), hi])
                ax.plot(xx, slope * xx, color=FIT_COLOR, lw=1.0,
                        label=f"Fit: y = {slope:.2f}x", zorder=3)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(r"AERONET AOD$_{550}$", labelpad=2.0)
            ax.set_ylabel(r"GEOS-Chem AOD$_{550}$", labelpad=2.0)
            ax.set_title(panel.get("scatter_title", panel["label"]), pad=4.0)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(which="both", top=True, right=True, pad=2.0)
            ax.text(
                0.04, 0.96, _aeronet_metric_text(points), transform=ax.transAxes,
                ha="left", va="top", fontsize=METRIC_FONT_SIZE, linespacing=1.15,
                bbox=dict(facecolor="white", edgecolor="#888888",
                          linewidth=MIN_LINE_WIDTH, alpha=0.94, pad=2.0),
            )
            ax.legend(loc="lower right", handlelength=2.2, fontsize=LEGEND_FONT_SIZE)
            ax.text(
                -0.12, 1.065, f"({chr(ord('a') + index)})", transform=ax.transAxes,
                ha="left", va="top", fontsize=PANEL_LABEL_FONT_SIZE, fontweight="bold",
            )
        return fig


def plot_aeronet_grl_figures(panels: Sequence[dict], output_dir: Path, year: int) -> None:
    """Export both validation figures without changing the underlying pairs."""
    for builder, filename in (
        (build_aeronet_scatter_figure, f"scatter_time_mean_{year}"),
        (build_aeronet_spatial_figure, f"spatial_time_mean_robinson_{year}"),
    ):
        fig = builder(panels)
        try:
            save_grl_figure(fig, Path(output_dir) / filename)
        finally:
            plt.close(fig)


def _is_native_4x5_grid(model: xr.DataArray) -> bool:
    """Return whether ``model`` uses the canonical global GEOS-Chem 4 x 5 grid."""
    lat = np.asarray(model.lat.values, dtype=float)
    lon = normalize_longitudes(model.lon.values)
    return (
        lat.shape == MODEL_4X5_LAT.shape
        and lon.shape == MODEL_4X5_LON.shape
        and np.allclose(lat, MODEL_4X5_LAT, rtol=0.0, atol=1.0e-6)
        and np.allclose(lon, MODEL_4X5_LON, rtol=0.0, atol=1.0e-6)
    )


def open_model(path: Path, year: int) -> xr.DataArray:
    """Open one model year and require the native global 4 x 5 degree grid."""
    with xr.open_dataset(path) as ds:
        if MODEL_VAR not in ds:
            raise KeyError(f"{MODEL_VAR!r} is not present in {path}")
        da = ds[MODEL_VAR].where(ds.time.dt.year == year, drop=True).load()
    if da.sizes.get("time", 0) == 0:
        raise ValueError(f"No model data found for {year} in {path}")
    if not {"time", "lat", "lon"}.issubset(da.dims):
        raise ValueError(f"{MODEL_VAR!r} must have time, lat and lon dimensions")
    da = da.transpose("time", "lat", "lon").sortby("time").sortby("lat")
    da = da.assign_coords(time=da.time.values.astype("datetime64[ns]"))
    da = da.assign_coords(lon=normalize_longitudes(da.lon.values)).sortby("lon")
    _model_month_lookup(da)
    if not _is_native_4x5_grid(da):
        raise ValueError(
            "AERONET grid-cell validation requires the native global GEOS-Chem "
            "4 x 5 degree grid (46 latitude x 72 longitude cells)"
        )
    return da


def _model_month_lookup(model: xr.DataArray) -> dict[pd.Period, int]:
    """Build a unique calendar-month to model-time-index lookup."""
    periods = pd.DatetimeIndex(model.time.values).to_period("M")
    lookup: dict[pd.Period, int] = {}
    for index, period in enumerate(periods):
        if period in lookup:
            raise ValueError(f"Duplicate model monthly records for {period}")
        lookup[period] = index
    return lookup


def _latitude_cell_indices(grid_lat: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """Assign points to latitude cells using true cell boundaries."""
    grid_lat = np.asarray(grid_lat, dtype=float)
    latitude = np.asarray(latitude, dtype=float)
    if grid_lat.ndim != 1 or grid_lat.size == 0:
        raise ValueError("Model latitude must be a non-empty one-dimensional coordinate")

    if (
        grid_lat.shape == MODEL_4X5_LAT.shape
        and np.allclose(grid_lat, MODEL_4X5_LAT, rtol=0.0, atol=1.0e-6)
    ):
        edges = MODEL_4X5_LAT_EDGES
    elif grid_lat.size == 1:
        edges = np.array([-90.0, 90.0])
    else:
        midpoints = 0.5 * (grid_lat[:-1] + grid_lat[1:])
        edges = np.concatenate(
            ([grid_lat[0] - 0.5 * (grid_lat[1] - grid_lat[0])],
             midpoints,
             [grid_lat[-1] + 0.5 * (grid_lat[-1] - grid_lat[-2])])
        )
        edges[0] = max(-90.0, edges[0])
        edges[-1] = min(90.0, edges[-1])

    index = np.searchsorted(edges, latitude, side="right") - 1
    return np.clip(index, 0, grid_lat.size - 1).astype(int)


def nearest_model_grid_indices(
    model: xr.DataArray,
    latitude: np.ndarray,
    longitude: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return indices of the model grid cells containing each observation.

    The canonical 4 x 5 latitude boundaries are used explicitly, including the
    2-degree polar boxes.  Canonical longitudes use 5-degree half-open boxes
    with periodic wrapping at the dateline.  A nearest-centre fallback is kept
    only for small synthetic grids used by unit tests.
    """
    lat = np.asarray(latitude, dtype=float)
    lon = normalize_longitudes(longitude)
    if lat.shape != lon.shape:
        raise ValueError("Observation latitude and longitude must have equal shape")

    grid_lat = np.asarray(model.lat.values, dtype=float)
    grid_lon = normalize_longitudes(model.lon.values)
    lat_index = _latitude_cell_indices(grid_lat, lat)

    if (
        grid_lon.shape == MODEL_4X5_LON.shape
        and np.allclose(grid_lon, MODEL_4X5_LON, rtol=0.0, atol=1.0e-6)
    ):
        # The cell centred at -180 degrees spans 177.5E to 177.5W across
        # the periodic seam.  Exact upper boundaries enter the next cell.
        lon_index = np.floor(((lon + 182.5) % 360.0) / 5.0).astype(int)
        lon_index %= MODEL_4X5_LON.size
    else:
        lon_delta = (lon[:, None] - grid_lon[None, :] + 180.0) % 360.0 - 180.0
        lon_index = np.abs(lon_delta).argmin(axis=1).astype(int)
    return lat_index, lon_index


def model_grid_values_same_month(
    model: xr.DataArray,
    observation_time: pd.Series | pd.DatetimeIndex | np.ndarray,
    model_lat_index: np.ndarray,
    model_lon_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Select exact GEOS-Chem cell values from the same calendar month."""
    times = pd.DatetimeIndex(observation_time)
    ilat = np.asarray(model_lat_index, dtype=int)
    ilon = np.asarray(model_lon_index, dtype=int)
    if not (len(times) == ilat.size == ilon.size):
        raise ValueError("Observation time and model grid indices must have equal size")
    if np.any((ilat < 0) | (ilat >= model.sizes["lat"])):
        raise IndexError("Model latitude index is out of range")
    if np.any((ilon < 0) | (ilon >= model.sizes["lon"])):
        raise IndexError("Model longitude index is out of range")

    values = np.full(len(times), np.nan, dtype=float)
    model_times = np.full(len(times), np.datetime64("NaT"), dtype="datetime64[ns]")
    lookup = _model_month_lookup(model)
    periods = times.to_period("M")
    for period in periods.unique():
        if pd.isna(period) or period not in lookup:
            continue
        mask = np.asarray(periods == period)
        model_index = lookup[period]
        field = np.asarray(model.isel(time=model_index).values, dtype=float)
        values[mask] = field[ilat[mask], ilon[mask]]
        model_times[mask] = np.datetime64(model.time.values[model_index], "ns")
    return values, model_times


def attach_model_grid_and_month(model: xr.DataArray, table: pd.DataFrame) -> None:
    """Attach containing-cell indices and exact same-month model values in place."""
    ilat, ilon = nearest_model_grid_indices(
        model,
        table["lat"].to_numpy(float),
        table["lon"].to_numpy(float),
    )
    table["model_lat_index"] = ilat
    table["model_lon_index"] = ilon
    table["model_grid_lat"] = np.asarray(model.lat.values, dtype=float)[ilat]
    table["model_grid_lon"] = np.asarray(model.lon.values, dtype=float)[ilon]
    table["model"], table["model_time"] = model_grid_values_same_month(
        model, table["time"], ilat, ilon
    )


def _valid_observation_mask(
    observation: pd.Series,
    latitude: pd.Series,
    longitude: pd.Series,
) -> np.ndarray:
    """Physical and coordinate validity mask for AERONET AOD records."""
    return np.asarray(
        np.isfinite(observation)
        & (observation > 0.0)
        & (observation <= 5.0)
        & np.isfinite(latitude)
        & np.isfinite(longitude)
        & (latitude >= -90.0)
        & (latitude <= 90.0),
        dtype=bool,
    )


def _circular_longitude_components(longitude: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    radians = np.deg2rad(longitude.to_numpy(float))
    return np.sin(radians), np.cos(radians)


def _empty_monthly_table(extra_columns: list[str] | None = None) -> pd.DataFrame:
    columns = [
        "dataset", "point_id", "target_grid", "time", "model_time",
        "time_start", "time_end", "month", "model_lat_index",
        "model_lon_index", "lat", "lon", "observation_lat_mean",
        "observation_lon_mean", "obs", "model", "bias", "obs_std",
        "n_obs", "n_observation_days",
    ]
    return pd.DataFrame(columns=columns + (extra_columns or []))


def _aggregate_gridcell_month(
    model: xr.DataArray,
    raw: pd.DataFrame,
    *,
    dataset_label: str,
    point_prefix: str,
    optional_count_columns: list[str] | None = None,
    count_stations: bool = False,
) -> pd.DataFrame:
    """Average observations once per calendar month and containing model cell."""
    optional_count_columns = optional_count_columns or []
    if raw.empty:
        extras = (["n_stations"] if count_stations else []) + [
            f"n_{name}" for name in optional_count_columns
        ]
        return _empty_monthly_table(extras)

    raw = raw.copy()
    raw["month_period"] = raw["time"].dt.to_period("M")
    raw["_lon_sin"], raw["_lon_cos"] = _circular_longitude_components(raw["lon"])
    keys = ["month_period", "model_lat_index", "model_lon_index"]

    # Every row in a cell/month must point to exactly one native model value.
    consistency = raw.groupby(keys, sort=True, observed=True)["model"].agg(["min", "max"])
    if not np.allclose(
        consistency["min"].to_numpy(float),
        consistency["max"].to_numpy(float),
        rtol=0.0,
        atol=1.0e-12,
        equal_nan=True,
    ):
        raise ValueError("A model grid-cell/month contains more than one GEOS-Chem value")

    aggregations: dict[str, tuple[str, object]] = {
        "model_time": ("model_time", "first"),
        "time_start": ("time", "min"),
        "time_end": ("time", "max"),
        "observation_lat_mean": ("lat", "mean"),
        "_lon_sin_mean": ("_lon_sin", "mean"),
        "_lon_cos_mean": ("_lon_cos", "mean"),
        "obs": ("obs", "mean"),
        "model": ("model", "first"),
        "obs_std": ("obs", lambda values: float(np.std(values.to_numpy(float), ddof=0))),
        "n_obs": ("obs", "size"),
        "n_observation_days": ("time", lambda values: int(values.dt.normalize().nunique())),
    }
    if count_stations:
        aggregations["n_stations"] = ("station", "nunique")
    for name in optional_count_columns:
        aggregations[f"n_{name}"] = (name, "nunique")

    grouped = raw.groupby(keys, sort=True, observed=True).agg(**aggregations).reset_index()
    grouped["observation_lon_mean"] = normalize_longitudes(
        np.rad2deg(np.arctan2(grouped.pop("_lon_sin_mean"), grouped.pop("_lon_cos_mean")))
    )
    grouped["month"] = grouped.pop("month_period").astype(str)
    grouped["time"] = pd.to_datetime(grouped["model_time"])
    grouped["lat"] = np.asarray(model.lat.values, dtype=float)[
        grouped["model_lat_index"].to_numpy(int)
    ]
    grouped["lon"] = np.asarray(model.lon.values, dtype=float)[
        grouped["model_lon_index"].to_numpy(int)
    ]
    grouped["bias"] = grouped["model"] - grouped["obs"]
    grouped.insert(0, "target_grid", TARGET_GRID_LABEL)
    grouped.insert(0, "point_id", (
        point_prefix
        + "_"
        + grouped["month"]
        + "_j"
        + grouped["model_lat_index"].astype(str)
        + "_i"
        + grouped["model_lon_index"].astype(str)
    ))
    grouped.insert(0, "dataset", dataset_label)

    extra = (["n_stations"] if count_stations else []) + [
        f"n_{name}" for name in optional_count_columns
    ]
    columns = [
        "dataset", "point_id", "target_grid", "time", "model_time",
        "time_start", "time_end", "month", "model_lat_index",
        "model_lon_index", "lat", "lon", "observation_lat_mean",
        "observation_lon_mean", "obs", "model", "bias", "obs_std",
        "n_obs", "n_observation_days", *extra,
    ]
    return grouped[columns].sort_values(
        ["time", "model_lat_index", "model_lon_index"]
    ).reset_index(drop=True)


def land_station_pairs(model: xr.DataArray, path: Path, year: int) -> pd.DataFrame:
    """Return one mean LAND pair per native model grid cell and calendar month."""
    with xr.open_dataset(path) as ds:
        required = {OBS_VAR, "latitude", "longitude", "station", "time"}
        missing = required.difference(ds.variables)
        if missing:
            raise KeyError(f"Missing AERONET LAND variables: {sorted(missing)}")
        selected = ds.where(ds.time.dt.year == year, drop=True)
        obs = selected[OBS_VAR].to_dataframe(name="obs").reset_index()
        metadata = ds[["latitude", "longitude"]].to_dataframe().reset_index()

    obs = obs.merge(metadata, on="station", how="left", validate="many_to_one")
    obs = obs.rename(columns={"latitude": "lat", "longitude": "lon"})
    obs["time"] = pd.to_datetime(obs["time"])
    obs = obs.loc[_valid_observation_mask(obs["obs"], obs["lat"], obs["lon"])].copy()
    obs["lon"] = normalize_longitudes(obs["lon"].to_numpy(float))
    attach_model_grid_and_month(model, obs)
    obs = obs.loc[np.isfinite(obs["model"]) & (obs["model"] >= 0.0)].copy()
    return _aggregate_gridcell_month(
        model,
        obs,
        dataset_label="AERONET land grid-cell-month pairs",
        point_prefix="LAND",
        count_stations=True,
    )


def man_observation_pairs(model: xr.DataArray, path: Path, year: int) -> pd.DataFrame:
    """Return one mean MAN pair per native model grid cell and calendar month."""
    with xr.open_dataset(path) as ds:
        required = {OBS_VAR, "Latitude", "Longitude", "time"}
        missing = required.difference(ds.variables)
        if missing:
            raise KeyError(f"Missing AERONET MAN variables: {sorted(missing)}")
        optional = [name for name in ["AERONET_Number", "Microtops_Number"] if name in ds]
        selected = ds[[OBS_VAR, "Latitude", "Longitude", *optional]].where(
            ds.time.dt.year == year, drop=True
        )
        raw = selected.to_dataframe().reset_index()

    raw = raw.rename(columns={OBS_VAR: "obs", "Latitude": "lat", "Longitude": "lon"})
    raw["time"] = pd.to_datetime(raw["time"])
    raw = raw.loc[_valid_observation_mask(raw["obs"], raw["lat"], raw["lon"])].copy()
    raw["lon"] = normalize_longitudes(raw["lon"].to_numpy(float))
    attach_model_grid_and_month(model, raw)
    raw = raw.loc[np.isfinite(raw["model"]) & (raw["model"] >= 0.0)].copy()
    return _aggregate_gridcell_month(
        model,
        raw,
        dataset_label="AERONET MAN grid-cell-month pairs",
        point_prefix="MAN",
        optional_count_columns=optional,
    )


def _empty_time_mean_table() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "dataset", "point_id", "target_grid", "temporal_aggregation",
        "model_lat_index", "model_lon_index", "ilat", "ilon", "lat", "lon",
        "first_month", "last_month", "matched_months", "valid_month_count",
        "obs", "model", "bias", "obs_monthly_std", "model_monthly_std",
        "n_obs", "n_observation_days",
    ])


def time_mean_grid_pairs(
    monthly_pairs: pd.DataFrame,
    *,
    dataset_label: str,
    point_prefix: str,
) -> pd.DataFrame:
    """Average matched cell-month pairs to one value per sampled 4 x 5 cell.

    Monthly cell means receive equal weight, regardless of how many stations or
    high-frequency records occurred in an individual month.  Observation and
    model means therefore use exactly the same temporal support in every cell.
    """
    if monthly_pairs.empty:
        return _empty_time_mean_table()
    required = {
        "month", "model_lat_index", "model_lon_index", "lat", "lon",
        "obs", "model", "n_obs", "n_observation_days",
    }
    missing = required.difference(monthly_pairs.columns)
    if missing:
        raise KeyError(f"Monthly pair table is missing columns: {sorted(missing)}")
    if monthly_pairs.duplicated(["month", "model_lat_index", "model_lon_index"]).any():
        raise ValueError("Monthly pair table contains duplicate model grid-cell/month rows")

    pairs = monthly_pairs.copy()
    pairs["month_period"] = pd.PeriodIndex(pairs["month"], freq="M")
    keys = ["model_lat_index", "model_lon_index"]
    grouped = (
        pairs.groupby(keys, sort=True, observed=True)
        .agg(
            lat=("lat", "first"),
            lon=("lon", "first"),
            first_month=("month_period", "min"),
            last_month=("month_period", "max"),
            matched_months=("month", lambda values: ",".join(sorted(values.astype(str)))),
            valid_month_count=("month", "size"),
            obs=("obs", "mean"),
            model=("model", "mean"),
            obs_monthly_std=("obs", lambda values: float(np.std(values.to_numpy(float), ddof=0))),
            model_monthly_std=("model", lambda values: float(np.std(values.to_numpy(float), ddof=0))),
            n_obs=("n_obs", "sum"),
            n_observation_days=("n_observation_days", "sum"),
        )
        .reset_index()
    )
    grouped["first_month"] = grouped["first_month"].astype(str)
    grouped["last_month"] = grouped["last_month"].astype(str)
    grouped["bias"] = grouped["model"] - grouped["obs"]
    grouped["ilat"] = grouped["model_lat_index"].astype(int)
    grouped["ilon"] = grouped["model_lon_index"].astype(int)
    grouped.insert(0, "temporal_aggregation", "equal mean over matched cell-month pairs")
    grouped.insert(0, "target_grid", TARGET_GRID_LABEL)
    grouped.insert(
        0,
        "point_id",
        point_prefix
        + "_TIME_MEAN_j"
        + grouped["model_lat_index"].astype(str)
        + "_i"
        + grouped["model_lon_index"].astype(str),
    )
    grouped.insert(0, "dataset", dataset_label)
    columns = [
        "dataset", "point_id", "target_grid", "temporal_aggregation",
        "model_lat_index", "model_lon_index", "ilat", "ilon", "lat", "lon",
        "first_month", "last_month", "matched_months", "valid_month_count",
        "obs", "model", "bias", "obs_monthly_std", "model_monthly_std",
        "n_obs", "n_observation_days",
    ]
    result = grouped[columns].sort_values(
        ["model_lat_index", "model_lon_index"]
    ).reset_index(drop=True)
    if result.duplicated(["model_lat_index", "model_lon_index"]).any():
        raise AssertionError("Time-mean table must contain only one row per model cell")
    return result


def _points_field(
    model: xr.DataArray,
    points: pd.DataFrame,
    column: str,
    *,
    dtype: str = "float32",
) -> xr.DataArray:
    values = np.full((model.sizes["lat"], model.sizes["lon"]), np.nan, dtype=float)
    if not points.empty:
        values[
            points["model_lat_index"].to_numpy(int),
            points["model_lon_index"].to_numpy(int),
        ] = points[column].to_numpy(float)
    return xr.DataArray(
        values.astype(dtype),
        dims=("lat", "lon"),
        coords={"lat": model.lat, "lon": model.lon},
    )


def write_matched_fields(
    output_path: Path,
    model: xr.DataArray,
    land: pd.DataFrame,
    man: pd.DataFrame,
    year: int,
) -> None:
    """Write plotted LAND and MAN time means as sparse fields on the full grid."""
    fields: dict[str, xr.DataArray] = {}
    for prefix, points in [("LAND", land), ("MAN", man)]:
        fields[f"AERONET_{prefix}_time_mean_AOD_550"] = _points_field(model, points, "obs")
        fields[f"model_{prefix}_matched_time_mean_AOD_550"] = _points_field(model, points, "model")
        fields[f"model_minus_AERONET_{prefix}"] = _points_field(model, points, "bias")
        fields[f"AERONET_{prefix}_valid_month_count"] = _points_field(
            model, points, "valid_month_count", dtype="float32"
        )
        fields[f"AERONET_{prefix}_observation_count"] = _points_field(
            model, points, "n_obs", dtype="float32"
        )
    matched = xr.Dataset(fields)
    matched.attrs.update({
        "year": year,
        "target_grid": "GEOS-Chem native global 4 x 5 degree grid",
        "spatial_matching": (
            "AERONET coordinates assigned to containing GEOS-Chem grid cells; "
            "observations averaged per source, calendar month, and cell"
        ),
        "model_sampling": "exact corresponding GEOS-Chem cell value; no interpolation",
        "temporal_aggregation": (
            "equal arithmetic mean over identical matched cell-month pairs in each cell"
        ),
        "figure_support": "same unique time-mean 4 x 5 cells in scatter and spatial plots",
    })
    matched.to_netcdf(output_path)


def write_method_file(
    output_dir: Path,
    year: int,
    land_monthly: pd.DataFrame,
    man_monthly: pd.DataFrame,
    land_time_mean: pd.DataFrame,
    man_time_mean: pd.DataFrame,
) -> None:
    land_months = sorted(land_monthly["month"].unique()) if not land_monthly.empty else []
    man_months = sorted(man_monthly["month"].unique()) if not man_monthly.empty else []
    land_raw_count = int(land_monthly["n_obs"].sum()) if "n_obs" in land_monthly else 0
    man_raw_count = int(man_monthly["n_obs"].sum()) if "n_obs" in man_monthly else 0
    text = f"""AERONET validation method
===========================

1. The GEOS-Chem input is required to use the native global 4 x 5 degree grid
   (46 latitude x 72 longitude cells) and to contain one record per calendar
   month in {year}.
2. Each valid AERONET coordinate is assigned to the GEOS-Chem grid cell that
   contains it. The true 4 x 5 cell boundaries are used, including the 2-degree
   polar boxes and the periodic cell centred at 180 degrees longitude.
3. Within LAND and MAN separately, all valid observations in the same calendar
   month and model cell are averaged to one AERONET cell-month value. LAND thus
   averages station-month records, while MAN averages its valid raw records.
4. Each AERONET cell-month mean is compared with the exact GEOS-Chem value at
   the corresponding cell and month. The model is not bilinearly interpolated
   to station or ship coordinates.
5. Final plotted values are equal-weight arithmetic means over the identical
   matched cell-month pairs in each grid cell. Therefore the scatter plot and
   the spatial plot use exactly the same unique 4 x 5 degree grid cells.
6. LAND and MAN remain separate validation panels; their observations are not
   pooled together before averaging.
7. A raw observation is eligible only when AOD is finite and 0 < AOD <= 5, its
   coordinates are physical, the same model month exists, and the corresponding
   model cell value is finite and nonnegative.
8. Metrics are unweighted across retained sampled grid cells. No area weight is
   used because sparse AERONET sampling does not measure complete cell area.
9. LAND reduced {land_raw_count:,} valid station-month records to
   {len(land_monthly):,} cell-month pairs over {len(land_months)} month(s)
   ({land_months[0] if land_months else 'none'} to {land_months[-1] if land_months else 'none'}),
   then to {len(land_time_mean):,} unique plotted 4 x 5 cells.
10. MAN reduced {man_raw_count:,} valid raw records to {len(man_monthly):,}
    cell-month pairs over {len(man_months)} month(s)
    ({man_months[0] if man_months else 'none'} to {man_months[-1] if man_months else 'none'}),
    then to {len(man_time_mean):,} unique plotted 4 x 5 cells.
11. Bias is model minus observation. No value-based outlier removal beyond the
    physical AOD validity range is applied.

Figure preparation (GRL / AGU):
- Spatial column order: model (a)/(d), observation (b)/(e), model minus observation (c)/(f).
- Each spatial subplot has its own Model / Observation / Model − Observation title.
- Final spatial figure size: {FIGURE_WIDTH_MM:g} x {SPATIAL_FIGURE_HEIGHT_MM:g} mm.
- Final scatter figure size: {FIGURE_WIDTH_MM:g} x {SCATTER_FIGURE_HEIGHT_MM:g} mm.
- Font: {FONT_FAMILY}; ticks/statistics {TICK_FONT_SIZE:g} pt, titles/axis labels
  {TITLE_FONT_SIZE:g} pt, parenthesized lowercase panel letters {PANEL_LABEL_FONT_SIZE:g} pt.
- Raster export: {EXPORT_DPI} dpi PNG (RGB) and lossless uncompressed TIFF (CMYK).
- PDF: embedded TrueType fonts and vector coastlines/text; cell meshes and
  scatter points are rasterized at {EXPORT_DPI} dpi.
- Coastlines, graticules and other visible linework are at least {MIN_LINE_WIDTH:g} pt.
- Longitude/latitude labels are included; captions remain outside the graphic.
- Spatial statistics sit outside the globes so no sampled grid cells are hidden.
- Exact canvas dimensions are preserved: no bbox_inches='tight' resizing.
"""
    (output_dir / "validation_method.txt").write_text(text, encoding="utf-8")


def remove_obsolete_outputs(output_dir: Path, year: int) -> None:
    """Remove products from the superseded station/interpolation workflow."""
    obsolete = [
        f"land_station_month_pairs_{year}.csv",
        f"spatiotemporal_validation_pairs_{year}.csv",
        f"scatter_spatiotemporal_pairs_{year}.png",
        f"scatter_spatiotemporal_pairs_{year}.pdf",
        f"spatial_spatiotemporal_pairs_robinson_{year}.png",
        f"spatial_spatiotemporal_pairs_robinson_{year}.pdf",
        f"land_monthly_collocation_{year}.csv",
        f"ocean_monthly_collocation_{year}.csv",
        f"man_observation_pairs_{year}.csv",
        f"scatter_time_mean_gridcells_{year}.png",
        f"scatter_time_mean_gridcells_{year}.pdf",
        f"spatial_time_mean_4x5_robinson_{year}.png",
        f"spatial_time_mean_4x5_robinson_{year}.pdf",
    ]
    for name in obsolete:
        path = output_dir / name
        if path.is_file():
            path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DATA / "data_aod/m/aod_m_2023.nc")
    parser.add_argument("--land", type=Path, default=(DATA / "evaluation" / "raw" / "DATA_AERONET_LAND.nc"))
    parser.add_argument("--ocean", type=Path, default=(DATA / "evaluation" / "raw" / "DATA_AERONET_MAN.nc"))
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--output-dir", type=Path, default=(FIGURES / "supplementary" / "derived" / "figs2_aeronet_spatial"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    remove_obsolete_outputs(args.output_dir, args.year)

    model = open_model(args.model, args.year)
    land_monthly = land_station_pairs(model, args.land, args.year)
    man_monthly = man_observation_pairs(model, args.ocean, args.year)
    land = time_mean_grid_pairs(
        land_monthly,
        dataset_label="AERONET land 4x5 matched-cell time means",
        point_prefix="LAND",
    )
    man = time_mean_grid_pairs(
        man_monthly,
        dataset_label="AERONET MAN 4x5 matched-cell time means",
        point_prefix="MAN",
    )

    panels = [
        {
            "label": "AERONET land",
            "scatter_title": "AERONET LAND",
            "points": land,
            "unit": "",
            "field_label": r"AOD$_{550}$",
        },
        {
            "label": "AERONET MAN",
            "scatter_title": "AERONET MAN",
            "points": man,
            "unit": "",
            "field_label": r"AOD$_{550}$",
        },
    ]
    metrics = metrics_frame(panels)
    all_monthly = pd.concat([land_monthly, man_monthly], ignore_index=True, sort=False)
    all_time_mean = pd.concat([land, man], ignore_index=True, sort=False)

    land_monthly.to_csv(
        args.output_dir / f"land_gridcell_month_pairs_{args.year}.csv", index=False
    )
    man_monthly.to_csv(
        args.output_dir / f"man_gridcell_month_pairs_{args.year}.csv", index=False
    )
    all_monthly.to_csv(
        args.output_dir / f"monthly_gridcell_validation_pairs_{args.year}.csv", index=False
    )
    land.to_csv(
        args.output_dir / f"land_time_mean_grid_points_{args.year}.csv", index=False
    )
    man.to_csv(
        args.output_dir / f"man_time_mean_grid_points_{args.year}.csv", index=False
    )
    all_time_mean.to_csv(
        args.output_dir / f"time_mean_validation_points_{args.year}.csv", index=False
    )
    metrics.to_csv(
        args.output_dir / f"validation_metrics_{args.year}.csv",
        index=False,
        float_format="%.8g",
    )
    write_matched_fields(
        args.output_dir / f"time_mean_matched_fields_{args.year}.nc",
        model,
        land,
        man,
        args.year,
    )
    write_method_file(
        args.output_dir,
        args.year,
        land_monthly,
        man_monthly,
        land,
        man,
    )

    plot_aeronet_grl_figures(panels, args.output_dir, args.year)

    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(
        f"LAND: {len(land_monthly):,} cell-month pairs -> "
        f"{len(land):,} unique plotted 4x5 cells"
    )
    print(
        f"MAN: {len(man_monthly):,} cell-month pairs from "
        f"{int(man_monthly['n_obs'].sum()) if 'n_obs' in man_monthly else 0:,} observations "
        f"-> {len(man):,} unique plotted 4x5 cells"
    )
    print(
        f"GRL figures: spatial {FIGURE_WIDTH_MM:g} x {SPATIAL_FIGURE_HEIGHT_MM:g} mm; "
        f"scatter {FIGURE_WIDTH_MM:g} x {SCATTER_FIGURE_HEIGHT_MM:g} mm; "
        f"{EXPORT_DPI} dpi PNG / CMYK TIFF / embedded-font PDF"
    )
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
