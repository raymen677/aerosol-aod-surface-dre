"""Figure S4. CERES surface LW and SW spatial comparisons.

Rebuild the matched CERES and model fields from the evaluation inputs.

Run from the archive root with python codes/supplementary/figs4_ceres_spatial.py
Default output stem is figures/supplementary/figs4_ceres_spatial.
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
from typing import Sequence

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from PIL import Image

import numpy as np
from conservative_regrid import cosine_weights
import pandas as pd
import xarray as xr

from conservative_regrid import (
    conservative_area_average as _conservative_area_average,
    grid_cell_area_weights as _shared_grid_cell_area_weights,
)
from validation_common import (
    BIAS_CMAP,
    FIELD_CMAP,
    FIT_COLOR,
    OBS_COLOR,
    ONE_TO_ONE_COLOR,
    _robust_field_limits,
    _scatter_limits,
    metrics_for_table,
    metrics_frame,
    normalize_longitudes,
    plot_spatial_field,
    valid_point_table,
)


TARGETS = OrderedDict([
    ("All-sky LW surface", {
        "pm": "RadAllSkyLWSurf_PM",
        "model": "RadAllSkyLWSurf_BASE",
        "obs": "AllSkyLWSurf",
        "short": "AllSkyLWSurf",
    }),
    ("All-sky SW surface", {
        "pm": "RadAllSkySWSurf_PM",
        "model": "RadAllSkySWSurf_BASE",
        "obs": "AllSkySWSurf",
        "short": "AllSkySWSurf",
    }),
])


# Final publication size, not an oversized canvas that must be shrunk later.
# Reuse the existing AERONET 170 mm double-column canvas and 6--8 pt
# final-size typography. These are publication-layout defaults; verify the
# journal graphics requirements when submitting.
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
    """Return CERES-only plotting settings without changing other workflows."""
    return {
        "font.family": [FONT_FAMILY, "DejaVu Sans"],
        "font.sans-serif": [FONT_FAMILY, "DejaVu Sans"],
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
    stem = FIGURES / "supplementary" / "figs4_ceres_spatial"
    stem.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(grl_plot_rcparams()):
        for suffix in ("png", "pdf"):
            fig.savefig(stem.with_suffix("." + suffix), dpi=EXPORT_DPI,
                        bbox_inches=None, facecolor="white", edgecolor="white")



def _ceres_metric_text(points: pd.DataFrame, *, compact: bool = False) -> str:
    """Report the unchanged area-weighted metrics at final-size precision."""
    metrics = metrics_for_table(points)
    r = float(metrics["R"])
    nmb = float(metrics["NMB_pct"])
    rmse = float(metrics["RMSE"])
    r_text = f"{r:.2f}" if np.isfinite(r) else "NA"
    nmb_text = f"{nmb:+.2f}%".replace("-", "−") if np.isfinite(nmb) else "NA"
    rmse_text = f"{rmse:.2f}" if np.isfinite(rmse) else "NA"
    weighting = "Area-weighted" if metrics["weighting"] == "grid-cell area" else "Unweighted"
    if compact:
        return (
            f"N = {int(metrics['N']):,}; R = {r_text}\n"
            f"NMB = {nmb_text}; RMSE = {rmse_text}"
        )
    return (
        f"{weighting}\n"
        f"N = {int(metrics['N']):,}\n"
        f"R = {r_text}\n"
        f"NMB = {nmb_text}\n"
        f"RMSE = {rmse_text}"
    )


def _setup_ceres_robinson_axis(ax) -> None:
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


def build_ceres_spatial_figure(panels: Sequence[dict]) -> mpl.figure.Figure:
    """Build LW/SW Robinson maps in model, observation, difference order."""
    if len(panels) != 2:
        raise ValueError("CERES spatial figure requires separate LW and SW panels")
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
                ax.set_gid(f"ceres-map-{row}-{field}")
                ax.set_anchor("S")
                _setup_ceres_robinson_axis(ax)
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
                    # hide radiative-flux patterns or matched grid cells.
                    fig.text(
                        left + 2.0 * (width + gap) + width / 2.0,
                        row_bottoms[row] - 0.035,
                        _ceres_metric_text(points, compact=True),
                        ha="center", va="top", fontsize=METRIC_FONT_SIZE,
                        linespacing=1.1, gid=f"ceres-metrics-{row}",
                    )
            # One shared flux scale for model/observation within each row;
            # a separate symmetric scale retains model minus observation.
            for is_bias, artist in ((False, artists[0]), (True, artists[2])):
                cax = fig.add_axes([
                    left + (2.0 * (width + gap) if is_bias else 0.06 * width),
                    colorbar_bottoms[row],
                    width if is_bias else 2.0 * width + gap - 0.12 * width,
                    0.023,
                ])
                cax.set_gid(f"ceres-colorbar-{row}-{'bias' if is_bias else 'flux'}")
                cb = fig.colorbar(
                    artist, cax=cax, orientation="horizontal",
                    extend="both" if is_bias else "max",
                )
                cb.set_label(
                    f"Model − observation ({panel['unit']})" if is_bias
                    else f"{panel.get('field_label', 'Flux')} ({panel['unit']})",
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


def build_ceres_scatter_figure(panels: Sequence[dict]) -> mpl.figure.Figure:
    """Build the existing observation-x/model-y comparison at final print size."""
    if len(panels) != 2:
        raise ValueError("CERES scatter figure requires separate LW and SW panels")
    with mpl.rc_context(grl_plot_rcparams()):
        fig, axes = plt.subplots(
            1, 2, figsize=(FIGURE_WIDTH_MM / 25.4, SCATTER_FIGURE_HEIGHT_MM / 25.4),
        )
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.905, wspace=0.28)
        for index, (ax, panel) in enumerate(zip(axes, panels)):
            ax.set_gid(f"ceres-scatter-{index}")
            points = panel["points"]
            metrics = metrics_for_table(points)
            lo, hi = _scatter_limits(points)
            ax.scatter(
                points["obs"], points["model"], s=3.0,
                color=OBS_COLOR, alpha=0.45, edgecolors="none", linewidths=0.0,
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
            ax.set_xlabel(f"CERES ({panel['unit']})", labelpad=2.0)
            ax.set_ylabel(f"GEOS-Chem BASE ({panel['unit']})", labelpad=2.0)
            ax.set_title(panel.get("scatter_title", panel["label"]), pad=4.0)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(which="both", top=True, right=True, pad=2.0)
            ax.text(
                0.04, 0.96, _ceres_metric_text(points), transform=ax.transAxes,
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


def plot_ceres_grl_figures(panels: Sequence[dict], output_dir: Path, year: int) -> None:
    """Export both validation figures without changing the underlying pairs."""
    for builder, filename in (
        (build_ceres_scatter_figure, f"scatter_time_mean_{year}"),
        (build_ceres_spatial_figure, f"spatial_time_mean_robinson_{year}"),
    ):
        fig = builder(panels)
        try:
            save_grl_figure(fig, Path(output_dir) / filename)
        finally:
            plt.close(fig)


def common_month_indices(
    model_time,
    obs_time,
    year: int,
) -> tuple[np.ndarray, np.ndarray, list[pd.Period]]:
    """Return one-to-one indices for the common calendar months in ``year``."""
    model_period = pd.DatetimeIndex(model_time).to_period("M")
    obs_period = pd.DatetimeIndex(obs_time).to_period("M")
    model_selected = model_period[model_period.year == year]
    obs_selected = obs_period[obs_period.year == year]
    common = sorted(set(model_selected) & set(obs_selected))
    if not common:
        raise ValueError(f"No common model/CERES months found for {year}")

    # Silent selection of the first duplicate month can create a false match.
    # Fail loudly instead, since monthly products should have unique timestamps.
    for label, periods in (("model", model_selected), ("CERES", obs_selected)):
        duplicated = periods[periods.duplicated()].unique()
        if len(duplicated):
            raise ValueError(f"Duplicate {label} months found: {list(duplicated)}")

    midx = np.array([np.flatnonzero(model_period == period)[0] for period in common], dtype=int)
    oidx = np.array([np.flatnonzero(obs_period == period)[0] for period in common], dtype=int)
    return midx, oidx, common


def coordinate_edges(
    centers: np.ndarray,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> np.ndarray:
    """Infer edges from monotonically increasing cell centers."""
    centers = np.asarray(centers, dtype=float)
    if centers.ndim != 1 or centers.size < 1:
        raise ValueError("Coordinates must be one-dimensional and non-empty")
    if not np.all(np.isfinite(centers)) or np.any(np.diff(centers) <= 0):
        raise ValueError("Coordinates must be finite and strictly increasing")
    if centers.size == 1:
        if lower is None or upper is None or not upper > lower:
            raise ValueError("A singleton coordinate requires valid lower and upper bounds")
        return np.array([lower, upper], dtype=float)
    edges = np.empty(centers.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    edges[0] = centers[0] - 0.5 * (centers[1] - centers[0]) if lower is None else lower
    edges[-1] = centers[-1] + 0.5 * (centers[-1] - centers[-2]) if upper is None else upper
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Inferred cell edges are not strictly increasing")
    return edges


def model_latitude_edges(centers: np.ndarray) -> np.ndarray:
    """Infer GEOS-Chem latitude cell edges, including its polar cells.

    The 4x5 GEOS-Chem grid stored here has centers ``-89, -86, -82, ...,
    86, 89``. The first and last cells are 2 degrees wide, while the interior
    cells are 4 degrees wide; a simple midpoint between ``-89`` and ``-86``
    would incorrectly create 2.5/3.5-degree polar-adjacent cells. This helper
    preserves the usual GEOS-Chem bounds ``[-90, -88, -84, ..., 88, 90]``.
    """
    centers = np.asarray(centers, dtype=float)
    if centers.size < 3:
        return coordinate_edges(centers, lower=-90.0, upper=90.0)
    differences = np.diff(centers)
    interior_spacing = float(np.median(differences[1:-1]))
    polar_spacing = float(differences[0])
    if (
        not np.isfinite(interior_spacing)
        or interior_spacing <= 0.0
        or not np.isclose(differences[-1], polar_spacing)
        or not np.isclose(polar_spacing, interior_spacing - 1.0)
    ):
        return coordinate_edges(centers, lower=-90.0, upper=90.0)

    edges = np.empty(centers.size + 1, dtype=float)
    edges[0] = -90.0
    edges[-1] = 90.0
    edges[1] = centers[1] - 0.5 * interior_spacing
    edges[2:-1] = 0.5 * (centers[1:-1] + centers[2:])
    edges[-2] = centers[-2] + 0.5 * interior_spacing
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Inferred model latitude edges are not strictly increasing")
    return edges


def latitude_overlap_weights(
    source_lat: np.ndarray,
    target_lat: np.ndarray,
    *,
    target_edges: np.ndarray | None = None,
) -> np.ndarray:
    """Return spherical-latitude overlap weights, shape (target, source)."""
    source_edges = coordinate_edges(np.asarray(source_lat, dtype=float), lower=-90.0, upper=90.0)
    if target_edges is None:
        target_edges = coordinate_edges(np.asarray(target_lat, dtype=float), lower=-90.0, upper=90.0)
    else:
        target_edges = np.asarray(target_edges, dtype=float)
        if target_edges.size != np.asarray(target_lat).size + 1:
            raise ValueError("target_edges must have one more element than target_lat")
    source_lo = np.deg2rad(source_edges[:-1])[None, :]
    source_hi = np.deg2rad(source_edges[1:])[None, :]
    target_lo = np.deg2rad(target_edges[:-1])[:, None]
    target_hi = np.deg2rad(target_edges[1:])[:, None]
    lo = np.maximum(source_lo, target_lo)
    hi = np.minimum(source_hi, target_hi)
    return np.maximum(0.0, np.sin(hi) - np.sin(lo))


def periodic_longitude_overlap_weights(
    source_lon: np.ndarray,
    target_lon: np.ndarray,
) -> np.ndarray:
    """Return periodic longitude-overlap weights, shape (target, source).

    Longitudes are treated as cell centers on a global periodic grid. The
    returned weights are in radians of longitude; multiplying by the latitude
    weights gives the spherical cell-area overlap. The implementation handles
    target cells crossing the -180/180 seam (including the GEOS-Chem -180
    degree column).
    """
    source_input = np.mod(np.asarray(source_lon, dtype=float), 360.0)
    target_input = np.mod(np.asarray(target_lon, dtype=float), 360.0)
    source = source_input.copy()
    target = target_input.copy()
    if source.ndim != 1 or target.ndim != 1 or source.size < 2 or target.size < 1:
        raise ValueError("Longitude coordinates must be one-dimensional")
    if np.unique(source).size != source.size or np.unique(target).size != target.size:
        raise ValueError("Longitude coordinates must not contain duplicates")

    source = np.sort(source)
    target = np.sort(target)

    source_gap_wrap = source[0] + 360.0 - source[-1]
    source_edges = np.empty(source.size + 1, dtype=float)
    source_edges[1:-1] = 0.5 * (source[:-1] + source[1:])
    source_edges[0] = source[0] - 0.5 * source_gap_wrap
    source_edges[-1] = source[-1] + 0.5 * source_gap_wrap

    target_prev_gap = np.mod(target - np.roll(target, 1), 360.0)
    target_next_gap = np.mod(np.roll(target, -1) - target, 360.0)
    target_lo = target - 0.5 * target_prev_gap
    target_hi = target + 0.5 * target_next_gap

    source_lo = source_edges[:-1]
    source_hi = source_edges[1:]
    weights = np.zeros((target.size, source.size), dtype=float)
    for shift in (-360.0, 0.0, 360.0):
        lo = np.maximum(target_lo[:, None] + shift, source_lo[None, :])
        hi = np.minimum(target_hi[:, None] + shift, source_hi[None, :])
        weights += np.maximum(0.0, hi - lo)
    # The overlap calculation is easiest in sorted [0, 360) coordinates, but
    # callers expect rows/columns in exactly the order of their input arrays.
    # In particular, GEOS-Chem's -180, -175, ... longitude order is not the
    # same as the sorted modulo-360 order 0, 5, ..., 355.
    source_order = np.argsort(source_input)
    target_order = np.argsort(target_input)
    weights_in_input_order = np.empty_like(weights)
    weights_in_input_order[np.ix_(target_order, source_order)] = weights
    return np.deg2rad(weights_in_input_order)


def grid_cell_area_weights(
    latitude: np.ndarray,
    longitude: np.ndarray,
    *,
    latitude_edges: np.ndarray | None = None,
) -> np.ndarray:
    """Return exact spherical target-cell areas on a unit sphere."""
    return _shared_grid_cell_area_weights(
        latitude,
        longitude,
        latitude_edges=latitude_edges,
    )


def area_weighted_regrid_to_model_grid(
    native: xr.DataArray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    *,
    target_lat_edges: np.ndarray | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Conservatively aggregate monthly CERES fields to model 4 x 5 cells."""
    if set(native.dims) != {"time", "lat", "lon"}:
        raise ValueError(f"Expected native dimensions time/lat/lon, got {native.dims}")
    return _conservative_area_average(
        native,
        target_lat,
        target_lon,
        target_lat_edges=target_lat_edges,
        field_name=f"{native.name or 'CERES_field'}_on_model_grid",
        coverage_name=f"{native.name or 'CERES_field'}_finite_area_fraction",
    )


def complete_month_match(
    model_monthly: xr.DataArray,
    observation_monthly: xr.DataArray,
    coverage: xr.DataArray,
    minimum_coverage: float = 1.0,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Count paired months and require every common month at each grid cell."""
    model_monthly, observation_monthly, coverage = xr.align(
        model_monthly,
        observation_monthly,
        coverage,
        join="exact",
    )
    valid_month = (
        np.isfinite(model_monthly)
        & np.isfinite(observation_monthly)
        & (coverage >= minimum_coverage - 1.0e-12)
    )
    return valid_month.sum("time").astype("int16"), valid_month.all("time")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DATA / "evaluation/raw/base_used_dre_m_2023.nc")
    parser.add_argument("--ceres", type=Path, default=(DATA / "evaluation" / "raw" / "DATA_CERES_MONTHLY.nc"))
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--lat-min", type=float, default=-90.0)
    parser.add_argument(
        "--min-spatial-coverage",
        type=float,
        default=1.0,
        help=(
            "Minimum finite CERES source-cell area fraction required in every "
            "common month for a model cell (default: 1.0; strict matching)."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=(FIGURES / "supplementary" / "derived" / "figs4_ceres_spatial"))
    return parser.parse_args()


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=float).ravel()
    weights = np.asarray(weights, dtype=float).ravel()
    good = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(good):
        return np.nan
    return float(np.sum(values[good] * weights[good]) / np.sum(weights[good]))


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.min_spatial_coverage <= 1.0:
        raise ValueError("--min-spatial-coverage must be between 0 and 1")
    if args.lat_min < -90.0 or args.lat_min > 90.0:
        raise ValueError("--lat-min must be between -90 and 90 degrees")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_vars = sorted({name for meta in TARGETS.values() for name in (meta["model"], meta["pm"])})
    obs_vars = [meta["obs"] for meta in TARGETS.values()]
    with xr.open_dataset(args.model) as ds_model, xr.open_dataset(args.ceres) as ds_obs:
        missing_model = [name for name in model_vars if name not in ds_model]
        missing_obs = [name for name in obs_vars if name not in ds_obs]
        if missing_model or missing_obs:
            raise KeyError(f"Missing model variables {missing_model}; missing CERES variables {missing_obs}")

        midx, oidx, common = common_month_indices(ds_model.time.values, ds_obs.time.values, args.year)
        model = ds_model[model_vars].isel(time=midx).load().sortby("lat")
        model = model.assign_coords(lon=normalize_longitudes(model.lon.values)).sortby("lon")
        model_lat_all = np.asarray(model.lat.values, dtype=float)
        model_lat_edges = model_latitude_edges(model_lat_all)
        model_lon = np.asarray(model.lon.values, dtype=float)

        # Keep the complete model latitude grid while regridding. This is
        # important when --lat-min is used: the area of the first retained cell
        # must remain its original cell area, not be extended to the cutoff.
        obs_native = ds_obs[obs_vars].isel(time=oidx).load().sortby("lat")

    keep_lat = model_lat_all >= args.lat_min
    if not np.any(keep_lat):
        raise ValueError(f"No model latitude cells remain for --lat-min={args.lat_min}")

    model_full = model
    model = model_full.sel(lat=model_lat_all[keep_lat])
    area_full = cosine_weights(model_lat_all, model_lon)
    area = area_full[keep_lat, :]

    panels = []
    all_tables = []
    matched = xr.Dataset(coords={"lat": model.lat, "lon": model.lon})

    for key, meta in TARGETS.items():
        # Regrid CERES month-by-month. Doing this after the annual mean would
        # permit a missing month to disappear under skipna=True and would not
        # satisfy the requested per-grid-cell temporal matching.
        obs_on_model_full, coverage_full = area_weighted_regrid_to_model_grid(
            obs_native[meta["obs"]],
            model_lat_all,
            model_lon,
            target_lat_edges=model_lat_edges,
        )
        obs_on_model = obs_on_model_full.sel(lat=model.lat)
        coverage = coverage_full.sel(lat=model.lat)
        mod_monthly = model[meta["model"]]

        valid_month_count, complete_match = complete_month_match(
            mod_monthly,
            obs_on_model,
            coverage,
            minimum_coverage=args.min_spatial_coverage,
        )

        # No skipna mean is used for retained cells: a cell is either complete
        # for every common month or is removed from both products.
        mod_time_mean = mod_monthly.where(complete_match).mean("time", skipna=False)
        obs_time_mean = obs_on_model.where(complete_match).mean("time", skipna=False)
        min_coverage = coverage.min("time", skipna=False)
        valid = (
            np.asarray(complete_match.values, dtype=bool)
            & np.isfinite(mod_time_mean.values)
            & np.isfinite(obs_time_mean.values)
        )

        lon2d, lat2d = np.meshgrid(model.lon.values, model.lat.values)
        points = valid_point_table(
            obs_time_mean.values,
            mod_time_mean.values,
            lon2d,
            lat2d,
            extra_mask=valid,
        )
        ilat, ilon = np.indices(mod_time_mean.shape)
        points.insert(0, "area_weight", area[valid].ravel())
        points.insert(0, "min_ceres_spatial_coverage", min_coverage.values[valid].ravel())
        points.insert(0, "valid_month_count", valid_month_count.values[valid].ravel())
        points.insert(0, "ilon", ilon[valid].ravel())
        points.insert(0, "ilat", ilat[valid].ravel())
        points.insert(0, "spatial_regridding", "conservative spherical-area average")
        points.insert(0, "target_grid", "GEOS-Chem 4x5")
        points.insert(0, "dataset", key)
        all_tables.append(points)
        panels.append({
            "label": key,
            "points": points,
            "unit": r"W m$^{-2}$",
            "field_label": "Flux",
        })

        short = meta["short"]
        matched[f"CERES_{short}_time_mean_on_model_grid"] = obs_time_mean.astype("float32")
        matched[f"model_BASE_{short}_time_mean"] = mod_time_mean.astype("float32")
        matched[f"model_BASE_minus_CERES_{short}"] = (mod_time_mean - obs_time_mean).astype("float32")
        matched[f"model_PM_DRE_{short}_time_mean"] = model[meta["pm"]].where(complete_match).mean(
            "time", skipna=False
        ).astype("float32")
        matched[f"{short}_valid_month_count"] = valid_month_count
        matched[f"{short}_minimum_CERES_spatial_coverage"] = min_coverage.astype("float32")
        matched[f"{short}_complete_match"] = complete_match.astype("uint8")

    point_table = pd.concat(all_tables, ignore_index=True)
    metrics = metrics_frame(panels)

    # Explicitly report spatial area-weighted annual means alongside the
    # area-weighted validation statistics. area_weight is proportional to the
    # cos(latitude); its absolute Earth-radius factor cancels.
    weighted_summary = []
    for panel in panels:
        points = panel["points"]
        weights = points["area_weight"].to_numpy(float)
        weighted_summary.append({
            "dataset": panel["label"],
            "area_weighted_observation_mean": weighted_mean(points["obs"], weights),
            "area_weighted_model_mean": weighted_mean(points["model"], weights),
            "area_weighted_bias_mean": weighted_mean(points["bias"], weights),
            "matched_area_fraction_of_target_domain": float(
                np.sum(weights) / np.sum(area)
            ) if np.sum(area) > 0 else np.nan,
        })
    metrics = metrics.merge(pd.DataFrame(weighted_summary), on="dataset", how="left")

    point_table.to_csv(args.output_dir / f"time_mean_validation_points_{args.year}.csv", index=False)
    metrics.to_csv(args.output_dir / f"validation_metrics_{args.year}.csv", index=False, float_format="%.8g")

    matched["model_grid_cell_area_relative"] = xr.DataArray(
        area.astype("float32"), dims=("lat", "lon"), coords={"lat": model.lat, "lon": model.lon}
    )
    matched.attrs.update({
        "year": args.year,
        "target_grid": "GEOS-Chem native global 4 x 5 degree grid",
        "target_grid_dimensions": f"{model.sizes['lat']} latitude x {model.sizes['lon']} longitude",
        "latitude_domain": f"{args.lat_min:g} to 90 degrees north",
        "common_months": ", ".join(str(period) for period in common),
        "common_month_count": len(common),
        "temporal_matching": (
            "monthly fields paired by identical calendar month; a grid cell is "
            "retained only when both products are finite in every common month"
        ),
        "temporal_aggregation": "equal-weight arithmetic mean over all common months after complete-cell filtering",
        "spatial_pairing": (
            "CERES 1-degree monthly fields area-weighted onto the complete GEOS-Chem "
            "model grid using spherical cell-overlap weights; no annual-mean linear interpolation"
        ),
        "minimum_CERES_spatial_coverage": args.min_spatial_coverage,
        "area_weighting": (
            "validation metrics and reported spatial means use GEOS-Chem target-cell "
            "areas; model_grid_cell_area_relative is proportional to "
            "sin(latitude_hi)-sin(latitude_lo) times longitude width"
        ),
        "direct_comparison": "model BASE total flux versus CERES total flux",
        "PM_DRE_note": "PM fields are aerosol radiative effects and are not directly compared with CERES total flux",
        "metrics": "area-weighted across the exact complete-month point support shown in both figures",
    })
    matched.to_netcdf(args.output_dir / f"time_mean_matched_fields_{args.year}.nc")

    note = [
        "CERES validation variable pairing and matching method",
        "=======================================================",
        "",
        "1. CERES monthly fields are area-weighted from their native 1-degree",
        "   grid to the complete GEOS-Chem grid separately for every common",
        "   month. The -180/180 longitude seam is treated as periodic.",
        "2. The common time support is the intersection of calendar months in",
        f"   {args.year}; this run matched {len(common)} month(s): {', '.join(str(p) for p in common)}.",
        "3. A model-grid cell is discarded from both products if either product",
        "   is missing in any common month, or if the CERES finite-source area",
        f"   fraction is below {args.min_spatial_coverage:.6g} in any month.",
        "4. Retained annual values are equal-weight means of the same complete",
        "   common months. Spatial metrics and annual spatial summary means are",
        "   weighted by the spherical area of each retained model grid cell.",
        "",
        "CERES provides total radiation fluxes. The model *_PM variables are",
        "particulate-matter direct radiative effects, not total fluxes.",
        "Therefore direct validation uses:",
        "",
    ]
    for label, meta in TARGETS.items():
        note.append(
            f"- {label}: {meta['model']} vs CERES {meta['obs']}; "
            f"{meta['pm']} is saved only for context."
        )
    (args.output_dir / "validation_method.txt").write_text("\n".join(note) + "\n", encoding="utf-8")

    pairing_note = [
        "CERES validation variable pairing",
        "=================================",
        "",
        "CERES provides total radiation fluxes. The model *_PM variables are",
        "particulate-matter direct radiative effects, not total fluxes.",
        "Therefore direct validation uses:",
        "",
    ]
    for label, meta in TARGETS.items():
        pairing_note.append(
            f"- {label}: {meta['model']} vs CERES {meta['obs']}; "
            f"{meta['pm']} is saved only for context."
        )
    (args.output_dir / "variable_pairing_note.txt").write_text(
        "\n".join(pairing_note) + "\n", encoding="utf-8"
    )

    plot_ceres_grl_figures(panels, args.output_dir, args.year)
    figure_note = [
        "CERES figure layout and export settings",
        "======================================",
        "Spatial column order: Model; Observation; Model minus observation.",
        "Each spatial subplot has its own title: Model; Observation; Model − Observation.",
        "Panel labels: (a), (b), (c), (d), (e), (f); scatter panels: (a), (b).",
        f"Spatial figure: {FIGURE_WIDTH_MM:g} x {SPATIAL_FIGURE_HEIGHT_MM:g} mm.",
        f"Scatter figure: {FIGURE_WIDTH_MM:g} x {SCATTER_FIGURE_HEIGHT_MM:g} mm.",
        f"Font: {FONT_FAMILY}; titles/axis labels {TITLE_FONT_SIZE:g} pt; "
        f"ticks/statistics {TICK_FONT_SIZE:g} pt; panel labels {PANEL_LABEL_FONT_SIZE:g} pt.",
        f"Export: {EXPORT_DPI} dpi RGB PNG and CMYK TIFF; PDF with embedded TrueType fonts.",
        "The PDF retains vector text/coastlines and rasterizes cell fills at the export resolution.",
        "Physical canvas size is preserved (no bbox_inches='tight' cropping).",
        "Spatial statistics are outside the maps; RMSE uses the flux unit W m^-2.",
        "The area-weighted statistics, matched grid cells, and model-minus-observation bias are unchanged.",
        "These defaults follow the existing AERONET publication layout; check current journal requirements at submission.",
    ]
    (args.output_dir / "figure_layout_note.txt").write_text(
        "\n".join(figure_note) + "\n", encoding="utf-8"
    )

    panel_counts = ", ".join(f"{panel['label']}={len(panel['points']):,}" for panel in panels)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Common months: {len(common)}; complete matched cells per panel: {panel_counts}")
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
