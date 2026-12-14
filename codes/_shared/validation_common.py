"""Shared plotting and statistics for the four 2023 validation workflows.

Every validation script passes the same point table to both the scatter plot
and the Robinson spatial plot.  Metrics use ``area_weight`` when that column is
present in the point table; otherwise each visible point has one vote:

N     = number of finite observation/model pairs
R     = Pearson spatial correlation
NMB   = 100 * sum(model - observation) / sum(observation)
RMSE  = sqrt(mean((model - observation)**2))

The displayed regression is least squares constrained through the origin:
model = slope * observation.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

import cartopy.crs as ccrs
import cartopy.feature as cfeature

OBS_COLOR = "#0072B2"
FIT_COLOR = "#D55E00"
ONE_TO_ONE_COLOR = "#303030"
FIELD_CMAP = LinearSegmentedColormap.from_list(
    "validation_field",
    ["#FFF7EC", "#FDD49E", "#FC8D59", "#D7301F", "#7F0000"],
    N=256,
)
BIAS_CMAP = LinearSegmentedColormap.from_list(
    "validation_bias",
    ["#2166AC", "#67A9CF", "#D1E5F0", "#F7F7F7", "#FDDBC7", "#EF8A62", "#B2182B"],
    N=256,
)

# Native GEOS-Chem global 4 x 5 degree grid.  The latitude grid has 2-degree
# polar boxes and 4-degree interior boxes; longitude boxes are 5 degrees wide
# and the cell centred at -180 degrees crosses the map seam.
MODEL_4X5_LAT = np.array(
    [-89.0, -86.0, *np.arange(-82.0, 83.0, 4.0), 86.0, 89.0],
    dtype=float,
)
MODEL_4X5_LON = np.arange(-180.0, 180.0, 5.0)
MODEL_4X5_LAT_EDGES = np.array(
    [-90.0, -88.0, *np.arange(-84.0, 89.0, 4.0), 90.0],
    dtype=float,
)
MODEL_4X5_LON_EDGES = np.arange(-182.5, 180.0, 5.0)


# GRL double-column artwork is supplied at its final physical size, not
# as a large plot that would shrink its labels during typesetting.
GRL_WIDTH_MM = 170.0
GRL_MAX_HEIGHT_MM = 228.0
GRL_FONT_PT = 6.0
from archive_runtime import export_dpi
GRL_DPI = export_dpi(600)


def _grl_figsize(height_mm: float) -> tuple[float, float]:
    if not 0 < height_mm <= GRL_MAX_HEIGHT_MM:
        raise ValueError("GRL figure height must be in (0, 228] mm; split the panels")
    return GRL_WIDTH_MM / 25.4, height_mm / 25.4


def set_validation_style(*, grl: bool = False) -> None:
    """Use the same compact publication style in every validation."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "axes.linewidth": 0.7,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    if grl:
        mpl.rcParams.update({
            "font.size": GRL_FONT_PT,
            "axes.titlesize": 7.0,
            "axes.labelsize": GRL_FONT_PT,
            "xtick.labelsize": GRL_FONT_PT,
            "ytick.labelsize": GRL_FONT_PT,
            "legend.fontsize": GRL_FONT_PT,
        })


def save_figure(
    fig: mpl.figure.Figure,
    output_stem: Path,
    dpi: int = 300,
    *,
    preserve_size: bool = False,
    save_tiff: bool = False,
) -> None:
    """Save PNG/PDF and optionally a uncompressed CMYK TIFF.

    Publication mode preserves the specified canvas dimensions: a tight crop
    would change the physical width and hence the effective print font size.
    PDF text remains embedded TrueType; only dense data artists are rasterized.
    """
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    common = {
        "bbox_inches": None if preserve_size else "tight",
        "facecolor": "white", "edgecolor": "white",
    }
    with mpl.rc_context({"savefig.bbox": None} if preserve_size else {}):
        fig.savefig(output_stem.with_suffix(".png"), dpi=dpi, **common)
        pdf_options = {"dpi": dpi} if preserve_size else {}
        fig.savefig(output_stem.with_suffix(".pdf"), **pdf_options, **common)
    if save_tiff:
        from PIL import Image
        # Uncompressed TIFF avoids libtiff codec/DLL dependencies and is
        # lossless; keep CMYK for the journal submission copy.
        with Image.open(output_stem.with_suffix(".png")) as image:
            image.convert("RGB").convert("CMYK").save(
                output_stem.with_suffix(".tif"),
                compression="raw", dpi=(dpi, dpi),
            )


def normalize_longitudes(values: Iterable[float] | np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return ((values + 180.0) % 360.0) - 180.0


def valid_point_table(
    observation: np.ndarray,
    model: np.ndarray,
    longitude: np.ndarray,
    latitude: np.ndarray,
    *,
    extra_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return the exact finite point support shared by scatter and map plots."""
    obs = np.asarray(observation, dtype=float).ravel()
    mod = np.asarray(model, dtype=float).ravel()
    lon = normalize_longitudes(np.asarray(longitude, dtype=float).ravel())
    lat = np.asarray(latitude, dtype=float).ravel()
    if not (obs.size == mod.size == lon.size == lat.size):
        raise ValueError("observation, model, longitude and latitude must have equal size")
    mask = np.isfinite(obs) & np.isfinite(mod) & np.isfinite(lon) & np.isfinite(lat)
    if extra_mask is not None:
        mask &= np.asarray(extra_mask, dtype=bool).ravel()
    table = pd.DataFrame({
        "lon": lon[mask],
        "lat": lat[mask],
        "obs": obs[mask],
        "model": mod[mask],
    })
    table["bias"] = table["model"] - table["obs"]
    return table.reset_index(drop=True)


def calculate_metrics(
    observation: np.ndarray | pd.Series,
    model: np.ndarray | pd.Series,
    weights: np.ndarray | pd.Series | None = None,
) -> dict[str, float | int | str]:
    """Calculate validation metrics, optionally weighted by grid-cell area."""
    obs = np.asarray(observation, dtype=float).ravel()
    mod = np.asarray(model, dtype=float).ravel()
    if obs.size != mod.size:
        raise ValueError("observation and model must have equal size")

    if weights is None:
        weight = np.ones(obs.size, dtype=float)
        weighting = "unweighted"
    else:
        weight = np.asarray(weights, dtype=float).ravel()
        if weight.size != obs.size:
            raise ValueError("weights must have the same size as observation and model")
        weighting = "grid-cell area"

    good = np.isfinite(obs) & np.isfinite(mod) & np.isfinite(weight) & (weight > 0.0)
    obs = obs[good]
    mod = mod[good]
    weight = weight[good]
    n = int(obs.size)
    result: dict[str, float | int | str] = {
        "N": n,
        "R": np.nan,
        "NMB_pct": np.nan,
        "RMSE": np.nan,
        "slope_through_origin": np.nan,
        "weighting": weighting,
    }
    if n == 0:
        return result

    weight_sum = float(np.sum(weight))
    diff = mod - obs
    weighted_obs_sum = float(np.sum(weight * obs))
    if weighted_obs_sum != 0.0:
        result["NMB_pct"] = float(100.0 * np.sum(weight * diff) / weighted_obs_sum)
    result["RMSE"] = float(np.sqrt(np.sum(weight * diff**2) / weight_sum))

    denominator = float(np.sum(weight * obs**2))
    if denominator > 0.0:
        result["slope_through_origin"] = float(np.sum(weight * obs * mod) / denominator)

    if n >= 2:
        obs_mean = float(np.sum(weight * obs) / weight_sum)
        mod_mean = float(np.sum(weight * mod) / weight_sum)
        obs_anomaly = obs - obs_mean
        mod_anomaly = mod - mod_mean
        obs_variance = float(np.sum(weight * obs_anomaly**2) / weight_sum)
        mod_variance = float(np.sum(weight * mod_anomaly**2) / weight_sum)
        if obs_variance > 0.0 and mod_variance > 0.0:
            covariance = float(np.sum(weight * obs_anomaly * mod_anomaly) / weight_sum)
            result["R"] = covariance / np.sqrt(obs_variance * mod_variance)
    return result


def metrics_for_table(table: pd.DataFrame) -> dict[str, float | int | str]:
    weights = table["area_weight"].to_numpy() if "area_weight" in table else None
    return calculate_metrics(
        table["obs"].to_numpy(), table["model"].to_numpy(), weights=weights
    )


def metric_text(
    metrics: dict[str, float | int | str], *, compact: bool = False,
) -> str:
    """Format the four reported metrics, using NA for an empty point support."""
    weighting = "Area-weighted\n" if metrics.get("weighting") == "grid-cell area" else ""
    r_value = float(metrics["R"])
    nmb_value = float(metrics["NMB_pct"])
    rmse_value = float(metrics["RMSE"])
    r_text = f"{r_value:.2f}" if np.isfinite(r_value) else "NA"
    nmb_text = f"{nmb_value:+.2f}%".replace("-", "−") if np.isfinite(nmb_value) else "NA"
    rmse_text = f"{rmse_value:.2f}" if np.isfinite(rmse_value) else "NA"
    if compact:
        # The caption identifies the area weighting. Use two readable lines
        # rather than a five-line box covering much of a small Robinson map.
        r_text = f"{r_value:.3f}" if np.isfinite(r_value) else "NA"
        rmse_text = f"{rmse_value:.3g}" if np.isfinite(rmse_value) else "NA"
        return (
            f"N = {int(metrics['N']):,}   R = {r_text}\n"
            f"NMB = {nmb_text}   RMSE = {rmse_text}"
        )
    return (
        weighting
        + f"N = {int(metrics['N']):,}\n"
        f"R = {r_text}\n"
        f"NMB = {nmb_text}\n"
        f"RMSE = {rmse_text}"
    )


def metrics_frame(panels: Sequence[dict]) -> pd.DataFrame:
    """Return only the four validation metrics requested for reporting."""
    rows = []
    for panel in panels:
        metrics = metrics_for_table(panel["points"])
        rows.append({
            "dataset": panel["label"],
            "weighting": metrics["weighting"],
            "N": metrics["N"],
            "R": metrics["R"],
            "NMB_pct": metrics["NMB_pct"],
            "RMSE": metrics["RMSE"],
        })
    return pd.DataFrame(rows)


def _panel_grid(n: int) -> tuple[int, int]:
    if n == 1:
        return 1, 1
    if n == 2:
        return 1, 2
    return int(np.ceil(n / 2)), 2


def _scatter_limits(table: pd.DataFrame) -> tuple[float, float]:
    values = np.concatenate([table["obs"].to_numpy(float), table["model"].to_numpy(float)])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    low = min(0.0, float(values.min()))
    high = float(values.max())
    span = high - low
    if span <= 0:
        span = max(abs(high), 1.0)
    return low - 0.025 * span, high + 0.055 * span


def plot_scatter_panels(
    panels: Sequence[dict],
    output_stem: Path,
    # title: str,
    obs_label: str = "Observation",
    model_label: str = "Model",
    *,
    grl: bool = False,
    parenthesized_labels: bool = False,
) -> None:
    """Draw consistently styled scatter panels with fits forced through zero."""
    with mpl.rc_context() if grl else nullcontext():
        set_validation_style(grl=grl)
        nrows, ncols = _panel_grid(len(panels))
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=_grl_figsize(8.0 + 68.0 * nrows) if grl else (3.75 * ncols, 3.40 * nrows),
            squeeze=False,
            constrained_layout=True,
        )
        if grl:
            fig.get_layout_engine().set(w_pad=3 / 72, h_pad=3 / 72, wspace=0.05, hspace=0.03)
        flat_axes = axes.ravel()
        for index, panel in enumerate(panels):
            ax = flat_axes[index]
            points = panel["points"]
            metrics = metrics_for_table(points)
            x = points["obs"].to_numpy(float)
            y = points["model"].to_numpy(float)
            lo, hi = _scatter_limits(points)
            size = 15 if len(points) < 1000 else 8 if len(points) < 5000 else 4
            if grl:
                size *= 0.45
            if panel.get("plot_kind") == "hexbin":
                density = ax.hexbin(
                    x,
                    y,
                    gridsize=panel.get("gridsize", 55),
                    extent=(lo, hi, lo, hi),
                    mincnt=1,
                    bins="log",
                    cmap=panel.get("density_cmap", "Blues"),
                    linewidths=0.0,
                    rasterized=True,
                    zorder=2,
                )
                colorbar = fig.colorbar(
                    density, ax=ax, fraction=0.046, pad=0.025, aspect=28
                )
                colorbar.set_label("Pair count", fontsize=GRL_FONT_PT if grl else 7.0, labelpad=2)
                colorbar.ax.tick_params(labelsize=GRL_FONT_PT if grl else 6.5, direction="in", length=2.5)
            else:
                ax.scatter(
                    x,
                    y,
                    s=size,
                    color=OBS_COLOR,
                    alpha=0.58,
                    edgecolors="white" if size >= 8 else "none",
                    linewidths=0.22,
                    rasterized=True,
                    zorder=2,
                )
            ax.plot([lo, hi], [lo, hi], color=ONE_TO_ONE_COLOR, lw=0.9,
                    ls=(0, (4, 2.4)), label="1:1", zorder=1)
            slope = float(metrics["slope_through_origin"])
            if np.isfinite(slope):
                xx = np.array([min(0.0, lo), hi])
                ax.plot(xx, slope * xx, color=FIT_COLOR, lw=1.35,
                        label=f"Fit: y = {slope:.3f}x", zorder=3)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            unit = panel.get("unit", "")
            unit_suffix = f" ({unit})" if unit else ""
            ax.set_xlabel(obs_label + unit_suffix)
            ax.set_ylabel(model_label + unit_suffix)
            ax.set_title(panel.get("scatter_title", panel["label"]), pad=5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(which="both", top=True, right=True)
            ax.grid(False)
            ax.text(
                0.04, 0.96, metric_text(metrics, compact=grl), transform=ax.transAxes,
                ha="left", va="top", fontsize=GRL_FONT_PT if grl else 7.0, linespacing=1.25,
                bbox=dict(boxstyle="round,pad=0.30", facecolor="white",
                          edgecolor="#777777", linewidth=0.45, alpha=0.92),
            )
            ax.legend(loc="lower right", handlelength=2.4)
            panel_label = chr(ord("a") + index)
            if parenthesized_labels:
                panel_label = f"({panel_label})"
            ax.text(
                -0.13, 1.06, panel_label, transform=ax.transAxes,
                ha="left", va="top", fontsize=7.0 if grl else 10, fontweight="bold",
            )
        for ax in flat_axes[len(panels):]:
            ax.remove()
        # fig.suptitle(title, fontsize=10.0)
        save_figure(
            fig, Path(output_stem), dpi=GRL_DPI if grl else 300,
            preserve_size=grl, save_tiff=False,
        )
        plt.close(fig)


def _robust_field_limits(points: pd.DataFrame) -> tuple[Normalize, TwoSlopeNorm]:
    values = np.concatenate([points["obs"].to_numpy(float), points["model"].to_numpy(float)])
    values = values[np.isfinite(values)]
    if values.size:
        vmin = min(0.0, float(np.nanpercentile(values, 1.0)))
        vmax = float(np.nanpercentile(values, 99.0))
        if not np.isfinite(vmax) or vmax <= vmin:
            vmax = float(np.nanmax(values)) if values.size else 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
    else:
        vmin, vmax = 0.0, 1.0
    bias = np.abs(points["bias"].to_numpy(float))
    bias = bias[np.isfinite(bias)]
    bmax = float(np.nanpercentile(bias, 98.0)) if bias.size else 1.0
    if not np.isfinite(bmax) or bmax <= 0:
        bmax = float(np.nanmax(bias)) if bias.size else 1.0
    if bmax <= 0:
        bmax = 1.0
    return Normalize(vmin=vmin, vmax=vmax), TwoSlopeNorm(vmin=-bmax, vcenter=0.0, vmax=bmax)


def _map_marker_size(n: int) -> float:
    if n > 10000:
        return 1.2
    if n > 5000:
        return 2.0
    if n > 2500:
        return 5.0
    if n > 1000:
        return 8.0
    if n > 300:
        return 13.0
    return 22.0


def _model_4x5_indices(points: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
    """Return canonical 4 x 5 cell indices, or ``None`` for point datasets."""
    if "target_grid" not in points.columns or points.empty:
        return None

    grid_labels = (
        points["target_grid"]
        .dropna()
        .astype(str)
        .str.lower()
        .str.replace(r"[^a-z0-9]", "", regex=True)
        .unique()
    )
    if len(grid_labels) != 1 or grid_labels[0] != "geoschem4x5":
        return None

    lat = points["lat"].to_numpy(float)
    lon = normalize_longitudes(points["lon"].to_numpy(float))
    ilat = np.abs(lat[:, None] - MODEL_4X5_LAT[None, :]).argmin(axis=1)
    ilon = np.abs(
        ((lon[:, None] - MODEL_4X5_LON[None, :]) + 180.0) % 360.0 - 180.0
    ).argmin(axis=1)
    if not (
        np.allclose(lat, MODEL_4X5_LAT[ilat], rtol=0.0, atol=1.0e-6)
        and np.allclose(lon, MODEL_4X5_LON[ilon], rtol=0.0, atol=1.0e-6)
    ):
        raise ValueError(
            "A table labelled GEOS-Chem 4x5 contains coordinates outside the "
            "canonical model grid"
        )
    return ilat, ilon


def is_model_4x5_points(points: pd.DataFrame) -> bool:
    """Return whether a point table represents cells on the model 4 x 5 grid."""
    return _model_4x5_indices(points) is not None


def model_4x5_field(points: pd.DataFrame, field: str) -> np.ndarray:
    """Restore one point-table column to the complete 46 x 72 model grid."""
    indices = _model_4x5_indices(points)
    if indices is None:
        raise ValueError("Point table is not labelled as the GEOS-Chem 4x5 grid")
    ilat, ilon = indices
    linear_index = ilat * MODEL_4X5_LON.size + ilon
    if pd.Series(linear_index).duplicated().any():
        raise ValueError("GEOS-Chem 4x5 point table has duplicate grid cells")

    grid = np.full((MODEL_4X5_LAT.size, MODEL_4X5_LON.size), np.nan)
    grid[ilat, ilon] = points[field].to_numpy(float)
    return grid


def plot_spatial_field(
    ax,
    points: pd.DataFrame,
    field: str,
    *,
    cmap,
    norm,
):
    """Plot true 4 x 5 cell polygons for gridded products, points otherwise.

    A square scatter marker has a size in display points rather than degrees,
    so it does not show the actual grid-cell footprint and can make native and
    regridded maps look deceptively similar.  Gridded validation products are
    therefore restored to 46 x 72 arrays and rendered with their exact cell
    edges.  AERONET remains a point observation and still uses scatter.
    """
    if is_model_4x5_points(points):
        artist = ax.pcolormesh(
            MODEL_4X5_LON_EDGES,
            MODEL_4X5_LAT_EDGES,
            np.ma.masked_invalid(model_4x5_field(points, field)),
            shading="flat",
            cmap=cmap,
            norm=norm,
            transform=ccrs.PlateCarree(),
            edgecolors=(1.0, 1.0, 1.0, 0.24),
            linewidth=0.10,
            antialiased=True,
            alpha=0.98,
            rasterized=True,
            zorder=3,
        )
        return artist, True

    artist = ax.scatter(
        points["lon"],
        points["lat"],
        c=points[field],
        s=_map_marker_size(len(points)),
        marker="s",
        cmap=cmap,
        norm=norm,
        transform=ccrs.PlateCarree(),
        edgecolors="none",
        alpha=0.95,
        rasterized=True,
        zorder=3,
    )
    return artist, False


def _setup_robinson_axis(ax, extent: tuple[float, float, float, float] | None = None) -> None:
    if extent is None:
        ax.set_global()
    else:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    try:
        ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#F2F2F2",
                       edgecolor="none", zorder=0)
        ax.coastlines(resolution="110m", linewidth=0.38, color="#303030", zorder=4)
    except Exception:
        pass
    ax.gridlines(
        crs=ccrs.PlateCarree(), draw_labels=False,
        xlocs=np.arange(-180, 181, 60), ylocs=np.arange(-60, 91, 30),
        linewidth=0.25, color="#777777", alpha=0.35,
        linestyle=(0, (2, 2)), zorder=1,
    )
    try:
        ax.spines["geo"].set_linewidth(0.55)
        ax.spines["geo"].set_edgecolor("#333333")
    except Exception:
        pass


def plot_spatial_panels(
    panels: Sequence[dict],
    output_stem: Path,
    # title: str,
    *,
    extent: tuple[float, float, float, float] | None = None,
    column_order: Sequence[str] = ("obs", "model", "bias"),
    column_titles: Sequence[str] | None = None,
    grl: bool = False,
    metrics_below_maps: bool = False,
    parenthesized_labels: bool = False,
) -> None:
    """Draw paired fields and MODEL-OBS maps in Robinson projection.

    Model-grid products use their exact 4 x 5 degree cell polygons. Point
    observations use one marker per row of the same table as the scatter plot.
    In the optional GRL metric-band layout, two lines of statistics sit outside
    each bias map, between its lower edge and its horizontal colorbar.
    """
    if metrics_below_maps and not grl:
        raise ValueError("The below-map metric band requires the GRL layout")
    with mpl.rc_context() if grl else nullcontext():
        column_order = tuple(column_order)
        if column_order not in (("obs", "model", "bias"), ("model", "obs", "bias")):
            raise ValueError("The first two columns must be model/obs; bias must be last")
        default_titles = {"obs": "Observation", "model": "Model", "bias": "Model - observation"}
        headings = list(column_titles) if column_titles is not None else [default_titles[field] for field in column_order]
        if len(headings) != 3:
            raise ValueError("Exactly three spatial column titles are required")
        set_validation_style(grl=grl)
        nrows = len(panels)
        fig, axes = plt.subplots(
            nrows,
            3,
            figsize=_grl_figsize(9.0 + 34.5 * nrows) if grl else (11.0, max(3.1, 2.65 * nrows)),
            squeeze=False,
            subplot_kw={"projection": ccrs.Robinson()},
            constrained_layout=True,
        )
        if metrics_below_maps:
            # Explicit millimetre-based bands keep the maps, two-line metrics
            # and colorbars separate on the unchanged final-size canvas.
            # Constrained layout cannot reserve an identical external metric
            # band for only the third column without shifting the map rows.
            fig.set_layout_engine(None)
            width_mm, height_mm = fig.get_size_inches() * 25.4
            left_mm, right_mm, gap_mm = 5.0, 1.5, 3.0
            col_width_mm = (width_mm - left_mm - right_mm - 2 * gap_mm) / 3
            map_height_mm = 21.0
            row_stride_mm = 34.5
            for row in range(nrows):
                map_bottom_mm = height_mm - 8.0 - row * row_stride_mm - map_height_mm
                for col in range(3):
                    axes[row, col].set_position([
                        (left_mm + col * (col_width_mm + gap_mm)) / width_mm,
                        map_bottom_mm / height_mm,
                        col_width_mm / width_mm,
                        map_height_mm / height_mm,
                    ])
                    axes[row, col].set_anchor("N")
        elif grl:
            fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.025, hspace=0.025)
        for row, panel in enumerate(panels):
            points = panel["points"]
            field_norm, bias_norm = _robust_field_limits(points)
            artists = []
            for col, field in enumerate(column_order):
                ax = axes[row, col]
                _setup_robinson_axis(ax, extent=extent)
                artist, on_model_grid = plot_spatial_field(
                    ax,
                    points,
                    field,
                    cmap=FIELD_CMAP if col < 2 else BIAS_CMAP,
                    norm=field_norm if col < 2 else bias_norm,
                )
                artists.append(artist)
                if row == 0:
                    ax.set_title(headings[col], pad=4.0, fontsize=7.0 if grl else 9.0)
                if col == 0:
                    ax.text(
                        -0.035, 0.5, panel["label"], transform=ax.transAxes,
                        rotation=90, ha="right", va="center",
                        fontsize=GRL_FONT_PT if grl else 8.2, fontweight="bold",
                    )
                panel_label = chr(ord("a") + row * 3 + col)
                if parenthesized_labels:
                    panel_label = f"({panel_label})"
                ax.text(
                    0.012, 0.975, panel_label,
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=7.0 if grl else 8.5, fontweight="bold", zorder=8,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8),
                )
                # if on_model_grid:
                #     ax.text(
                #         0.988,
                #         0.975,
                #         r"4$^\circ$ x 5$^\circ$ cells",
                #         transform=ax.transAxes,
                #         ha="right",
                #         va="top",
                #         fontsize=5.8,
                #         zorder=8,
                #         bbox=dict(
                #             facecolor="white",
                #             edgecolor="none",
                #             alpha=0.75,
                #             pad=0.8,
                #         ),
                #     )
            unit = panel.get("unit", "")
            field_label = panel.get("field_label", "Value")
            if unit:
                field_label += f" ({unit})"
            if metrics_below_maps:
                map_bottom_mm = height_mm - 8.0 - row * row_stride_mm - map_height_mm
                colorbar_bottom_mm = map_bottom_mm - 7.0
                field_span_mm = 2 * col_width_mm + gap_mm
                cb1_axis = fig.add_axes([
                    (left_mm + 0.17 * field_span_mm) / width_mm,
                    colorbar_bottom_mm / height_mm,
                    0.66 * field_span_mm / width_mm,
                    1.1 / height_mm,
                ])
                cb1_axis.set_gid(f"spatial-colorbar-{row}-field")
                cb1 = fig.colorbar(artists[0], cax=cb1_axis, orientation="horizontal", extend="max")
            else:
                cb1 = fig.colorbar(
                    artists[0], ax=[axes[row, 0], axes[row, 1]], orientation="horizontal",
                    fraction=0.050, pad=0.025, aspect=45, extend="max",
                )
            if grl:
                cb1.locator = MaxNLocator(nbins=5, min_n_ticks=3)
                cb1.update_ticks()
            cb1.set_label(field_label, labelpad=1 if metrics_below_maps else 2)
            cb1.ax.tick_params(direction="in", length=2.5, width=0.55, pad=1.5 if metrics_below_maps else 2)
            cb1.outline.set_linewidth(0.55)
            if metrics_below_maps:
                bias_left_mm = left_mm + 2 * (col_width_mm + gap_mm)
                cb2_axis = fig.add_axes([
                    (bias_left_mm + 0.17 * col_width_mm) / width_mm,
                    colorbar_bottom_mm / height_mm,
                    0.66 * col_width_mm / width_mm,
                    1.1 / height_mm,
                ])
                cb2_axis.set_gid(f"spatial-colorbar-{row}-bias")
                cb2 = fig.colorbar(artists[2], cax=cb2_axis, orientation="horizontal", extend="both")
            else:
                cb2 = fig.colorbar(
                    artists[2], ax=axes[row, 2], orientation="horizontal",
                    fraction=0.050, pad=0.025, aspect=22, extend="both",
                )
            if grl:
                cb2.locator = MaxNLocator(nbins=4, min_n_ticks=3)
                cb2.update_ticks()
            cb2.set_label(f"Model - observation ({unit})" if unit else "Model - observation", labelpad=1 if metrics_below_maps else 2)
            cb2.ax.tick_params(direction="in", length=2.5, width=0.55, pad=1.5 if metrics_below_maps else 2)
            cb2.outline.set_linewidth(0.55)
            if metrics_below_maps:
                stats = fig.text(
                    (bias_left_mm + 0.5 * col_width_mm) / width_mm,
                    (map_bottom_mm - 0.7) / height_mm,
                    metric_text(metrics_for_table(points), compact=True),
                    ha="center", va="top", fontsize=GRL_FONT_PT,
                    linespacing=1.18, zorder=9,
                )
                stats.set_gid(f"spatial-metrics-{row}")
            else:
                axes[row, 2].text(
                    0.018, 0.035, metric_text(metrics_for_table(points), compact=grl),
                    transform=axes[row, 2].transAxes, ha="left", va="bottom",
                    fontsize=GRL_FONT_PT if grl else 6.2, linespacing=1.18, zorder=9,
                    bbox=dict(boxstyle="round,pad=0.24", facecolor="white",
                              edgecolor="#777777", linewidth=0.35, alpha=0.90),
                )
        # fig.suptitle(title, fontsize=10.0)
        save_figure(
            fig, Path(output_stem), dpi=GRL_DPI if grl else 300,
            preserve_size=grl, save_tiff=False,
        )
        plt.close(fig)
