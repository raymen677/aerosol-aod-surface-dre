"""Figure S1. Eleven evaluation scatter plots and normalized Taylor diagram.

Read the archived point tables for the 2023 evaluation.

Run from the archive root with python codes/supplementary/figs1_evaluation.py
Default output stem is figures/supplementary/figs1_evaluation.
"""
from __future__ import annotations

# Resolve all inputs and outputs relative to this archive, from any directory.
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "_shared"))
from archive_runtime import ROOT as ARCHIVE_ROOT, DATA, FIGURES, export_dpi

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from conservative_regrid import cosine_weights
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import (
    AutoMinorLocator,
    FormatStrFormatter,
    MaxNLocator,
    MultipleLocator,
)

from conservative_regrid import grid_cell_area_weights
from evaluation_taylor import calculate_taylor_statistics, default_dataset_specs
from validation_common import (
    FIT_COLOR,
    ONE_TO_ONE_COLOR,
    calculate_metrics,
    set_validation_style,
)


DEFAULT_YEAR = 2023
DEFAULT_OUTPUT_DIR = FIGURES / "supplementary"

# -----------------------------------------------------------------------------
# Publication controls: dimensions are the FINAL printed size, fonts/markers
# are in points at that size.  Do not design an oversized canvas and then shrink
# it in Word, since that also shrinks all text, lines, and symbols.
# AGU graphics guidance: two-column width <= 170 mm, height <= 228 mm.
# -----------------------------------------------------------------------------
FIGURE_WIDTH_MM = 170.0
FIGURE_HEIGHT_MM = 220.0
EXPORT_DPI = export_dpi(600)
FONT_FAMILY = "Arial"

# Keep every adjustable font size here.  The 7--9 pt sizes below deliberately
# exceed the 6 pt GRL example in AGU's guidance to improve final-size readability.
BASE_FONT_SIZE = 8.0
AXES_TITLE_FONT_SIZE = 8.5
AXES_LABEL_FONT_SIZE = 8.0
TICK_LABEL_FONT_SIZE = 7.5
LEGEND_FONT_SIZE = 7.0
METRIC_FONT_SIZE = 7.5
PANEL_LABEL_FONT_SIZE = 9.0
FIGURE_TITLE_FONT_SIZE = 9.0
TAYLOR_CONTOUR_FONT_SIZE = 7.0
TAYLOR_MARKER_LABEL_FONT_SIZE = 7.5
TAYLOR_XLABEL_FONT_SIZE = 8.0
TAYLOR_YLABEL_FONT_SIZE = 8.0

# Layout, line, and symbol controls, also centralized for easy adjustment.
GRID_LEFT = 0.110
GRID_RIGHT = 0.960
GRID_BOTTOM = 0.055
GRID_TOP = 0.972
GRID_WSPACE = 0.32
GRID_HSPACE = 0.34
AXES_LINE_WIDTH = 0.65
ONE_TO_ONE_LINE_WIDTH = 0.65
FIT_LINE_WIDTH = 0.85
TITLE_PAD = 4.0
Y_LABEL_PAD = 2.0
TICK_PAD = 2.0
X_LABEL_Y = -0.11  # Same baseline in all twelve panels; clear of tick labels.
PANEL_LABEL_X = -0.16
PANEL_LABEL_Y = 1.12
SCATTER_MAJOR_TICK_BINS = 4
# Lift these two legends into empty space instead of covering sparse points.
# Positions are the lower-right anchor in axes coordinates.
LEGEND_ANCHOR_OVERRIDES = {
    "AERONET ocean": (0.60, 0.50),
    "MERRA-2 black carbon": (0.60, 0.40),
}

# Avoid nearly white low-density hexagons disappearing at final print size.
# This only remaps the palette, not the logarithmic counts or hexbin geometry.
HEXBIN_CMAP_MIN = 0.18
HEXBIN_CMAP_MAX = 1.0
HEXBIN_ALPHA = 1.0
HEXBIN_EDGE_WIDTH = 0.10

TAYLOR_MARKER_SIZE = 5.5
TAYLOR_REFERENCE_MARKER_SIZE = 7.5
TAYLOR_RADIAL_TICK_PAD = 4.0
# Letter offsets are in display points, outside the marker radius.  Override
# directions for crowded markers; all other letters go to the upper right.
TAYLOR_MARKER_LABEL_GAP = 1.8
TAYLOR_MARKER_LABEL_DIRECTIONS = {
    "e": (-1, 1),
    "f": (-1, 1),
    "g": (-1, 0),
    "h": (1, 0),
    "j": (1, 0),
    "k": (1, 0),
}
DECIMAL_PLACES = 2
MODEL_4X5_LAT = np.array([-89.0, -86.0, *np.arange(-82.0, 83.0, 4.0), 86.0, 89.0])
MODEL_4X5_LON = np.arange(-180.0, 180.0, 5.0)
MODEL_4X5_AREA = cosine_weights(MODEL_4X5_LAT, MODEL_4X5_LON)

MERRA2_COMPONENTS = (
    ("Total AOD", "MERRA-2 total AOD", "MERRA-2 Total AOD"),
    ("Dust", "MERRA-2 dust", "MERRA-2 Dust"),
    ("Sea salt", "MERRA-2 sea salt", "MERRA-2 Sea salt"),
    ("Organic carbon", "MERRA-2 organic carbon", "MERRA-2 Organic carbon"),
    ("Black carbon", "MERRA-2 black carbon", "MERRA-2 Black carbon"),
    ("Sulfate", "MERRA-2 sulfate", "MERRA-2 Sulfate"),
)

# The order controls the 4 x 3 layout and panel labels a--k.  Panel l is the
# normalized Taylor diagram built from all eleven comparisons.
PANEL_ORDER = (
    "AERONET land",
    "AERONET ocean",
    "MODIS",
    "MERRA-2 total AOD",
    "MERRA-2 organic carbon",
    "MERRA-2 sulfate",
    "MERRA-2 dust",
    "MERRA-2 sea salt",
    "MERRA-2 black carbon",
    "CERES All-sky LW Surface",
    "CERES All-sky SW Surface",
)

# Separate palettes make the eleven hexbin panels easy to distinguish, while
# each palette still encodes local point density from pale (sparse) to dark
# (dense), as in the supplied reference image.
HEXBIN_CMAPS = (
    "Blues",
    "Greens",
    "Purples",
    "Oranges",
    "BuPu",
    "PuBu",
    "YlOrBr",
    "GnBu",
    "Reds",
    "YlGn",
    "RdPu",
)


def default_paths(year: int) -> dict[str, Path]:
    base = DATA / "evaluation" / "processed"
    return {
        "aeronet_land": base / "evaluation_aeronet" / f"land_time_mean_grid_points_{year}.csv",
        "aeronet_ocean": base / "evaluation_aeronet" / f"man_time_mean_grid_points_{year}.csv",
        "merra2": base / "evaluation_merra2" / f"time_mean_validation_points_{year}.csv",
        "ceres": base / "evaluation_ceres" / f"time_mean_validation_points_{year}.csv",
        "modis": base / "evaluation_modis" / f"time_mean_validation_points_{year}.csv",
    }



def _read_points(path: Path, *, dataset: str | None = None) -> pd.DataFrame:
    """Read one point table and retain finite plotting coordinates."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Validation point table not found: {path}. "
            "Run the corresponding evaluation_*.py script first, or pass the "
            "correct path with its command-line option."
        )

    table = pd.read_csv(path)
    required = {"obs", "model", "lon", "lat"}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    if dataset is not None:
        if "dataset" not in table.columns:
            raise ValueError(
                f"{path} has no 'dataset' column, so {dataset!r} cannot be selected"
            )
        table = table.loc[table["dataset"].astype(str).eq(dataset)].copy()
    if table.empty:
        suffix = f" for dataset {dataset!r}" if dataset is not None else ""
        raise ValueError(f"No validation points found in {path}{suffix}")

    for column in ("obs", "model", "lon", "lat"):
        table[column] = pd.to_numeric(table[column], errors="coerce")
    finite = np.ones(len(table), dtype=bool)
    for column in ("obs", "model", "lon", "lat"):
        finite &= np.isfinite(table[column].to_numpy(float))
    table = table.loc[finite].copy().reset_index(drop=True)
    if table.empty:
        raise ValueError(f"No finite observation/model pairs found in {path}")

    # Always recompute model - observation so legacy tables cannot supply a
    # differently rounded or differently signed bias.
    table["bias"] = table["model"] - table["obs"]
    return table


def _validate_model_4x5_points(
    table: pd.DataFrame,
    *,
    path: Path,
    label: str,
) -> pd.DataFrame:
    """Require gridded products and weights to use the model 4 x 5 grid."""
    table = table.copy()
    table["lon"] = ((table["lon"].to_numpy(float) + 180.0) % 360.0) - 180.0

    lat_distance = np.abs(
        table["lat"].to_numpy(float)[:, None] - MODEL_4X5_LAT[None, :]
    )
    lon_distance = np.abs(
        ((table["lon"].to_numpy(float)[:, None] - MODEL_4X5_LON[None, :]) + 180.0)
        % 360.0
        - 180.0
    )
    ilat = lat_distance.argmin(axis=1)
    ilon = lon_distance.argmin(axis=1)
    on_grid = (
        lat_distance[np.arange(len(table)), ilat] <= 1.0e-6
    ) & (
        lon_distance[np.arange(len(table)), ilon] <= 1.0e-6
    )
    if not np.all(on_grid):
        example = table.loc[~on_grid, ["lat", "lon"]].head(3).to_dict("records")
        raise ValueError(
            f"{label} in {path} contains coordinates outside the GEOS-Chem "
            f"4 x 5 degree grid; examples: {example}. Re-run the corresponding "
            "evaluation script to conservatively regrid the observations first."
        )

    duplicate = pd.DataFrame({"ilat": ilat, "ilon": ilon}).duplicated(keep=False)
    if duplicate.any():
        raise ValueError(
            f"{label} in {path} has duplicate rows for a model 4 x 5 grid cell"
        )

    if "area_weight" not in table.columns:
        raise ValueError(
            f"{label} in {path} has no area_weight column; gridded validation "
            "statistics must use cos(latitude)"
        )
    table["area_weight"] = pd.to_numeric(table["area_weight"], errors="coerce")
    weight = table["area_weight"].to_numpy(float)
    expected_weight = MODEL_4X5_AREA[ilat, ilon]
    if not np.all(
        np.isfinite(weight)
        & (weight > 0.0)
        & np.isclose(weight, expected_weight, rtol=2.0e-6, atol=1.0e-12)
    ):
        raise ValueError(
            f"{label} in {path} does not carry the exact GEOS-Chem 4 x 5 "
            "grid-cell area weights. Re-run the corresponding evaluation script."
        )

    # Canonical indices make grid provenance explicit when a legacy table did
    # not store ilat/ilon itself.
    table["ilat"] = ilat
    table["ilon"] = ilon
    table["target_grid"] = "GEOS-Chem 4x5"
    return table


def load_validation_panels(
    *,
    year: int,
    aeronet_land: Path | None = None,
    aeronet_ocean: Path | None = None,
    merra2: Path | None = None,
    ceres: Path | None = None,
    modis: Path | None = None,
) -> list[dict]:
    """Load the eleven requested validation datasets in a--k panel order."""
    paths = default_paths(year)
    paths.update(
        {
            "aeronet_land": (
                Path(aeronet_land) if aeronet_land else paths["aeronet_land"]
            ),
            "aeronet_ocean": (
                Path(aeronet_ocean) if aeronet_ocean else paths["aeronet_ocean"]
            ),
            "merra2": Path(merra2) if merra2 else paths["merra2"],
            "ceres": Path(ceres) if ceres else paths["ceres"],
            "modis": Path(modis) if modis else paths["modis"],
        }
    )

    land = _read_points(paths["aeronet_land"])
    ocean = _read_points(paths["aeronet_ocean"])
    modis_points = _validate_model_4x5_points(
        _read_points(paths["modis"], dataset="MODIS AOD"),
        path=paths["modis"],
        label="MODIS AOD",
    )
    ceres_lw = _validate_model_4x5_points(
        _read_points(paths["ceres"], dataset="All-sky LW surface"),
        path=paths["ceres"],
        label="CERES all-sky LW surface",
    )
    ceres_sw = _validate_model_4x5_points(
        _read_points(paths["ceres"], dataset="All-sky SW surface"),
        path=paths["ceres"],
        label="CERES all-sky SW surface",
    )

    merra_points: dict[str, pd.DataFrame] = {}
    for source_dataset, label, _ in MERRA2_COMPONENTS:
        merra_points[source_dataset] = _validate_model_4x5_points(
            _read_points(paths["merra2"], dataset=source_dataset),
            path=paths["merra2"],
            label=label,
        )

    panels = [
        {
            "label": "AERONET land",
            "scatter_title": "AERONET land",
            "points": land,
            "obs_label": r"AERONET AOD$_{550}$",
            "model_label": r"GEOS-Chem AOD$_{550}$",
            "unit": "",
            "taylor_label": "AERONET LAND",
        },
        {
            "label": "AERONET ocean",
            "scatter_title": "AERONET ocean (MAN)",
            "points": ocean,
            "obs_label": r"AERONET AOD$_{550}$",
            "model_label": r"GEOS-Chem AOD$_{550}$",
            "unit": "",
            "taylor_label": "AERONET MAN",
        },
        {
            "label": "MODIS",
            "scatter_title": "MODIS AOD",
            "points": modis_points,
            "obs_label": r"MODIS AOD$_{550}$",
            "model_label": r"GEOS-Chem AOD$_{550}$",
            "unit": "",
            "taylor_label": "MODIS AOD",
        },
        {
            "label": "CERES All-sky LW Surface",
            "scatter_title": "CERES All-sky LW Surface",
            "points": ceres_lw,
            "obs_label": "CERES",
            "model_label": "GEOS-Chem BASE",
            "unit": r"W m$^{-2}$",
            "taylor_label": "CERES All-sky LW surface",
        },
        {
            "label": "CERES All-sky SW Surface",
            "scatter_title": "CERES All-sky SW Surface",
            "points": ceres_sw,
            "obs_label": "CERES",
            "model_label": "GEOS-Chem BASE",
            "unit": r"W m$^{-2}$",
            "taylor_label": "CERES All-sky SW surface",
        },
    ]

    for source_dataset, label, taylor_label in MERRA2_COMPONENTS:
        panels.append(
            {
                "label": label,
                "scatter_title": label,
                "points": merra_points[source_dataset],
                "obs_label": r"MERRA-2 AOD$_{550}$",
                "model_label": r"GEOS-Chem AOD$_{550}$",
                "unit": "",
                "taylor_label": taylor_label,
            }
        )

    panel_lookup = {panel["label"]: panel for panel in panels}
    panels = [panel_lookup[label] for label in PANEL_ORDER]

    for panel, cmap in zip(panels, HEXBIN_CMAPS):
        panel["hex_cmap"] = cmap

    if tuple(panel["label"] for panel in panels) != PANEL_ORDER:
        raise AssertionError("Internal panel order does not match PANEL_ORDER")
    return panels


def _scatter_limits(table: pd.DataFrame) -> tuple[float, float]:
    """Return a common square range for one scatter panel."""
    values = np.concatenate(
        [table["obs"].to_numpy(float), table["model"].to_numpy(float)]
    )
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    low = min(0.0, float(values.min()))
    high = float(values.max())
    span = high - low
    if span <= 0.0:
        span = max(abs(high), 1.0)
    return low - 0.025 * span, high + 0.055 * span


def _hexbin_gridsize(n: int) -> int:
    """Choose visible hexagons without over-binning sparse AERONET panels."""
    if n < 150:
        return 17
    if n < 400:
        return 22
    if n < 1500:
        return 28
    return 34


def _publication_colormap(name: str) -> LinearSegmentedColormap:
    """Retain each dataset's palette while keeping sparse bins visible."""
    base = plt.get_cmap(name)
    colors = base(np.linspace(HEXBIN_CMAP_MIN, HEXBIN_CMAP_MAX, 256))
    return LinearSegmentedColormap.from_list(f"{name}_publication", colors)


def _scatter_tick_locator(lo: float, hi: float):
    """Use fewer readable ticks without identical two-decimal tick labels."""
    locator = MaxNLocator(
        nbins=SCATTER_MAJOR_TICK_BINS,
        min_n_ticks=3,
        steps=[1, 2, 2.5, 5, 10],
    )
    ticks = locator.tick_values(lo, hi)
    minimum_step = 10.0 ** -DECIMAL_PLACES
    if ticks.size > 1 and np.min(np.diff(ticks)) < minimum_step - 1.0e-12:
        return MultipleLocator(minimum_step)
    return locator


def _save_publication_figure(fig: plt.Figure, output_stem: Path) -> None:
    """Save an exact-size canvas, with 600 dpi hexagons even inside the PDF.

    ``bbox_inches="tight"`` must not be used here: it changes the output's
    physical dimensions and defeats sizing fonts at the final print size.
    """
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({"savefig.bbox": None}):
        for extension in (".png", ".pdf"):
            fig.savefig(
                output_stem.with_suffix(extension),
                dpi=EXPORT_DPI,
                bbox_inches=None,
                facecolor="white",
                edgecolor="white",
            )


def _panel_metrics(table: pd.DataFrame) -> dict:
    weights = table["area_weight"].to_numpy(float) if "area_weight" in table else None
    return calculate_metrics(
        table["obs"].to_numpy(float),
        table["model"].to_numpy(float),
        weights=weights,
    )


def _build_taylor_summary(
    panels: Sequence[dict],
    *,
    year: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Calculate Taylor coordinates using evaluation_taylor.py definitions."""
    specs = default_dataset_specs(year)
    styles = {spec.label: spec for spec in specs}
    rows = []
    for panel in panels:
        points = panel["points"]
        weights = points["area_weight"] if "area_weight" in points else None
        stats = calculate_taylor_statistics(points["obs"], points["model"], weights)
        taylor_label = panel["taylor_label"]
        if taylor_label not in styles:
            raise ValueError(f"No Taylor style is defined for {taylor_label!r}")
        rows.append({"dataset": taylor_label, **stats})
    return pd.DataFrame(rows), styles


def _format_decimal(value: float) -> str:
    """Format every displayed decimal consistently to two places."""
    return f"{value:.{DECIMAL_PLACES}f}"


def _metric_text_two_decimals(metrics: dict[str, float | int | str]) -> str:
    """Format the validation metrics with exactly two decimal places."""
    weighting = "Area-weighted\n" if metrics.get("weighting") == "grid-cell area" else ""
    r_value = float(metrics["R"])
    nmb_value = float(metrics["NMB_pct"])
    rmse_value = float(metrics["RMSE"])
    r_text = _format_decimal(r_value) if np.isfinite(r_value) else "NA"
    nmb_text = f"{nmb_value:+.{DECIMAL_PLACES}f}%".replace("-", "−") if np.isfinite(nmb_value) else "NA"
    rmse_text = _format_decimal(rmse_value) if np.isfinite(rmse_value) else "NA"
    return (
        weighting
        + f"N = {int(metrics['N']):,}\n"
        f"R = {r_text}\n"
        f"NMB = {nmb_text}\n"
        f"RMSE = {rmse_text}"
    )


def _format_taylor_tick(value: float) -> str:
    return _format_decimal(value)


def _plot_taylor_panel(
    ax: plt.Axes,
    panels: Sequence[dict],
    *,
    year: int,
) -> None:
    """Draw a compact normalized Taylor diagram in panel l."""
    summary, styles = _build_taylor_summary(panels, year=year)
    correlation = pd.to_numeric(summary["correlation"], errors="coerce").to_numpy()
    radius_value = pd.to_numeric(
        summary["normalized_model_std"], errors="coerce"
    ).to_numpy()
    finite = np.isfinite(correlation) & np.isfinite(radius_value)
    if not np.any(finite):
        raise ValueError("No datasets have finite Taylor coordinates")

    theta_max = float(np.pi if np.nanmin(correlation[finite]) < 0.0 else np.pi / 2.0)
    max_radius = max(1.55, float(np.nanmax(radius_value[finite]) * 1.12))
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_thetamin(0.0)
    ax.set_thetamax(np.degrees(theta_max))
    ax.set_ylim(0.0, max_radius)
    ax.set_facecolor("white")

    theta = np.linspace(0.0, theta_max, 320)
    radius = np.linspace(0.0, max_radius, 320)
    theta_grid, radius_grid = np.meshgrid(theta, radius)
    normalized_crmse = np.sqrt(
        1.0 + radius_grid**2 - 2.0 * radius_grid * np.cos(theta_grid)
    )
    contour_max = float(np.nanmax(normalized_crmse))
    contour_stop = min(max(1.0, contour_max * 0.84), max_radius * 1.03)
    contour_levels = np.linspace(0.2, contour_stop, 4)
    contour = ax.contour(
        theta_grid,
        radius_grid,
        normalized_crmse,
        levels=contour_levels,
        colors="#8A8A8A",
        linewidths=0.45,
        linestyles="--",
        zorder=1,
    )
    ax.clabel(
        contour,
        inline=True,
        fontsize=TAYLOR_CONTOUR_FONT_SIZE,
        fmt=_format_decimal,
        inline_spacing=2,
        colors="#666666",
    )

    ax.plot(theta, np.ones_like(theta), color="#222222", lw=0.85, zorder=3)
    if theta_max <= np.pi / 2.0:
        corr_ticks = np.array([1.0, 0.95, 0.9, 0.8, 0.6, 0.4, 0.0])
    else:
        corr_ticks = np.array([1.0, 0.9, 0.6, 0.0, -0.6, -0.9, -1.0])
    ax.set_xticks(np.arccos(corr_ticks))
    ax.set_xticklabels([_format_decimal(value) for value in corr_ticks])
    ax.tick_params(axis="x", pad=2.0, length=0, colors="#3B3B3B", labelsize=TICK_LABEL_FONT_SIZE)

    radius_ticks = np.arange(0.0, np.ceil(max_radius * 2.0) / 2.0 + 0.001, 0.5)
    radius_ticks = radius_ticks[radius_ticks <= max_radius + 1.0e-12]
    ax.set_yticks(radius_ticks)
    ax.set_yticklabels([_format_taylor_tick(value) for value in radius_ticks])
    ax.set_rlabel_position(82.0 if theta_max <= np.pi / 2.0 else 110.0)
    ax.tick_params(
        axis="y", pad=TAYLOR_RADIAL_TICK_PAD, length=0,
        colors="#444444", labelsize=TICK_LABEL_FONT_SIZE,
    )
    ax.grid(color="#C8C8C8", alpha=0.72, linewidth=0.42)
    ax.spines["polar"].set_color("#333333")
    ax.spines["polar"].set_linewidth(0.65)

    for index, row in summary.iterrows():
        corr = float(row["correlation"])
        std_ratio = float(row["normalized_model_std"])
        if not (np.isfinite(corr) and np.isfinite(std_ratio)):
            continue
        spec = styles[str(row["dataset"])]
        angle = float(np.arccos(np.clip(corr, -1.0, 1.0)))
        ax.plot(
            angle,
            std_ratio,
            marker=spec.marker,
            markersize=TAYLOR_MARKER_SIZE,
            color=spec.color,
            markeredgecolor="white",
            markeredgewidth=0.42,
            linestyle="none",
            zorder=7,
        )
        letter = chr(ord("a") + index)
        direction_x, direction_y = TAYLOR_MARKER_LABEL_DIRECTIONS.get(letter, (1, 1))
        label_offset = TAYLOR_MARKER_SIZE / 2.0 + TAYLOR_MARKER_LABEL_GAP
        ax.annotate(
            letter,
            (angle, std_ratio),
            xytext=(direction_x * label_offset, direction_y * label_offset),
            textcoords="offset points",
            ha="left" if direction_x > 0 else "right" if direction_x < 0 else "center",
            va="bottom" if direction_y > 0 else "top" if direction_y < 0 else "center",
            fontsize=TAYLOR_MARKER_LABEL_FONT_SIZE,
            fontweight="bold",
            color=spec.color,
            zorder=8,
        )

    ax.plot(
        [0.0],
        [1.0],
        marker="*",
        markersize=TAYLOR_REFERENCE_MARKER_SIZE,
        color="#222222",
        markeredgecolor="white",
        markeredgewidth=0.45,
        linestyle="none",
        clip_on=False,
        zorder=12,
    )
    ax.set_xlabel(
        "Markers a-k: panels a-k",
        fontsize=TAYLOR_XLABEL_FONT_SIZE,
        color="#444444",
    )
    ax.xaxis.set_label_coords(0.5, X_LABEL_Y)
    ax.text(
        -0.12,
        0.44,
        r"$\sigma_\mathrm{model}/\sigma_\mathrm{obs}$",
        transform=ax.transAxes,
        ha="center",
        va="center",
        rotation=90,
        fontsize=TAYLOR_YLABEL_FONT_SIZE,
        color="#333333",
    )


def plot_combined_scatter(
    panels: Iterable[dict],
    output_stem: Path,
    *,
    year: int,
    title: str | None = None,
) -> None:
    """Draw eleven density-hexbin panels and a Taylor diagram in a 4 x 3 grid."""
    set_validation_style()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT_FAMILY, "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": BASE_FONT_SIZE,
        "axes.linewidth": AXES_LINE_WIDTH,
        "axes.labelpad": Y_LABEL_PAD,
        "xtick.major.pad": TICK_PAD,
        "ytick.major.pad": TICK_PAD,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titlesize": AXES_TITLE_FONT_SIZE,
        "axes.labelsize": AXES_LABEL_FONT_SIZE,
        "xtick.labelsize": TICK_LABEL_FONT_SIZE,
        "ytick.labelsize": TICK_LABEL_FONT_SIZE,
        "legend.fontsize": LEGEND_FONT_SIZE,
    })
    panels = list(panels)
    if len(panels) != 11:
        raise ValueError(
            f"The combined figure requires exactly 11 validation panels, got {len(panels)}"
        )

    fig = plt.figure(
        figsize=(FIGURE_WIDTH_MM / 25.4, FIGURE_HEIGHT_MM / 25.4),
        dpi=150,
    )
    grid = fig.add_gridspec(
        4,
        3,
        left=GRID_LEFT,
        right=GRID_RIGHT,
        bottom=GRID_BOTTOM,
        top=GRID_TOP,
        wspace=GRID_WSPACE,
        hspace=GRID_HSPACE,
    )

    for index, panel in enumerate(panels):
        ax = fig.add_subplot(grid[index // 3, index % 3])
        points = panel["points"]
        metrics = _panel_metrics(points)
        x = points["obs"].to_numpy(float)
        y = points["model"].to_numpy(float)
        lo, hi = _scatter_limits(points)

        ax.hexbin(
            x,
            y,
            gridsize=_hexbin_gridsize(len(points)),
            extent=(lo, hi, lo, hi),
            mincnt=1,
            bins="log",
            cmap=_publication_colormap(panel["hex_cmap"]),
            alpha=HEXBIN_ALPHA,
            edgecolors="white",
            linewidths=HEXBIN_EDGE_WIDTH,
            rasterized=True,
            zorder=2,
        )
        ax.plot(
            [lo, hi],
            [lo, hi],
            color=ONE_TO_ONE_COLOR,
            lw=ONE_TO_ONE_LINE_WIDTH,
            ls=(0, (4, 2.4)),
            label="1:1",
            zorder=1,
        )
        slope = float(metrics["slope_through_origin"])
        if np.isfinite(slope):
            xx = np.array([min(0.0, lo), hi])
            ax.plot(
                xx,
                slope * xx,
                color=FIT_COLOR,
                lw=FIT_LINE_WIDTH,
                label=f"Fit: y = {slope:.{DECIMAL_PLACES}f}x",
                zorder=3,
            )

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        unit = panel.get("unit", "")
        unit_suffix = f" ({unit})" if unit else ""
        ax.set_xlabel(panel["obs_label"] + unit_suffix)
        ax.xaxis.set_label_coords(0.5, X_LABEL_Y)
        ax.set_ylabel(panel["model_label"] + unit_suffix)
        ax.set_title(panel["scatter_title"], pad=TITLE_PAD)
        ax.xaxis.set_major_locator(_scatter_tick_locator(lo, hi))
        ax.yaxis.set_major_locator(_scatter_tick_locator(lo, hi))
        decimal_formatter = FormatStrFormatter(f"%.{DECIMAL_PLACES}f")
        ax.xaxis.set_major_formatter(decimal_formatter)
        ax.yaxis.set_major_formatter(decimal_formatter)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which="both", top=True, right=True)
        ax.grid(False)
        ax.text(
            0.04,
            0.96,
            _metric_text_two_decimals(metrics),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=METRIC_FONT_SIZE,
            linespacing=1.10,
            bbox=dict(
                boxstyle="round,pad=0.20",
                facecolor="white",
                edgecolor="#AAAAAA",
                linewidth=0.30,
                alpha=0.95,
            ),
            zorder=5,
        )
        legend = ax.legend(
            loc="lower right",
            handlelength=1.6,
            borderpad=0.22,
            labelspacing=0.22,
            handletextpad=0.40,
            fontsize=LEGEND_FONT_SIZE,
        )
        if panel["label"] in LEGEND_ANCHOR_OVERRIDES:
            legend.set_bbox_to_anchor(LEGEND_ANCHOR_OVERRIDES[panel["label"]])
        ax.text(
            PANEL_LABEL_X,
            PANEL_LABEL_Y,
            chr(ord("a") + index),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=PANEL_LABEL_FONT_SIZE,
            fontweight="bold",
        )

    taylor_ax = fig.add_subplot(grid[3, 2], projection="polar")
    _plot_taylor_panel(taylor_ax, panels, year=year)
    taylor_ax.text(
        PANEL_LABEL_X,
        PANEL_LABEL_Y,
        "l",
        transform=taylor_ax.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_LABEL_FONT_SIZE,
        fontweight="bold",
    )

    _save_publication_figure(fig, Path(output_stem))
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument("--aeronet-land", type=Path)
    parser.add_argument("--aeronet-ocean", type=Path)
    parser.add_argument("--merra2", type=Path)
    parser.add_argument("--ceres", type=Path)
    parser.add_argument("--modis", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Publication-size 4x3 figure stem; 600 dpi .png and .pdf are appended.",
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=None,
        help="Combined metric CSV path (default: evaluation_all/validation_metrics_YEAR.csv).",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional combined-figure title.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    panels = load_validation_panels(
        year=args.year,
        aeronet_land=args.aeronet_land,
        aeronet_ocean=args.aeronet_ocean,
        merra2=args.merra2,
        ceres=args.ceres,
        modis=args.modis,
    )
    figure_stem = args.output or DEFAULT_OUTPUT_DIR / "figs1_evaluation"

    plot_combined_scatter(
        panels,
        figure_stem,
        year=args.year,
        title=args.title,
    )

    metric_rows = []
    for panel in panels:
        values = _panel_metrics(panel["points"])
        metric_rows.append(
            {
                "dataset": panel["label"],
                "target_grid": (
                    "GEOS-Chem 4x5"
                    if "area_weight" in panel["points"].columns
                    else "point/model-grid matched"
                ),
                "weighting": values["weighting"],
                "N": values["N"],
                "R": values["R"],
                "NMB_pct": values["NMB_pct"],
                "RMSE": values["RMSE"],
                "slope_through_origin": values["slope_through_origin"],
            }
        )
    metrics_path = (
        args.metrics_output
        or DEFAULT_OUTPUT_DIR / "derived" / "figs1_evaluation" / f"validation_metrics_{args.year}.csv"
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False, float_format=f"%.{DECIMAL_PLACES}f")

    print(f"Saved combined figure: {Path(figure_stem).with_suffix('.png').resolve()}")
    print(f"Saved combined PDF: {Path(figure_stem).with_suffix('.pdf').resolve()}")
    print(f"Saved combined metrics: {Path(metrics_path).resolve()}")
    for index, panel in enumerate(panels):
        metrics = _panel_metrics(panel["points"])
        print(
            f"{chr(ord('a') + index)} {panel['label']}: "
            f"N={int(metrics['N']):,}, R={float(metrics['R']):.{DECIMAL_PLACES}f}, "
            f"NMB={float(metrics['NMB_pct']):+.{DECIMAL_PLACES}f}%, "
            f"RMSE={float(metrics['RMSE']):.{DECIMAL_PLACES}f}"
        )
    print("l normalized Taylor diagram: panels a-k")
    print(
        f"Publication canvas: {FIGURE_WIDTH_MM:g} x {FIGURE_HEIGHT_MM:g} mm; "
        f"raster resolution: {EXPORT_DPI} dpi; embedded PDF fonts."
    )


if __name__ == "__main__":
    main()
