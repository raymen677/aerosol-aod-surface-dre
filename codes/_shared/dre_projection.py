"""Shared surface DRE scenario definitions and data access for Figure 2.

Use codes/mian/fig2_surface_dre.py for export.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import sys
from dre_inputs import find_data_root, global_cell_weights as _cell_weights, equal_month_weights
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd
from netCDF4 import Dataset, num2date


INPUT_DIRECTORY = "data_dre"
BASE_SCENARIO = "m"
BASE_YEAR = 2023
YEARS = (2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100)
SCENARIOS = ("h", "hl", "m", "ml", "l", "vl", "ln")
SCENARIO_LABELS = {
    "h": "H",
    "hl": "HL",
    "m": "M",
    "ml": "ML",
    "l": "L",
    "vl": "VL",
    "ln": "LN",
}
SCENARIO_COLORS = {
    "h": "#D95F02",
    "hl": "#E6AB02",
    "m": "#111111",
    "ml": "#CC78A6",
    "l": "#009E73",
    "vl": "#2E7D32",
    "ln": "#4DB6AC",
}
SCENARIO_MARKERS = {
    "h": "o",
    "hl": "s",
    "m": "D",
    "ml": "P",
    "l": "^",
    "vl": "v",
    "ln": "X",
}
COMPONENTS = ("PM", "BC", "OA", "NI", "SU")
# variable: (display name, short title, output stem, major tick interval)
# Keep the original PM tick intervals; other components use adaptive scales.
VARIABLES = OrderedDict(
    (
        f"RadAllSky{band}Surf_{component}",
        (
            f"All-sky {band} surface ({component})",
            f"{component} all-sky {band} surface",
            f"fig3_cmip7_all_sky_{band.lower()}_surface_dre_projection_analogue",
            (0.005 if band == "LW" else 0.2) if component == "PM" else None,
        ),
    )
    for component in COMPONENTS
    for band in ("LW", "SW")
)
NEAR_TERM_YEARS = (2030, 2040, 2050)
LONG_TERM_YEARS = (2080, 2090, 2100)
_FILENAME_RE = re.compile(r"^dre_(?P<scenario>[A-Za-z]+)_(?P<year>\d{4})\.nc$")

# Merge nitrate and ammonium diagnostics before averaging; retain the NI name.
SOURCE_VARIABLES = {
    variable: (variable, variable.rsplit("_", 1)[0] + "_AM")
    if variable.endswith("_NI") else (variable,)
    for variable in VARIABLES
}

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#333333",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "axes.unicode_minus": False,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def find_project_root(start: str | Path | None = None) -> Path:
    """Resolve the project from any figure directory or explicit input path."""
    return find_data_root(start).parent


def _read_coords(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with Dataset(path) as dataset:
        if "lat" not in dataset.variables or "lon" not in dataset.variables:
            raise KeyError(f"{path} must contain lat and lon coordinates.")
        return (
            np.asarray(dataset.variables["lat"][:], dtype=float),
            np.asarray(dataset.variables["lon"][:], dtype=float),
        )


def _read_global_mean(
    path: Path,
    variable: str,
    weights: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
) -> float:
    """Read a component (NI = NI + AM) and calculate its global annual mean."""
    sources = SOURCE_VARIABLES.get(variable, (variable,))
    with Dataset(path) as dataset:
        missing = [source for source in sources if source not in dataset.variables]
        if missing:
            available = ", ".join(dataset.variables.keys())
            raise KeyError(f"{path} does not contain {missing}; available: {available}")
        t = dataset["time"]
        monthly_weights = equal_month_weights(num2date(t[:], t.units, getattr(t, "calendar", "standard")))
        file_lat = np.asarray(dataset.variables["lat"][:], dtype=float)
        file_lon = np.asarray(dataset.variables["lon"][:], dtype=float)
        if not np.array_equal(file_lat, lat) or not np.array_equal(file_lon, lon):
            raise ValueError(f"Coordinates in {path} do not match the baseline grid.")
        values = None
        for source in sources:
            diagnostic = dataset.variables[source]
            if diagnostic.dimensions != ("time", "lat", "lon"):
                raise ValueError(
                    f"{path}:{source} must be time x lat x lon; "
                    f"found dimensions {diagnostic.dimensions}."
                )
            source_values = np.ma.filled(diagnostic[:], np.nan).astype(float)
            if values is None:
                values = source_values
            else:
                if source_values.shape != values.shape:
                    raise ValueError(f"{path}:{source} does not match the {variable} shape.")
                values = values + source_values

    valid = np.isfinite(values)
    weighted_sum = np.nansum(values * weights[None, :, :], axis=(1, 2))
    weight_sum = np.sum(np.where(valid, weights[None, :, :], 0.0), axis=(1, 2))
    monthly = np.divide(
        weighted_sum,
        weight_sum,
        out=np.full(weight_sum.shape, np.nan, dtype=float),
        where=weight_sum > 0.0,
    )
    if not np.isfinite(monthly).any():
        raise ValueError(f"{path}:{variable} contains no finite values.")
    return float(np.ma.average(np.ma.masked_invalid(monthly), weights=monthly_weights))


def _discover_files(root: Path) -> dict[str, dict[int, Path]]:
    discovered: dict[str, dict[int, Path]] = {}
    for scenario in SCENARIOS:
        directory = root / scenario
        files: dict[int, Path] = {}
        for path in sorted(directory.glob(f"dre_{scenario}_*.nc")):
            match = _FILENAME_RE.match(path.name)
            if match is not None:
                files[int(match.group("year"))] = path
        missing = sorted(set(YEARS) - set(files))
        if missing:
            raise FileNotFoundError(f"Scenario {scenario.upper()} is missing snapshots: {missing}")
        discovered[scenario] = {year: files[year] for year in YEARS}
    return discovered


def load_data(project_root: str | Path | None = None) -> dict:
    """Load absolute DRE and changes relative to the 2023 M baseline."""
    root = find_project_root(project_root)
    source_root = next(
        directory
        for directory in (root / INPUT_DIRECTORY, root)
        if (directory / BASE_SCENARIO / f"dre_{BASE_SCENARIO}_{BASE_YEAR}.nc").is_file()
    )
    base_path = source_root / BASE_SCENARIO / f"dre_{BASE_SCENARIO}_{BASE_YEAR}.nc"
    lat, lon = _read_coords(base_path)
    weights = _cell_weights(lat, lon)
    files = _discover_files(source_root)

    base_global: dict[str, float] = {}
    absolute: dict[str, dict[str, dict[int, float]]] = {
        variable: {scenario: {} for scenario in SCENARIOS} for variable in VARIABLES
    }
    delta: dict[str, dict[str, dict[int, float]]] = {
        variable: {scenario: {} for scenario in SCENARIOS} for variable in VARIABLES
    }

    for variable in VARIABLES:
        base_value = _read_global_mean(base_path, variable, weights, lat, lon)
        base_global[variable] = base_value
        for scenario in SCENARIOS:
            for year in YEARS:
                value = _read_global_mean(files[scenario][year], variable, weights, lat, lon)
                absolute[variable][scenario][year] = value
                delta[variable][scenario][year] = value - base_value

    return {
        "root": root,
        "source_root": source_root,
        "base_path": base_path,
        "base_global": base_global,
        "absolute": absolute,
        "delta": delta,
    }


def make_tables(data: dict) -> dict[str, pd.DataFrame]:
    """Create absolute, baseline-relative, period, and pathway-envelope tables."""
    trajectory_rows: list[dict] = []
    period_rows: list[dict] = []
    envelope_rows: list[dict] = []

    for variable, (display_name, _, _, _) in VARIABLES.items():
        base = data["base_global"][variable]
        for scenario in SCENARIOS:
            for year in YEARS:
                delta_value = data["delta"][variable][scenario][year]
                trajectory_rows.append(
                    {
                        "variable": variable,
                        "component": variable.rsplit("_", 1)[1],
                        "source_variables": " + ".join(SOURCE_VARIABLES[variable]),
                        "variable_label": display_name,
                        "scenario": scenario,
                        "scenario_label": SCENARIO_LABELS[scenario],
                        "year": year,
                        "dre_W_m-2": data["absolute"][variable][scenario][year],
                        "delta_dre_vs_m_2023_W_m-2": delta_value,
                        "percent_change_vs_m_2023": (
                            100.0 * delta_value / base if base != 0.0 else np.nan
                        ),
                    }
                )

        for period, period_years in (
            ("near-term_2030-2050", NEAR_TERM_YEARS),
            ("long-term_2080-2100", LONG_TERM_YEARS),
        ):
            for scenario in SCENARIOS:
                absolute_values = np.asarray(
                    [data["absolute"][variable][scenario][year] for year in period_years],
                    dtype=float,
                )
                delta_values = np.asarray(
                    [data["delta"][variable][scenario][year] for year in period_years],
                    dtype=float,
                )
                period_rows.append(
                    {
                        "variable": variable,
                        "component": variable.rsplit("_", 1)[1],
                        "source_variables": " + ".join(SOURCE_VARIABLES[variable]),
                        "variable_label": display_name,
                        "period": period,
                        "scenario": scenario,
                        "scenario_label": SCENARIO_LABELS[scenario],
                        "min_dre_W_m-2": float(absolute_values.min()),
                        "q25_dre_W_m-2": float(np.percentile(absolute_values, 25)),
                        "mean_dre_W_m-2": float(absolute_values.mean()),
                        "q75_dre_W_m-2": float(np.percentile(absolute_values, 75)),
                        "max_dre_W_m-2": float(absolute_values.max()),
                        "min_delta_dre_vs_m_2023_W_m-2": float(delta_values.min()),
                        "q25_delta_dre_vs_m_2023_W_m-2": float(
                            np.percentile(delta_values, 25)
                        ),
                        "mean_delta_dre_vs_m_2023_W_m-2": float(delta_values.mean()),
                        "q75_delta_dre_vs_m_2023_W_m-2": float(
                            np.percentile(delta_values, 75)
                        ),
                        "max_delta_dre_vs_m_2023_W_m-2": float(delta_values.max()),
                    }
                )

        for year in YEARS:
            absolute_values = np.asarray(
                [data["absolute"][variable][scenario][year] for scenario in SCENARIOS],
                dtype=float,
            )
            delta_values = np.asarray(
                [data["delta"][variable][scenario][year] for scenario in SCENARIOS],
                dtype=float,
            )
            envelope_rows.append(
                {
                    "variable": variable,
                    "component": variable.rsplit("_", 1)[1],
                    "source_variables": " + ".join(SOURCE_VARIABLES[variable]),
                    "variable_label": display_name,
                    "year": year,
                    "pathway_min_dre_W_m-2": float(absolute_values.min()),
                    "pathway_max_dre_W_m-2": float(absolute_values.max()),
                    "pathway_mean_dre_W_m-2": float(absolute_values.mean()),
                    "m_dre_W_m-2": data["absolute"][variable]["m"][year],
                    "pathway_min_delta_dre_W_m-2": float(delta_values.min()),
                    "pathway_max_delta_dre_W_m-2": float(delta_values.max()),
                    "pathway_mean_delta_dre_W_m-2": float(delta_values.mean()),
                    "m_delta_dre_W_m-2": data["delta"][variable]["m"][year],
                }
            )

    return {
        "trajectory": pd.DataFrame(trajectory_rows),
        "period": pd.DataFrame(period_rows),
        "envelope": pd.DataFrame(envelope_rows),
    }


def natural_cubic_interpolate(
    x: np.ndarray,
    y: np.ndarray,
    x_new: np.ndarray,
) -> np.ndarray:
    """Natural cubic-spline interpolation copied from the AOD analogue."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("x and y must be one-dimensional arrays of equal length")
    if x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("x must contain at least two strictly increasing values")
    if x.size == 2:
        return np.interp(x_new, x, y)

    h = np.diff(x)
    matrix = np.zeros((x.size, x.size), dtype=float)
    rhs = np.zeros(x.size, dtype=float)
    matrix[0, 0] = 1.0
    matrix[-1, -1] = 1.0
    for index in range(1, x.size - 1):
        matrix[index, index - 1] = h[index - 1]
        matrix[index, index] = 2.0 * (h[index - 1] + h[index])
        matrix[index, index + 1] = h[index]
        rhs[index] = 6.0 * (
            (y[index + 1] - y[index]) / h[index]
            - (y[index] - y[index - 1]) / h[index - 1]
        )
    second_derivatives = np.linalg.solve(matrix, rhs)

    interval = np.searchsorted(x, x_new, side="right") - 1
    interval = np.clip(interval, 0, x.size - 2)
    local_h = x[interval + 1] - x[interval]
    left_weight = (x[interval + 1] - x_new) / local_h
    right_weight = (x_new - x[interval]) / local_h
    return (
        left_weight * y[interval]
        + right_weight * y[interval + 1]
        + (
            (left_weight**3 - left_weight) * second_derivatives[interval]
            + (right_weight**3 - right_weight) * second_derivatives[interval + 1]
        )
        * local_h**2
        / 6.0
    )


def smooth_grid(x: np.ndarray, samples_per_interval: int = 48) -> np.ndarray:
    """Create a dense grid that includes every original x coordinate."""
    pieces = [
        np.linspace(left, right, samples_per_interval + 1, endpoint=False)
        for left, right in zip(x[:-1], x[1:])
    ]
    return np.concatenate([*pieces, x[-1:]])


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.10,
        1.035,
        label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def plot_figure(data: dict, variable: str) -> plt.Figure:
    """Draw one smooth 1 x 2 projection figure in the AOD analogue style."""
    if variable not in VARIABLES:
        raise KeyError(f"Unknown variable {variable!r}; expected one of {tuple(VARIABLES)}")

    display_name, short_name, _, tick_step = VARIABLES[variable]
    fig = plt.figure(figsize=(13.8, 6.8), facecolor="white")
    grid = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=(3.0, 2.0),
        left=0.075,
        right=0.970,
        bottom=0.145,
        top=0.835,
        wspace=0.075,
    )
    ax = fig.add_subplot(grid[0, 0])
    ax_summary = fig.add_subplot(grid[0, 1], sharey=ax)

    years = np.asarray(YEARS, dtype=float)
    x_snapshots = np.r_[BASE_YEAR, years]
    x_smooth = smooth_grid(x_snapshots, samples_per_interval=160)

    smooth_pathways: dict[str, np.ndarray] = {}
    snapshot_pathways: dict[str, np.ndarray] = {}
    for scenario in SCENARIOS:
        snapshot_values = np.r_[
            0.0,
            [data["delta"][variable][scenario][year] for year in YEARS],
        ].astype(float)
        snapshot_pathways[scenario] = snapshot_values
        smooth_pathways[scenario] = natural_cubic_interpolate(
            x_snapshots, snapshot_values, x_smooth
        )

    smooth_matrix = np.vstack([smooth_pathways[scenario] for scenario in SCENARIOS])
    envelope_min = smooth_matrix.min(axis=0)
    envelope_max = smooth_matrix.max(axis=0)
    envelope_light = "#C9D99F"
    grid_color = "#D7D7D7"

    # Match the reference's period background bands and boundary lines.
    ax.axvspan(
        NEAR_TERM_YEARS[0],
        NEAR_TERM_YEARS[-1],
        facecolor="#DCE7EE",
        alpha=0.42,
        edgecolor="none",
        zorder=0,
    )
    ax.axvspan(
        LONG_TERM_YEARS[0],
        LONG_TERM_YEARS[-1],
        facecolor="#EFE7DA",
        alpha=0.44,
        edgecolor="none",
        zorder=0,
    )
    for boundary in (
        NEAR_TERM_YEARS[0],
        NEAR_TERM_YEARS[-1],
        LONG_TERM_YEARS[0],
        LONG_TERM_YEARS[-1],
    ):
        ax.axvline(
            boundary,
            color="#B8B8B8",
            linewidth=0.65,
            alpha=0.70,
            zorder=0.5,
        )

    ax.fill_between(
        x_smooth,
        envelope_min,
        envelope_max,
        color=envelope_light,
        alpha=0.62,
        linewidth=0,
        zorder=1,
        label="CMIP7 pathway spread (min–max)",
    )

    # Smooth curves are drawn first; exact snapshots are drawn over them.
    for scenario in SCENARIOS:
        is_central = scenario == "m"
        color = SCENARIO_COLORS[scenario]
        ax.plot(
            x_smooth,
            smooth_pathways[scenario],
            color=color,
            linewidth=3.15 if is_central else 2.10,
            alpha=1.0 if is_central else 0.94,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=5 if is_central else 3,
        )

        # The common 2023 baseline is drawn once on the central pathway.
        marker_x = x_snapshots if is_central else years
        marker_y = snapshot_pathways[scenario] if is_central else snapshot_pathways[scenario][1:]
        ax.scatter(
            marker_x,
            marker_y,
            s=48 if is_central else 38,
            marker="o" if is_central else SCENARIO_MARKERS[scenario],
            facecolor=color,
            edgecolor="white",
            linewidth=0.95,
            zorder=7 if is_central else 6,
        )

    ax.axhline(
        0.0,
        color="#666666",
        linewidth=0.85,
        linestyle=(0, (3, 2)),
        zorder=2,
    )
    ax.axvline(
        BASE_YEAR,
        color="#8A8A8A",
        linewidth=0.75,
        linestyle=(0, (2, 2)),
        zorder=2,
    )

    all_values = np.r_[envelope_min, envelope_max, 0.0]
    if tick_step is None:
        # Species differ by orders of magnitude; PM-sized ticks would flatten
        # the smaller components or round every tick label to zero.
        span = float(np.ptp(all_values))
        padding = max(0.08 * span, np.finfo(float).eps)
        ticks = MaxNLocator(nbins=6, min_n_ticks=3).tick_values(
            float(all_values.min()) - padding,
            float(all_values.max()) + padding,
        )
        y_min, y_max = float(ticks[0]), float(ticks[-1])
        tick_step = float(ticks[1] - ticks[0])
    else:
        # Preserve the original PM axis bounds.
        y_min = float(np.floor((all_values.min() - 0.0025) / 0.005) * 0.005)
        y_max = float(np.ceil((all_values.max() + 0.0025) / 0.005) * 0.005)
    tick_format = "%.3g" if tick_step < 0.001 else "%.3f"
    ax.set_xlim(2021, 2102)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([BASE_YEAR, *YEARS])
    ax.text(
        np.mean(NEAR_TERM_YEARS),
        0.025,
        "Near-term  2030–2050",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color="#607784",
        zorder=9,
    )
    ax.text(
        np.mean(LONG_TERM_YEARS),
        0.025,
        "Long-term  2080–2100",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color="#806E55",
        zorder=9,
    )
    ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax.yaxis.set_major_formatter(FormatStrFormatter(tick_format))
    ax.set_xlabel("Scenario snapshot year")
    ax.set_ylabel(
        r"Global area-weighted $\Delta$DRE relative to the 2023 M baseline (W m$^{-2}$)"
    )
    ax.set_title(
        f"Global {short_name} DRE anomalies relative to the 2023 M baseline",
        loc="left",
        fontweight="bold",
        pad=9,
    )
    ax.grid(axis="both", color=grid_color, linewidth=0.55, linestyle="--", alpha=0.75)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.9)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color="#111111",
            linewidth=3.15,
            marker="o",
            markerfacecolor="#111111",
            markeredgecolor="white",
            markersize=6.0,
            label="M pathway",
        ),
        Patch(
            facecolor=envelope_light,
            edgecolor="none",
            alpha=0.62,
            label="CMIP7 pathway spread (min–max)",
        ),
        *[
            Line2D(
                [0],
                [0],
                color=SCENARIO_COLORS[scenario],
                marker=SCENARIO_MARKERS[scenario],
                markerfacecolor=SCENARIO_COLORS[scenario],
                markeredgecolor="white",
                markeredgewidth=0.55,
                linewidth=2.10,
                markersize=5.7,
                label=SCENARIO_LABELS[scenario],
            )
            for scenario in SCENARIOS
            if scenario != "m"
        ],
    ]
    ax.legend(
        handles=legend_handles,
        frameon=False,
        ncol=3,
        loc="upper left",
        bbox_to_anchor=(0.008, 0.995),
        columnspacing=0.85,
        handlelength=1.85,
        handletextpad=0.45,
        borderaxespad=0.0,
        fontsize=7.1,
    )
    add_panel_label(ax, "a")

    # ----------------------- near-/long-term summary ranges ----------------------
    period_specs = (
        ("Near-term\n2030–2050", NEAR_TERM_YEARS),
        ("Long-term\n2080–2100", LONG_TERM_YEARS),
    )
    period_centers = np.array([0.0, 1.35])
    scenario_offsets = np.linspace(-0.45, 0.45, len(SCENARIOS))
    band_width = 0.105
    all_band_positions: list[float] = []
    all_band_labels: list[str] = []

    for center, (period_label, period_years) in zip(period_centers, period_specs):
        positions = center + scenario_offsets
        for position, scenario in zip(positions, SCENARIOS):
            values = np.array(
                [data["delta"][variable][scenario][year] for year in period_years],
                dtype=float,
            )
            minimum = float(values.min())
            maximum = float(values.max())
            q25, q75 = np.percentile(values, [25, 75])
            mean_value = float(values.mean())
            color = SCENARIO_COLORS[scenario]

            ax_summary.add_patch(
                Rectangle(
                    (position - band_width / 2.0, minimum),
                    band_width,
                    maximum - minimum,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.24,
                    linewidth=0,
                    zorder=3,
                )
            )
            ax_summary.add_patch(
                Rectangle(
                    (position - band_width / 2.0, q25),
                    band_width,
                    q75 - q25,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.56,
                    linewidth=0,
                    zorder=4,
                )
            )
            ax_summary.scatter(
                position,
                mean_value,
                s=26,
                marker="o",
                facecolor="#111111",
                edgecolor="white",
                linewidth=0.6,
                zorder=7,
            )

        ax_summary.text(
            center,
            0.965,
            period_label,
            transform=ax_summary.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8.2,
            linespacing=1.05,
        )
        all_band_positions.extend(positions.tolist())
        all_band_labels.extend(SCENARIO_LABELS[scenario] for scenario in SCENARIOS)

    ax_summary.axvline(
        0.675,
        color="#BDBDBD",
        linewidth=1.05,
        zorder=1,
    )
    ax_summary.axhline(
        0.0,
        color="#666666",
        linewidth=0.85,
        linestyle=(0, (3, 2)),
        zorder=2,
    )
    ax_summary.set_xlim(-0.62, 1.97)
    ax_summary.set_xticks(all_band_positions, all_band_labels)
    ax_summary.tick_params(axis="x", labelsize=7.1, pad=4)
    ax_summary.set_xlabel("Emission scenario", labelpad=10)
    ax_summary.grid(axis="y", color=grid_color, linewidth=0.55, linestyle="--", alpha=0.75)
    ax_summary.grid(axis="x", visible=False)
    ax_summary.set_axisbelow(True)
    ax_summary.set_title(
        "Near-/long-term summary distributions",
        loc="left",
        fontweight="bold",
        pad=25,
    )
    ax_summary.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax_summary.yaxis.set_major_formatter(FormatStrFormatter(tick_format))
    ax_summary.yaxis.tick_right()
    ax_summary.tick_params(axis="y", labelleft=False, labelright=True)
    for spine in ax_summary.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.9)

    ax_summary.legend(
        handles=[
            Patch(
                facecolor="#A9C47F",
                edgecolor="none",
                alpha=0.24,
                label="Full range (min–max)",
            ),
            Patch(
                facecolor="#6A8F3A",
                edgecolor="none",
                alpha=0.56,
                label="Middle 50% (IQR)",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="#111111",
                markerfacecolor="#111111",
                markeredgecolor="white",
                linewidth=0,
                markersize=5.0,
                label="Period mean",
            ),
        ],
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.82,
        fontsize=6.7,
        ncol=1,
        loc="lower left",
        bbox_to_anchor=(0.012, 0.018),
        borderaxespad=0.0,
        borderpad=0.35,
        labelspacing=0.28,
        handlelength=1.45,
        handletextpad=0.45,
    )
    add_panel_label(ax_summary, "b")

    if variable.endswith("_NI"):
        fig.text(
            0.075,
            0.91,
            "Nitrate NI = NI + AM (including the 2023 M baseline)",
            fontsize=9,
            color="0.35",
            ha="left",
        )
    fig.suptitle(
        f"CMIP7 future {short_name} DRE projection and pathway spread",
        fontsize=13.5,
        fontweight="bold",
        x=0.075,
        ha="left",
    )
    return fig


def save_outputs(
    root: Path,
    data: dict,
    tables: dict[str, pd.DataFrame],
) -> dict[str, tuple[Path, Path]]:
    output_dir = Path(__file__).resolve().parent
    paths: dict[str, tuple[Path, Path]] = {}
    for variable in VARIABLES:
        component = variable.rsplit("_", 1)[1]
        component_dir = output_dir / component
        component_dir.mkdir(parents=True, exist_ok=True)
        _, _, stem, _ = VARIABLES[variable]
        figure = plot_figure(data, variable)
        png_path = component_dir / f"{stem}.png"
        pdf_path = component_dir / f"{stem}.pdf"
        figure.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
        figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        paths[variable] = (png_path, pdf_path)

    return paths


def main(project_root: str | Path | None = None, show: bool = False) -> dict:
    data = load_data(project_root)
    tables = make_tables(data)
    paths = save_outputs(data["root"], data, tables)

    print(f"Project root: {data['root']}")
    print("2023 M baseline global-mean DRE by component:")
    for variable, (display_name, _, _, _) in VARIABLES.items():
        print(f"  {display_name}: {data['base_global'][variable]:+.8f} W m-2")
    print("Saved figures:")
    for variable, pair in paths.items():
        print(f"  {variable}: {pair[0]}")
        print(f"  {variable}: {pair[1]}")
    if show:
        for variable in VARIABLES:
            figure = plot_figure(data, variable)
            plt.show()
            plt.close(figure)
    return {"data": data, "tables": tables, "paths": paths}


if __name__ == "__main__":
    main()
