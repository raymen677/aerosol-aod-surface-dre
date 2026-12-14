"""Shared AOD loaders and statistics for Figure 1.

Each month has equal weight. The scenario envelope shows the range across
seven scenarios at each emission year. Use codes/mian/fig1_aod.py for export.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
from typing import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd
import xarray as xr
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from aod_data import BASE_SCENARIO, BASE_YEAR, YEARS, find_data_root as find_project_root
from aod_data import BASE_RELATIVE, global_annual_mean, load_monthly

# ------------------------------- configuration -------------------------------
OUTPUT_DIRECTORY = Path(__file__).resolve().parent.name
PNG_DPI = 600
VALUE_SCALE = 1_000.0
VARIABLE = "RadAOD550nm_PM"
COMPONENTS = {
    "PM": {"variables": ("RadAOD550nm_PM",), "label": "Total AOD (PM)"},
    "OA": {"variables": ("RadAOD550nm_OA",), "label": "Organic aerosol (OA)"},
    "BC": {"variables": ("RadAOD550nm_BC",), "label": "Black carbon (BC)"},
    "NI": {"variables": ("RadAOD550nm_NI", "RadAOD550nm_AM"), "label": "Nitrate (NI + AM)"},
    "SU": {"variables": ("RadAOD550nm_SU",), "label": "Sulfate (SU)"},
}

# Components retain the original Fig. 6 adaptive scale and endpoint means;
# PM retains the original Fig. 4 layout and dimensionless AOD scale.
COMPONENT_LAYOUT = {
    "figure_size": (16.0, 7.1),
    "trajectory_bounds": (0.075, 0.175, 0.555, 0.660),
    "summary_bounds": (0.670, 0.175, 0.285, 0.660),
    "x_limits": (2021, 2131),
    "mean_label_x": 2104.5,
    "label_gap_fraction": 0.058,
    "label_fontsize": 8.7,
}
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
# Muted, colour-blind-friendly pathway colours.  The M pathway is black, as
# in the reference figure; the green uncertainty envelope remains visually
# dominant while the other pathway curves are distinguishable but restrained.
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
_FILENAME_RE = re.compile(r"^aod_(?P<scenario>[A-Za-z]+)_(?P<year>\d{4})\.nc$")

NEAR_TERM_YEARS = (2030, 2040, 2050)
LONG_TERM_YEARS = (2080, 2090, 2100)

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


def load_field(path: Path, variable: str = VARIABLE) -> xr.DataArray:
    return load_monthly(path, (variable,))[variable]


def discover_files(root: Path) -> dict[str, dict[int, Path]]:
    """Find all required scenario snapshots."""
    discovered: dict[str, dict[int, Path]] = {}
    for scenario in SCENARIOS:
        directory = root / scenario
        files: dict[int, Path] = {}
        for path in sorted(directory.glob(f"aod_{scenario}_*.nc")):
            match = _FILENAME_RE.match(path.name)
            if match is not None:
                files[int(match.group("year"))] = path
        missing = sorted(set(YEARS) - set(files))
        if missing:
            raise FileNotFoundError(
                f"Scenario {scenario.upper()} is missing snapshots: {missing}"
            )
        discovered[scenario] = {year: files[year] for year in YEARS}
    return discovered


def validate_components(components: Sequence[str]) -> tuple[str, ...]:
    """Accept only unique supported component identifiers."""
    if isinstance(components, str):
        components = (components,)
    selected = tuple(component.upper() for component in components)
    if not selected:
        raise ValueError("Select at least one component.")
    if len(set(selected)) != len(selected):
        raise ValueError("Components must not be repeated.")
    unsupported = sorted(set(selected) - set(COMPONENTS))
    if unsupported:
        raise ValueError(f"Unsupported components: {unsupported}; available: {tuple(COMPONENTS)}")
    return selected


def load_component_data(
    root: Path,
    components: Sequence[str] = tuple(COMPONENTS),
    *,
    verbose: bool = False,
) -> dict[str, dict]:
    """Read each snapshot once and subtract M_2023 before any averaging.

    Nitrate is NI + AM, combined only after each constituent is differenced.
    PM is loaded independently, never reconstructed from component sums.
    """
    root = Path(root)
    selected = validate_components(components)
    # PM supplies the same spatial grid/weights even for a component-only run.
    variables = tuple(dict.fromkeys(
        (VARIABLE, *(variable for component in selected for variable in COMPONENTS[component]["variables"]))
    ))
    base_path = root / BASE_RELATIVE
    base = load_monthly(base_path, variables)
    result = {}
    for component in selected:
        spec = COMPONENTS[component]
        baseline_field = sum(base[variable] for variable in spec["variables"])
        base_global = float(global_annual_mean(baseline_field))
        if not np.isfinite(base_global) or base_global <= 0.0:
            raise ValueError(f"Invalid M_2023 global AOD for {component}: {base_global}")
        result[component] = {
            "root": root,
            "component": component,
            "component_label": spec["label"],
            "source_variables": "+".join(spec["variables"]),
            "base_global": base_global,
            "delta": {scenario: {} for scenario in SCENARIOS},
            "absolute": {scenario: {} for scenario in SCENARIOS},
        }

    files = discover_files(root)
    for scenario in SCENARIOS:
        for year in YEARS:
            path = files[scenario][year]
            future = load_monthly(path, variables)
            try:
                future, base_aligned = xr.align(future, base, join="exact")
            except ValueError as exc:
                raise ValueError(f"Coordinates do not match between {path} and {base_path}") from exc
            anomaly = future - base_aligned
            for component in selected:
                names = COMPONENTS[component]["variables"]
                combined_delta = sum(anomaly[variable] for variable in names)
                combined_absolute = sum(future[variable] for variable in names)
                delta = float(global_annual_mean(combined_delta))
                absolute = float(global_annual_mean(combined_absolute))
                if not np.isfinite(delta) or not np.isfinite(absolute):
                    raise ValueError(f"Nonfinite global AOD for {scenario.upper()} {year} {component}")
                result[component]["delta"][scenario][year] = delta
                result[component]["absolute"][scenario][year] = absolute
        if verbose:
            print(f"Loaded {SCENARIO_LABELS[scenario]}: {len(YEARS)} snapshots, {len(selected)} components", flush=True)
    return result


def load_data(root: Path, component: str = "PM") -> dict:
    """Load one component; the default PM API remains usable by Fig. 5/overall."""
    selected = validate_components((component,))[0]
    return load_component_data(root, (selected,))[selected]


def make_tables(data: dict) -> dict[str, pd.DataFrame]:
    """Create trajectories, period/envelope summaries, and component path means."""
    base_global = data["base_global"]
    delta = data["delta"]

    trajectory_rows: list[dict] = []
    for scenario in SCENARIOS:
        for year in YEARS:
            value = delta[scenario][year]
            trajectory_rows.append(
                {
                    "scenario": scenario,
                    "scenario_label": SCENARIO_LABELS[scenario],
                    "year": year,
                    "delta_aod_550": value,
                    "percent_change_vs_2023": 100.0 * value / base_global,
                }
            )
    trajectory = pd.DataFrame(trajectory_rows)

    period_rows: list[dict] = []
    for period, period_years in (
        ("near-term_2030-2050", NEAR_TERM_YEARS),
        ("long-term_2080-2100", LONG_TERM_YEARS),
    ):
        for scenario in SCENARIOS:
            values = np.array([delta[scenario][year] for year in period_years])
            period_rows.append(
                {
                    "period": period,
                    "scenario": scenario,
                    "scenario_label": SCENARIO_LABELS[scenario],
                    "mean_delta_aod_550": float(values.mean()),
                    "percent_change_vs_2023": float(100.0 * values.mean() / base_global),
                    "first_snapshot_year": period_years[0],
                    "last_snapshot_year": period_years[-1],
                }
            )
    period_summary = pd.DataFrame(period_rows)

    envelope_rows: list[dict] = []
    for year in YEARS:
        values = np.array([delta[scenario][year] for scenario in SCENARIOS])
        envelope_rows.append(
            {
                "year": year,
                "pathway_min_delta_aod_550": float(values.min()),
                "pathway_max_delta_aod_550": float(values.max()),
                "pathway_mean_delta_aod_550": float(values.mean()),
                "m_delta_aod_550": float(delta["m"][year]),
                "pathway_min_percent": float(100.0 * values.min() / base_global),
                "pathway_max_percent": float(100.0 * values.max() / base_global),
            }
        )
    envelope = pd.DataFrame(envelope_rows)
    tables = {"trajectory": trajectory, "period": period_summary, "envelope": envelope}
    if "component" in data:
        means = []
        for scenario in SCENARIOS:
            mean = float(np.mean([delta[scenario][year] for year in YEARS]))
            means.append(
                {
                    "scenario": scenario,
                    "scenario_label": SCENARIO_LABELS[scenario],
                    "baseline_aod_550": base_global,
                    "mean_delta_aod_550": mean,
                    "mean_delta_aod_550_x1e3": mean * VALUE_SCALE,
                    "percent_change_vs_2023": 100.0 * mean / base_global,
                    "n_snapshots": len(YEARS),
                    "snapshot_years": ",".join(map(str, YEARS)),
                }
            )
        tables["pathway_means"] = pd.DataFrame(means)
        for table in tables.values():
            table.insert(0, "component", data["component"])
            table.insert(1, "component_label", data["component_label"])
            table.insert(2, "source_variables", data["source_variables"])
    return tables


def pchip_interpolate(
    x: np.ndarray,
    y: np.ndarray,
    x_new: np.ndarray,
) -> np.ndarray:
    """Shape-preserving piecewise-cubic interpolation without SciPy.

    This implements the Fritsch--Carlson/PCHIP slope construction.  The curve
    passes exactly through every supplied snapshot and avoids the oscillatory
    overshoot that an unconstrained cubic spline can introduce between sparse
    decadal values.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("x and y must be one-dimensional arrays of equal length")
    if x.size < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("x must contain at least two strictly increasing values")

    h = np.diff(x)
    slopes = np.diff(y) / h
    derivatives = np.empty_like(y)

    if x.size == 2:
        derivatives[:] = slopes[0]
    else:
        for index in range(1, x.size - 1):
            left = slopes[index - 1]
            right = slopes[index]
            if left == 0.0 or right == 0.0 or np.sign(left) != np.sign(right):
                derivatives[index] = 0.0
            else:
                weight_1 = 2.0 * h[index] + h[index - 1]
                weight_2 = h[index] + 2.0 * h[index - 1]
                derivatives[index] = (weight_1 + weight_2) / (
                    weight_1 / left + weight_2 / right
                )

        def endpoint_derivative(h0: float, h1: float, d0: float, d1: float) -> float:
            derivative = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
            if np.sign(derivative) != np.sign(d0):
                return 0.0
            if np.sign(d0) != np.sign(d1) and abs(derivative) > 3.0 * abs(d0):
                return 3.0 * d0
            return derivative

        derivatives[0] = endpoint_derivative(h[0], h[1], slopes[0], slopes[1])
        derivatives[-1] = endpoint_derivative(
            h[-1], h[-2], slopes[-1], slopes[-2]
        )

    interval = np.searchsorted(x, x_new, side="right") - 1
    interval = np.clip(interval, 0, x.size - 2)
    local_h = x[interval + 1] - x[interval]
    t = (x_new - x[interval]) / local_h

    h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
    h10 = t**3 - 2.0 * t**2 + t
    h01 = -2.0 * t**3 + 3.0 * t**2
    h11 = t**3 - t**2
    return (
        h00 * y[interval]
        + h10 * local_h * derivatives[interval]
        + h01 * y[interval + 1]
        + h11 * local_h * derivatives[interval + 1]
    )



def natural_cubic_interpolate(
    x: np.ndarray,
    y: np.ndarray,
    x_new: np.ndarray,
) -> np.ndarray:
    """Natural cubic-spline interpolation with continuous second derivatives.

    The spline passes exactly through every supplied snapshot while providing a
    visually smoother C2-continuous curve than piecewise shape-preserving cubic
    interpolation.  It is implemented locally to avoid a SciPy dependency.
    """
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
            + (right_weight**3 - right_weight)
            * second_derivatives[interval + 1]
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


def _plot_projection_panels(data: dict, tables: dict[str, pd.DataFrame]) -> plt.Figure:
    """Draw a smooth Fig. 1a-style projection plot with period range bands."""
    fig = plt.figure(figsize=(13.8, 6.8), facecolor="white")
    grid = fig.add_gridspec(
        nrows=1,
        ncols=2,
        # Make panel a more compact and give panel b enough room for 7 + 7 boxes.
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
    # A dense grid makes every pathway line visually smooth while retaining the
    # exact original snapshots for the markers drawn below.
    x_smooth = smooth_grid(x_snapshots, samples_per_interval=160)

    # Interpolate every scenario separately, then calculate the envelope from
    # those smooth trajectories.  This prevents independently interpolated
    # upper/lower bounds from crossing one another.
    smooth_pathways: dict[str, np.ndarray] = {}
    snapshot_pathways: dict[str, np.ndarray] = {}
    for scenario in SCENARIOS:
        snapshot_values = np.r_[
            0.0,
            [data["delta"][scenario][year] for year in YEARS],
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

    # Highlight the two summary periods directly in panel a.  The very light
    # background bands sit behind the pathway envelope and curves.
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

    # Draw all smooth curves first.  The exact original snapshot values are
    # plotted afterwards so the observations remain visibly on top of the lines.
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

        # The 2023 point is a common baseline for all pathways.  Draw it once
        # with the central black pathway; all scenario-specific future points
        # are drawn at their original years and values.
        marker_x = x_snapshots if is_central else years
        marker_y = (
            snapshot_pathways[scenario]
            if is_central
            else snapshot_pathways[scenario][1:]
        )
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
    y_min = float(np.floor((all_values.min() - 0.0025) / 0.005) * 0.005)
    y_max = float(np.ceil((all_values.max() + 0.0025) / 0.005) * 0.005)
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
    ax.yaxis.set_major_locator(MultipleLocator(0.005))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_xlabel("Scenario snapshot year")
    ax.set_ylabel(r"Global area-weighted $\Delta AOD_{550}$ anomaly (unitless)")
    ax.set_title(
        "Global AOD anomalies relative to the 2023 M baseline",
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

    # Keep the reference-like black central line, green spread, and restrained
    # pathway colors, but show every pathway in a compact multi-row legend.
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
    # This follows the right-hand style of the reference figure: each pathway is
    # represented by a light rectangle for the full range, a darker rectangle for
    # the middle 50% range, and a black dot for the period mean.  These are not
    # boxplot artists; the rectangles are intentionally clean statistical bands.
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
                [data["delta"][scenario][year] for year in period_years],
                dtype=float,
            )
            minimum = float(values.min())
            maximum = float(values.max())
            q25, q75 = np.percentile(values, [25, 75])
            mean_value = float(values.mean())
            color = SCENARIO_COLORS[scenario]

            # Full min–max range: pale, broad rectangle.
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
            # Interquartile range: darker rectangle nested inside the full range.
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
            # Reference-style mean point.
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

    # A clear divider creates two visual blocks, matching the reference layout.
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
    ax_summary.yaxis.set_major_locator(MultipleLocator(0.005))
    ax_summary.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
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

    fig.suptitle(
        "CMIP7 future AOD projection and pathway spread",
        fontsize=13.5,
        fontweight="bold",
        x=0.075,
        ha="left",
    )


    return fig

def separated_label_positions(
    anchors: dict[str, float], low: float, high: float, min_gap: float
) -> dict[str, float]:
    """Keep endpoint labels ordered and separated without crossing leaders."""
    ordered = sorted(anchors, key=anchors.get)
    if not ordered:
        return {}
    if high <= low or min_gap <= 0 or min_gap * (len(ordered) - 1) > high - low:
        raise ValueError("The available label range cannot accommodate all labels.")
    positions = np.clip([anchors[scenario] for scenario in ordered], low, high)
    for index in range(1, len(positions)):
        positions[index] = max(positions[index], positions[index - 1] + min_gap)
    if positions[-1] > high:
        positions -= positions[-1] - high
    for index in range(len(positions) - 2, -1, -1):
        positions[index] = min(positions[index], positions[index + 1] - min_gap)
    if positions[0] < low:
        positions += low - positions[0]
    return dict(zip(ordered, positions.tolist()))


def component_y_limits(data: dict) -> tuple[float, float]:
    """Rescale each component, retaining every smooth-curve extremum."""
    x = np.r_[BASE_YEAR, YEARS].astype(float)
    x_smooth = smooth_grid(x, samples_per_interval=160)
    curves = [
        natural_cubic_interpolate(
            x, np.r_[0.0, [data["delta"][scenario][year] for year in YEARS]], x_smooth
        )
        for scenario in SCENARIOS
    ]
    values = np.concatenate(curves)
    low, high = float(values.min()), float(values.max())
    span = max(high - low, 1e-12)
    # Extra space above the curves accommodates the existing Fig. 4 legend;
    # space below separates the period labels from the lowest scenario.
    return low - 0.13 * span, high + 0.30 * span


def _plot_component_figure(data: dict, tables: dict[str, pd.DataFrame]) -> plt.Figure:
    """Retain Fig. 4 visual logic, with component-specific axes / mean labels."""
    figure = _plot_projection_panels(data, tables)
    figure.set_size_inches(*COMPONENT_LAYOUT["figure_size"])
    ax, ax_summary = figure.axes
    ax.set_position(COMPONENT_LAYOUT["trajectory_bounds"])
    ax_summary.set_position(COMPONENT_LAYOUT["summary_bounds"])
    ax.set_xlim(*COMPONENT_LAYOUT["x_limits"])
    y_low, y_high = component_y_limits(data)
    ax.set_ylim(y_low, y_high)

    # The reference has fixed 0.005 AOD ticks / margins suited only to total
    # AOD. Adaptive ticks are essential for the much smaller BC diagnostic.
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * VALUE_SCALE:g}"))
    ax.set_ylabel(r"Global area-weighted $\Delta$AOD$_{550}$ ($\times 10^{-3}$)", labelpad=11)
    ax.set_title(
        f"{data['component_label']} anomalies relative to M_2023",
        loc="left", fontweight="bold", pad=9,
    )
    # Shared y axes also apply the adaptive scale to the period summary panel.
    figure.suptitle(
        f"CMIP7 {data['component_label']} AOD projection and pathway spread",
        fontsize=14, fontweight="bold", x=0.075, ha="left", y=0.965,
    )

    span = y_high - y_low
    anchors = {scenario: data["delta"][scenario][YEARS[-1]] for scenario in SCENARIOS}
    positions = separated_label_positions(
        anchors, y_low + 0.13 * span, y_high - 0.18 * span,
        COMPONENT_LAYOUT["label_gap_fraction"] * span,
    )
    means = tables["pathway_means"].set_index("scenario").mean_delta_aod_550
    for scenario in SCENARIOS:
        color = SCENARIO_COLORS[scenario]
        mean = float(means.loc[scenario]) * VALUE_SCALE
        annotation = ax.annotate(
            f"{SCENARIO_LABELS[scenario]}: {mean:+.3f}",
            xy=(YEARS[-1], anchors[scenario]),
            xytext=(COMPONENT_LAYOUT["mean_label_x"], positions[scenario]),
            textcoords="data", ha="left", va="center",
            color=color, fontsize=COMPONENT_LAYOUT["label_fontsize"],
            fontweight="bold" if scenario == "m" else "semibold",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.9, "shrinkA": 2, "shrinkB": 3},
            zorder=12, annotation_clip=False,
        )
        annotation.set_gid(f"{data['component']}_{scenario}_pathway_mean")

    ax.text(
        2101.8, 0.962, "2030\u20132100 mean\n(\u00d710\u207b\u00b3)",
        transform=ax.get_xaxis_transform(), ha="left", va="top",
        fontsize=8.3, color="#555555", linespacing=1.3,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=12,
    )
    figure.text(
        0.075, 0.047,
        "Scenario \u2212 M_2023 before 12-month and cos(latitude)-weighted global means. "
        "Curve labels: equal-weight mean of eight 2030\u20132100 snapshots (2023 excluded).\n"
        "Shading: pathway min\u2013max, not a confidence interval. Smooth curves guide the eye; "
        "markers show the original snapshots. Nitrate = NI + AM.",
        fontsize=9.0, color="#555555", ha="left", va="bottom", linespacing=1.55,
    )
    return figure


def plot_figure(data: dict, tables: dict[str, pd.DataFrame]) -> plt.Figure:
    """Share the base plotter while preserving the total/component styles."""
    if data.get("component", "PM") == "PM":
        return _plot_projection_panels(data, tables)
    return _plot_component_figure(data, tables)


def output_stem(component: str) -> str:
    selected = validate_components((component,))[0]
    return f"fig4_{selected.lower()}_aod_projection_analogue"


def save_outputs(root: Path, data: dict, tables: dict[str, pd.DataFrame]) -> tuple[Path, Path]:
    """Save the component's PNG, PDF, and all diagnostic CSVs to fig1_global_linechart/<CODE>/."""
    component = validate_components((data.get("component", "PM"),))[0]
    output_dir = Path(root) / OUTPUT_DIRECTORY / component
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_stem(component)
    png_path, pdf_path = output_dir / f"{stem}.png", output_dir / f"{stem}.pdf"
    figure = plot_figure(data, tables)
    try:
        figure.savefig(png_path, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
        figure.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(figure)
    for name, table in tables.items():
        table.to_csv(output_dir / f"fig4_{component.lower()}_{name}.csv", index=False, float_format="%.12g")
    return png_path, pdf_path


def main(
    project_root: str | Path | None = None,
    components: Sequence[str] = tuple(COMPONENTS),
) -> dict:
    """Generate total AOD and selected component figures from one data pass."""
    root = find_project_root(project_root or Path(__file__).resolve().parent)
    component_data = load_component_data(root, components, verbose=True)
    tables_by_component = {}
    paths = {}
    for component, data in component_data.items():
        tables = make_tables(data)
        tables_by_component[component] = tables
        png_path, pdf_path = save_outputs(PROJECT_ROOT, data, tables)
        output_dir = png_path.parent
        paths[component] = {
            "png": png_path,
            "pdf": pdf_path,
            "tables": {
                name: output_dir / f"fig4_{component.lower()}_{name}.csv" for name in tables
            },
        }
        print(f"Saved {data['component_label']}: {png_path}", flush=True)

    print(f"\nProject root: {root}")
    print("2030--2100 pathway means (x 10^-3 AOD):")
    means = pd.concat([tables["pathway_means"] for tables in tables_by_component.values()])
    matrix = means.pivot(index="scenario_label", columns="component", values="mean_delta_aod_550_x1e3")
    matrix = matrix.reindex(index=[SCENARIO_LABELS[scenario] for scenario in SCENARIOS], columns=list(component_data))
    print(matrix.to_string(float_format=lambda value: f"{value:+.3f}"))
    return {"root": root, "components": component_data, "tables": tables_by_component, "paths": paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, help="Project directory or data_aod directory")
    parser.add_argument(
        "--components", type=str.upper, nargs="+", choices=tuple(COMPONENTS),
        default=tuple(COMPONENTS), help="Components to generate (default: PM OA BC NI SU; NI = NI + AM)",
    )
    args = parser.parse_args()
    main(args.project_root, args.components)
