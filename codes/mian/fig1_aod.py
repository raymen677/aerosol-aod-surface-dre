"""Figure 1. Global AOD trajectories, period summaries and component heatmaps.

Annual AOD uses equal monthly weights and cos(latitude) spatial weights.
NI includes ammonium. PM uses the total diagnostic.

Run from the archive root with python codes/mian/fig1_aod.py
Default output stem is figures/main/fig1_aod.
"""

from __future__ import annotations

# Resolve all inputs and outputs relative to this archive, from any directory.
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "_shared"))
from archive_runtime import ROOT as ARCHIVE_ROOT, DATA, FIGURES, export_dpi

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]


import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image
from matplotlib.ticker import MaxNLocator, MultipleLocator, ScalarFormatter
import numpy as np
import pandas as pd

import aod_projection as projection_source
from spatial_map_style import BIAS_CMAP as DIFFERENCE_CMAP, style_colorbar


# ---------------------------- output and typography ----------------------------
# Change all overall-figure font sizes here.  Individual plotting functions use
# these values rather than embedding separate font-size literals.
OUTPUT_DIRECTORY = Path(__file__).resolve().parent.name
OUTPUT_STEM = "fig1_aod"
# Keep the large working figure for screen inspection. At 170 mm wide,
# these working font sizes are approximately 8--9 pt for legibility.
# PNG is for viewing; PDF embeds fonts; TIFF has an explicit print size.
PNG_DPI = export_dpi(300)
# GRL recommends 6 pt final text. Keep a separate 170-mm reading version.
GRL_FINAL_FONT_PT = 6.0
GRL_TIFF_DPI = 600
GRL_TIFF_COLOR_MODE = "CMYK"
GRL_PRINT_WIDTH_MM = 170.0
GRL_MAX_HEIGHT_MM = 228.0
FONT_FAMILY = "Arial"
PANEL_TITLES = {
    "a": "Total AOD trajectories",
    "b": "Period summaries",
}
# Use the same 10^-3 display scale as the heatmaps, without rescaling data.
AOD_AXIS_EXPONENT = -3
FONT_SIZES = {
    "base": 27.0,
    "panel_title": 30.0,
    "axis_label": 28.0,
    "tick": 27.0,
    "legend": 27.0,
    "colorbar_label": 28.0,
    "colorbar_tick": 27.0,
    "annotation": 27.0,
    "period_label": 28.0,
}

# Keep all layout controls together. Equal row/column ratios make the four
# main plotting areas the same size; colorbars stay in the separate footer.
LAYOUT = {
    "figure_size": (22.0, 16.5),
    "outer_left": 0.085,
    "outer_right": 0.980,
    "outer_bottom": 0.155,
    "outer_top": 0.945,
    "outer_hspace": 0.23,
    "outer_wspace": 0.18,
    "row_height_ratios": (1.0, 1.0),
    "column_width_ratios": (1.0, 1.0),
    "panel_label_x": 0.0,
    "panel_label_y": 1.025,
    "trajectory_period_label_y": 0.010,
    "summary_period_label_y": 0.9,
    "trajectory_legend_anchor": (0.992, 0.992),
    "trajectory_legend_rows": 2,
    "panel_title_x": 0.54,
    "summary_legend_bounds": (0.025, 0.046, 0.56, 0.23),
    "colorbar_width_fraction": 0.92,
    "colorbar_height_inches": 0.22,
    "colorbar_gap_inches": 0.95,
}

# Match the original panel d's columns, scenario order, colours, and units.
# NI combines nitrate + ammonium at field level; PM is diagnosed separately.
HEATMAP_COMPONENTS = (
    ("OA", "OA"),
    ("BC", "BC"),
    ("NI", "NI"),
    ("SU", "SU"),
    ("PM", "Total AOD"),
)
HEATMAP_PERIODS = (
    ("near_term", "Near-term", projection_source.NEAR_TERM_YEARS, "c"),
    ("long_term", "Long-term", projection_source.LONG_TERM_YEARS, "d"),
)
VALUE_SCALE = projection_source.VALUE_SCALE

# Read the pathway legend left-to-right across the first row, then the second.
TRAJECTORY_LEGEND_SCENARIOS = ("h", "hl", "m", "ml", "l", "ln", "vl")

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [FONT_FAMILY, "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT_FAMILY,
        "mathtext.it": f"{FONT_FAMILY}:italic",
        "mathtext.bf": f"{FONT_FAMILY}:bold",
        "mathtext.bfit": f"{FONT_FAMILY}:bold:italic",
        "mathtext.sf": FONT_FAMILY,
        "font.size": FONT_SIZES["base"],
        "axes.titlesize": FONT_SIZES["panel_title"],
        "axes.labelsize": FONT_SIZES["axis_label"],
        "xtick.labelsize": FONT_SIZES["tick"],
        "ytick.labelsize": FONT_SIZES["tick"],
        "legend.fontsize": FONT_SIZES["legend"],
        "figure.titlesize": FONT_SIZES["panel_title"],
        "axes.linewidth": 2.3,
        "xtick.major.size": 6.0,
        "ytick.major.size": 6.0,
        "xtick.major.width": 2.3,
        "ytick.major.width": 2.3,
        "xtick.major.pad": 7.0,
        "ytick.major.pad": 7.0,
        "axes.edgecolor": "#333333",
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)



def add_panel_label(ax: plt.Axes, letter: str) -> None:
    """Add a lowercase panel identifier separately from its heading."""
    ax.text(
        LAYOUT["panel_label_x"],
        LAYOUT["panel_label_y"],
        f"({letter})",
        transform=ax.transAxes,
        fontsize=FONT_SIZES["panel_title"],
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


def add_period_label(
    ax: plt.Axes,
    x: float,
    label: str,
    *,
    y: float,
    va: str = "bottom",
    color: str = "#222222",
    fontweight: str = "normal",
    clip_on: bool = False,
) -> None:
    """Place a near-/long-term label at an axes-relative vertical position."""
    ax.text(
        x,
        y,
        label,
        transform=ax.get_xaxis_transform(),
        fontsize=FONT_SIZES["period_label"],
        color=color,
        fontweight=fontweight,
        ha="center",
        va=va,
        clip_on=clip_on,
        zorder=9,
    )


def add_panel_heading(ax: plt.Axes, heading: str, *, scientific: bool = False) -> None:
    """Align all four headings; put the a/b multiplier after the heading.

    The factor is part of the title rather than a separate offset annotation,
    so it remains attached when the figure is resized or exported.
    """
    if scientific:
        heading += rf" ($\times 10^{{{AOD_AXIS_EXPONENT}}}$)"
    title = ax.set_title(
        heading,
        x=LAYOUT["panel_title_x"],
        y=LAYOUT["panel_label_y"],
        pad=0,
        fontsize=FONT_SIZES["period_label"],
        fontweight="bold",
        color="#202020",
        ha="center",
        va="bottom",
    )
    title.set_gid("panel_heading")


def use_aod_scientific_ticks(ax: plt.Axes) -> None:
    """Keep AOD data unchanged; display the factor in the panel heading.

    A tick of -30 denotes -30 x 10^-3 = -0.030. Both shared-y panels use
    the same fixed exponent. Hide the default top-left offset text; no
    multiplier is drawn below the x-axis anymore.
    """
    formatter = ScalarFormatter(useMathText=True, useOffset=False)
    formatter.set_scientific(True)
    formatter.set_powerlimits((AOD_AXIS_EXPONENT, AOD_AXIS_EXPONENT))
    ax.yaxis.set_major_locator(MultipleLocator(0.005))
    ax.yaxis.set_major_formatter(formatter)
    ax.yaxis.get_offset_text().set_visible(False)


def style_line_panel(ax: plt.Axes) -> None:
    """Use open frames and unobtrusive horizontal guides for a/b."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", visible=False)
    ax.grid(
        axis="y", color="#D8D8D8", linewidth=2.3,
        linestyle="-", alpha=0.30,
    )
    ax.set_axisbelow(True)


def draw_projection_trajectory_panel(
    fig: plt.Figure,
    spec,
    data: dict,
) -> tuple[plt.Axes, tuple[float, float]]:
    """Draw panel a from the Figure 9 total-AOD trajectory panel."""
    ax = fig.add_subplot(spec)
    years = np.asarray(projection_source.YEARS, dtype=float)
    x_snapshots = np.r_[projection_source.BASE_YEAR, years]
    x_smooth = projection_source.smooth_grid(x_snapshots, samples_per_interval=160)

    smooth_pathways: dict[str, np.ndarray] = {}
    snapshot_pathways: dict[str, np.ndarray] = {}
    for scenario in projection_source.SCENARIOS:
        snapshot_values = np.r_[
            0.0,
            [data["delta"][scenario][year] for year in projection_source.YEARS],
        ].astype(float)
        snapshot_pathways[scenario] = snapshot_values
        smooth_pathways[scenario] = projection_source.natural_cubic_interpolate(
            x_snapshots,
            snapshot_values,
            x_smooth,
        )

    smooth_matrix = np.vstack(
        [smooth_pathways[scenario] for scenario in projection_source.SCENARIOS]
    )
    envelope_min = smooth_matrix.min(axis=0)
    envelope_max = smooth_matrix.max(axis=0)
    envelope_color = "#C9D99F"

    ax.axvspan(
        projection_source.NEAR_TERM_YEARS[0],
        projection_source.NEAR_TERM_YEARS[-1],
        facecolor="#DCE7EE",
        alpha=0.42,
        edgecolor="none",
        zorder=0,
    )
    ax.axvspan(
        projection_source.LONG_TERM_YEARS[0],
        projection_source.LONG_TERM_YEARS[-1],
        facecolor="#EFE7DA",
        alpha=0.44,
        edgecolor="none",
        zorder=0,
    )
    for boundary in (
        projection_source.NEAR_TERM_YEARS[0],
        projection_source.NEAR_TERM_YEARS[-1],
        projection_source.LONG_TERM_YEARS[0],
        projection_source.LONG_TERM_YEARS[-1],
    ):
        ax.axvline(
            boundary,
            color="#B8B8B8",
            linewidth=2.3,
            alpha=0.50,
            zorder=0.5,
        )

    ax.fill_between(
        x_smooth,
        envelope_min,
        envelope_max,
        color=envelope_color,
        alpha=0.62,
        linewidth=0,
        zorder=1,
    )

    for scenario in projection_source.SCENARIOS:
        is_central = scenario == "m"
        color = projection_source.SCENARIO_COLORS[scenario]
        ax.plot(
            x_smooth,
            smooth_pathways[scenario],
            color=color,
            linewidth=3.6 if is_central else 2.8,
            alpha=1.0 if is_central else 0.94,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=5 if is_central else 3,
        )
        marker_x = x_snapshots if is_central else years
        marker_y = (
            snapshot_pathways[scenario]
            if is_central
            else snapshot_pathways[scenario][1:]
        )
        ax.scatter(
            marker_x,
            marker_y,
            s=100 if is_central else 80,
            marker="o" if is_central else projection_source.SCENARIO_MARKERS[scenario],
            facecolor=color,
            edgecolor="white",
            linewidth=2.3,
            zorder=7 if is_central else 6,
        )

    ax.axhline(
        0.0,
        color="#666666",
        linewidth=2.3,
        linestyle=(0, (3, 2)),
        zorder=2,
    )
    ax.axvline(
        projection_source.BASE_YEAR,
        color="#8A8A8A",
        linewidth=2.3,
        linestyle=(0, (2, 2)),
        zorder=2,
    )

    all_values = np.r_[envelope_min, envelope_max, 0.0]
    y_min = float(np.floor((all_values.min() - 0.0025) / 0.005) * 0.005)
    y_max = float(np.ceil((all_values.max() + 0.0025) / 0.005) * 0.005)
    ax.set_xlim(2021, 2102)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([projection_source.BASE_YEAR, *projection_source.YEARS])
    # 2023 and 2030 are only seven years apart: move the first label to the
    # left of its tick so the larger, horizontal year labels do not overlap.
    ax.get_xticklabels()[0].set_ha("right")
    use_aod_scientific_ticks(ax)
    ax.set_ylabel(
        "Global area-weighted\n" + r"$\Delta\mathrm{AOD}_{550}$ (unitless)",
        labelpad=10,
    )
    add_panel_label(ax, "a")
    add_panel_heading(ax, PANEL_TITLES["a"], scientific=True)
    # Keep the period names inside their corresponding shaded windows.
    add_period_label(
        ax,
        float(np.mean(projection_source.NEAR_TERM_YEARS)),
        "Near-term",
        y=LAYOUT["trajectory_period_label_y"],
        color="#486778",
        fontweight="bold",
        clip_on=True,
    )
    add_period_label(
        ax,
        float(np.mean(projection_source.LONG_TERM_YEARS)),
        "Long-term",
        y=LAYOUT["trajectory_period_label_y"],
        color="#746550",
        fontweight="bold",
        clip_on=True,
    )
    style_line_panel(ax)

    # Explain the envelope separately so the seven pathway entries can use
    # the requested order and the two-row upper-right legend.
    spread_legend = ax.legend(
        handles=[
            Patch(
                facecolor=envelope_color,
                edgecolor="none",
                alpha=0.62,
                label="max - min",
            )
        ],
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.008, 0.992),
        handlelength=1.0,
        handletextpad=0.25,
        borderaxespad=0.0,
        fontsize=FONT_SIZES["legend"],
    )
    ax.add_artist(spread_legend)

    rows = LAYOUT["trajectory_legend_rows"]
    columns = (len(TRAJECTORY_LEGEND_SCENARIOS) + rows - 1) // rows
    # Matplotlib fills legend columns first; transpose the handles so the
    # displayed rows are H, HL, M, ML / L, LN, VL (two entries per column).
    legend_scenarios = [
        TRAJECTORY_LEGEND_SCENARIOS[row * columns + column]
        for column in range(columns)
        for row in range(rows)
        if row * columns + column < len(TRAJECTORY_LEGEND_SCENARIOS)
    ]
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=projection_source.SCENARIO_COLORS[scenario],
            linewidth=3.6 if scenario == "m" else 2.8,
            marker="o" if scenario == "m" else projection_source.SCENARIO_MARKERS[scenario],
            markerfacecolor=projection_source.SCENARIO_COLORS[scenario],
            markeredgecolor="white",
            markeredgewidth=2.3,
            markersize=10.0 if scenario == "m" else 9.0,
            label=projection_source.SCENARIO_LABELS[scenario],
        )
        for scenario in legend_scenarios
    ]
    ax.legend(
        handles=legend_handles,
        frameon=False,
        ncol=columns,
        loc="upper right",
        bbox_to_anchor=LAYOUT["trajectory_legend_anchor"],
        columnspacing=0.55,
        handlelength=1.25,
        handletextpad=0.35,
        borderaxespad=0.0,
        fontsize=FONT_SIZES["legend"],
    )
    return ax, (y_min, y_max)


def draw_summary_graphical_legend(ax: plt.Axes) -> plt.Axes:
    """Illustrate the actual full range, IQR, and mean with leader labels.

    Like the reference, use a horizontal interval band with a darker centre
    and a black mean dot. The data bands are min--max and 25th--75th
    percentiles, not the reference image's 1st--99th/5th--95th intervals.
    """
    legend_ax = ax.inset_axes(LAYOUT["summary_legend_bounds"], zorder=10)
    legend_ax.set_gid("summary_graphical_legend")
    legend_ax.set_xlim(0.0, 1.0)
    legend_ax.set_ylim(0.0, 1.0)
    legend_ax.set_axis_off()
    legend_ax.add_patch(
        Rectangle(
            (0.10, 0.37), 0.80, 0.18,
            facecolor="#8A8A8A", edgecolor="none", alpha=0.24,
        )
    )
    legend_ax.add_patch(
        Rectangle(
            (0.30, 0.37), 0.40, 0.18,
            facecolor="#8A8A8A", edgecolor="none", alpha=0.56,
        )
    )
    legend_ax.scatter(
        0.48, 0.46,
        s=72, marker="o", facecolor="#111111", edgecolor="white",
        linewidth=2.3, zorder=3,
    )
    for label, point, text_position, vertical_alignment in (
        ("Mean", (0.48, 0.46), (0.40, 0.77), "bottom"),
        ("Full range", (0.87, 0.55), (0.84, 0.77), "bottom"),
        ("25\u201375%", (0.36, 0.37), (0.36, 0.21), "top"),
    ):
        legend_ax.annotate(
            label,
            xy=point,
            xytext=text_position,
            fontsize=FONT_SIZES["legend"],
            color="#222222",
            ha="center",
            va=vertical_alignment,
            arrowprops={"arrowstyle": "-", "color": "#333333", "linewidth": 2.3},
        )
    return legend_ax


def draw_projection_summary_panel(
    fig: plt.Figure,
    spec,
    data: dict,
    sharey: plt.Axes,
) -> plt.Axes:
    """Draw panel b from the Figure 9 near-/long-term summary panel."""
    ax = fig.add_subplot(spec, sharey=sharey)
    period_specs = (
        projection_source.NEAR_TERM_YEARS,
        projection_source.LONG_TERM_YEARS,
    )
    period_centers = np.array([0.0, 1.35])
    scenario_offsets = np.linspace(-0.45, 0.45, len(projection_source.SCENARIOS))
    band_width = 0.105
    all_positions: list[float] = []
    all_labels: list[str] = []

    for center, period_years in zip(period_centers, period_specs):
        positions = center + scenario_offsets
        for position, scenario in zip(positions, projection_source.SCENARIOS):
            values = np.array(
                [data["delta"][scenario][year] for year in period_years],
                dtype=float,
            )
            minimum = float(values.min())
            maximum = float(values.max())
            q25, q75 = np.percentile(values, [25, 75])
            mean_value = float(values.mean())
            color = projection_source.SCENARIO_COLORS[scenario]

            ax.add_patch(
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
            ax.add_patch(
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
            ax.scatter(
                position,
                mean_value,
                s=65,
                marker="o",
                facecolor="#111111",
                edgecolor="white",
                linewidth=2.3,
                zorder=7,
            )

        all_positions.extend(positions.tolist())
        all_labels.extend(
            projection_source.SCENARIO_LABELS[scenario]
            for scenario in projection_source.SCENARIOS
        )

    ax.axvline(0.675, color="#BDBDBD", linewidth=2.3, zorder=1)
    ax.axhline(
        0.0,
        color="#666666",
        linewidth=2.3,
        linestyle=(0, (3, 2)),
        zorder=2,
    )
    ax.set_xlim(-0.62, 1.97)
    ax.set_xticks(all_positions, all_labels)
    ax.tick_params(axis="x", labelsize=FONT_SIZES["tick"], pad=3)
    add_panel_label(ax, "b")
    add_panel_heading(ax, PANEL_TITLES["b"], scientific=True)
    # Put the two period names above their corresponding summary groups.
    add_period_label(
        ax,
        period_centers[0],
        "Near-term",
        y=LAYOUT["summary_period_label_y"],
        fontweight="bold",
    )
    add_period_label(
        ax,
        period_centers[1],
        "Long-term",
        y=LAYOUT["summary_period_label_y"],
        fontweight="bold",
    )
    style_line_panel(ax)
    ax.yaxis.tick_left()
    ax.tick_params(axis="y", labelleft=True, labelright=False)
    # tick_left/tick_params can re-enable Matplotlib's default offset text.
    # Apply the scientific formatter afterwards to hide that top-left text.
    use_aod_scientific_ticks(ax)

    draw_summary_graphical_legend(ax)
    return ax


def make_component_period_tables(
    component_data: dict,
    years: tuple[int, ...],
) -> dict:
    """Average only the selected period's area-weighted annual anomalies.

    The source loader subtracts M_2023, averages the twelve months equally,
    and computes the global mean using cos(latitude). Here the three decadal snapshots receive equal time weights.
    NI + AM is combined before those means; PM is never a component sum.
    """
    if not years or len(set(years)) != len(years):
        raise ValueError("Select nonempty, unique snapshot years.")
    unsupported = sorted(set(years) - set(projection_source.YEARS))
    if unsupported:
        raise ValueError(f"Unsupported snapshot years: {unsupported}")

    values = np.array(
        [
            [
                np.mean([component_data[code]["delta"][scenario][year] for year in years])
                for code, _ in HEATMAP_COMPONENTS
            ]
            for scenario in projection_source.SCENARIOS
        ],
        dtype=float,
    )
    if not np.isfinite(values).all():
        raise ValueError("Period heatmap contains missing or nonfinite means.")
    matrix = pd.DataFrame(
        values,
        index=pd.Index(projection_source.SCENARIOS, name="scenario"),
        columns=pd.Index([code for code, _ in HEATMAP_COMPONENTS], name="component"),
    )
    return {"matrix": matrix, "years": tuple(sorted(years))}


def draw_component_heatmap_panel(
    fig: plt.Figure,
    spec,
    tables: dict,
    *,
    letter: str,
    period_label: str,
    norm: TwoSlopeNorm,
) -> tuple[plt.Axes, mpl.cm.ScalarMappable]:
    """Draw one period's time-/area-weighted means in the original d style."""
    values = tables["matrix"].to_numpy(dtype=float) * VALUE_SCALE
    ax = fig.add_subplot(spec)
    image = ax.imshow(
        values,
        cmap=DIFFERENCE_CMAP,
        norm=norm,
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_xticks(
        np.arange(len(HEATMAP_COMPONENTS)),
        [item[1] for item in HEATMAP_COMPONENTS],
    )
    ax.set_yticks(
        np.arange(len(projection_source.SCENARIOS)),
        [projection_source.SCENARIO_LABELS[scenario] for scenario in projection_source.SCENARIOS],
    )
    ax.tick_params(axis="both", which="major", length=0, pad=6, labelsize=FONT_SIZES["tick"])
    ax.set_xticks(np.arange(-0.5, values.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, values.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.3)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(len(HEATMAP_COMPONENTS) - 1.5, color="#707070", linewidth=2.3)

    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            rgba = DIFFERENCE_CMAP(norm(value))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            label = "0.00" if abs(value) < 0.005 else f"{value:+.2f}".replace("-","−")
            ax.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                color="white" if luminance < 0.52 else "#202020",
                fontsize=FONT_SIZES["annotation"],
                fontweight="bold" if column == values.shape[1] - 1 else "normal",
            )
    years = tables["years"]
    add_panel_heading(ax, f"{period_label} ({years[0]}\u2013{years[-1]})")
    add_panel_label(ax, letter)
    return ax, image


def plot_overall(
    projection_data: dict,
    component_tables: dict,
) -> plt.Figure:
    """Arrange panels a--d in an equal-width, equal-height two-by-two grid."""
    fig = plt.figure(figsize=LAYOUT["figure_size"], facecolor="white")
    outer = fig.add_gridspec(
        nrows=2,
        ncols=2,
        height_ratios=LAYOUT["row_height_ratios"],
        width_ratios=LAYOUT["column_width_ratios"],
        left=LAYOUT["outer_left"],
        right=LAYOUT["outer_right"],
        bottom=LAYOUT["outer_bottom"],
        top=LAYOUT["outer_top"],
        hspace=LAYOUT["outer_hspace"],
        wspace=LAYOUT["outer_wspace"],
    )

    trajectory_ax, _ = draw_projection_trajectory_panel(fig, outer[0, 0], projection_data)
    draw_projection_summary_panel(
        fig, outer[0, 1], projection_data, sharey=trajectory_ax
    )

    # One scale across both periods: equal values must have equal colours.
    limit = max(
        max(
            float(np.max(np.abs(component_tables[key]["matrix"].to_numpy(dtype=float))))
            * VALUE_SCALE
            for key, _, _, _ in HEATMAP_PERIODS
        ),
        1.0e-9,
    )
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    heatmap_panels = []
    for column, (key, label, _, letter) in enumerate(HEATMAP_PERIODS):
        ax, image = draw_component_heatmap_panel(
            fig,
            outer[1, column],
            component_tables[key],
            letter=letter,
            period_label=label,
            norm=norm,
        )
        heatmap_panels.append((ax, image))

    # Match the two horizontal colorbar positions below the component labels.
    figure_height = fig.get_figheight()
    colorbar_height = LAYOUT["colorbar_height_inches"] / figure_height
    colorbar_top = heatmap_panels[0][0].get_position().y0 - LAYOUT["colorbar_gap_inches"] / figure_height
    for ax, image in heatmap_panels:
        position = ax.get_position()
        width = position.width * LAYOUT["colorbar_width_fraction"]
        cax = fig.add_axes(
            [position.x0 + (position.width - width) / 2.0,
             colorbar_top - colorbar_height, width, colorbar_height]
        )
        colorbar = fig.colorbar(image, cax=cax, orientation="horizontal")
        colorbar.set_label(
            r"Mean $\Delta$AOD$_{550}$ ($\times 10^{-3}$)",
            fontsize=FONT_SIZES["colorbar_label"],
            labelpad=10,
        )
        style_colorbar(colorbar)
        colorbar.ax.tick_params(
            labelsize=FONT_SIZES["colorbar_tick"], pad=6, length=5, width=2.3,
        )
        colorbar.outline.set_linewidth(2.3)
        colorbar.ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    return fig


def save_print_tiff(
    fig: plt.Figure,
    path: Path,
    *,
    width_mm: float,
    export_width: float,
    export_height: float,
    pad_inches: float,
) -> None:
    """Render the original artwork directly at its 600-dpi print size."""
    from io import BytesIO

    if not 50.0 <= width_mm <= 170.0:
        raise ValueError("Select a GRL print width between 50 and 170 mm.")
    if width_mm * export_height / export_width > GRL_MAX_HEIGHT_MM:
        raise ValueError("GRL figure height must not exceed 228 mm.")
    target_width_px = round(width_mm / 25.4 * GRL_TIFF_DPI)
    render_dpi = target_width_px / export_width
    with BytesIO() as stream:
        fig.savefig(
            stream,
            format="png",
            dpi=render_dpi,
            bbox_inches="tight",
            pad_inches=pad_inches,
            facecolor="white",
            edgecolor="white",
        )
        stream.seek(0)
        with Image.open(stream) as image:
            rgb_image = image.convert("RGB")
            # Tight-crop rounding can differ by one pixel. Correct only that
            # rounding, not an upscale of a lower-resolution preview.
            if rgb_image.width != target_width_px:
                target_height_px = round(
                    rgb_image.height * target_width_px / rgb_image.width
                )
                resized_image = rgb_image.resize(
                    (target_width_px, target_height_px), Image.Resampling.LANCZOS,
                )
                rgb_image.close()
                rgb_image = resized_image
            try:
                with rgb_image.convert(GRL_TIFF_COLOR_MODE) as print_image:
                    print_image.save(
                        path,
                        format="TIFF",
                        compression="tiff_lzw",
                        dpi=(GRL_TIFF_DPI, GRL_TIFF_DPI),
                    )
            finally:
                rgb_image.close()


def save_outputs(
    fig: plt.Figure,
    root: Path,
    *,
    save_pdf: bool = True,
    save_tiff: bool = False,
) -> dict[str, Path | None]:
    """Save viewing PNG/PDF plus GRL 6-pt and larger 170-mm print TIFFs.

    The 6-pt print width is computed from the tight bounding box and the
    working font size. The PDF is scalable: use that same width for GRL
    typesetting or 170 mm for a larger reading version. TIFFs use device
    CMYK; PNG/PDF retain the RGB colours. All four panels stay in one file.
    """
    output_dir = FIGURES / "main"
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{OUTPUT_STEM}.png"
    pdf_path = output_dir / f"{OUTPUT_STEM}.pdf" if save_pdf else None
    tiff_path = output_dir / f"{OUTPUT_STEM}_GRL.tif" if save_tiff else None
    reading_tiff_path = output_dir / f"{OUTPUT_STEM}_170mm.tif" if save_tiff else None
    pad_inches = 0.1

    fig.savefig(
        png_path,
        dpi=PNG_DPI,
        bbox_inches="tight",
        pad_inches=pad_inches,
        facecolor="white",
        edgecolor="white",
    )
    if pdf_path is not None:
        fig.savefig(
            pdf_path,
            bbox_inches="tight",
            pad_inches=pad_inches,
            facecolor="white",
            edgecolor="white",
        )
    if tiff_path is not None:
        fig.canvas.draw()
        tight_bbox = fig.get_tightbbox(fig.canvas.get_renderer())
        export_width = tight_bbox.width + 2 * pad_inches
        export_height = tight_bbox.height + 2 * pad_inches
        # At this width, 27-pt working tick/legend/cell text becomes 6 pt.
        # Slightly larger headings retain their intended hierarchy.
        grl_width_mm = (
            export_width * 25.4 * GRL_FINAL_FONT_PT / FONT_SIZES["base"]
        )
        print(f"GRL print width: {grl_width_mm:.2f} mm "
              f"(body text {GRL_FINAL_FONT_PT:g} pt)")
        for path, width_mm in (
            (tiff_path, grl_width_mm),
            (reading_tiff_path, GRL_PRINT_WIDTH_MM),
        ):
            save_print_tiff(
                fig,
                path,
                width_mm=width_mm,
                export_width=export_width,
                export_height=export_height,
                pad_inches=pad_inches,
            )
    return {
        "png": png_path, "pdf": pdf_path,
        "tiff": tiff_path, "tiff_reading": reading_tiff_path,
    }


def main(
    project_root: str | Path | None = None,
    *,
    save_pdf: bool = True,
    save_tiff: bool = False,
    show: bool = False,
) -> dict:
    """Load all components once and save PNG/PDF plus both print-sized TIFFs."""
    start = Path(project_root or DATA / "data_aod").expanduser().resolve()
    root = projection_source.find_project_root(start)
    output_root = PROJECT_ROOT

    # The default PM loader uses exactly this same code path. Loading all five
    # displayed diagnostics together leaves panels a/b unchanged and avoids
    # reopening every NetCDF file for the two heatmap periods.
    component_data = projection_source.load_component_data(
        root,
        tuple(code for code, _ in HEATMAP_COMPONENTS),
        verbose=True,
    )
    projection_data = component_data["PM"]
    component_tables = {
        key: make_component_period_tables(component_data, years)
        for key, _, years, _ in HEATMAP_PERIODS
    }

    figure = plot_overall(projection_data, component_tables)
    table_dir = FIGURES / "main" / "derived" / "fig1_aod"
    table_dir.mkdir(parents=True, exist_ok=True)
    for component, values in component_data.items():
        for key, table in projection_source.make_tables(values).items():
            table.to_csv(table_dir / f"{component}_{key}.csv", index=False)
    for period, tables in component_tables.items():
        for key, table in tables.items():
            if isinstance(table, pd.DataFrame):
                table.to_csv(table_dir / f"{period}_{key}.csv")
    paths = save_outputs(
        figure, output_root, save_pdf=save_pdf, save_tiff=save_tiff,
    )

    print(f"Data root: {root}")
    print(f"Saved: {paths['png']}")
    if paths["pdf"] is not None:
        print(f"Saved: {paths['pdf']}")
    if paths["tiff"] is not None:
        print(f"Saved: {paths['tiff']}")
        print(f"Saved: {paths['tiff_reading']}")

    if show:
        plt.show()
    else:
        plt.close(figure)

    return {
        "root": root,
        "figure": figure,
        "projection_data": projection_data,
        "component_data": component_data,
        "component_tables": component_tables,
        "paths": paths,
    }


if __name__ == "__main__":
    main(save_tiff=False)
