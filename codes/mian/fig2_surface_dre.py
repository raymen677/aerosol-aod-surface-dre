"""Figure 2. Surface SW and LW DRE component heatmaps for near and long terms.

Monthly differences use cos(latitude) spatial weights and equal monthly weights (1/12 each).
NI includes ammonium. PM uses the total diagnostic.
Use --font-scale, --width-mm, --height-mm and --dpi to adjust the output.

Run from the archive root with python codes/mian/fig2_surface_dre.py
Default output stem is figures/main/fig2_surface_dre.
"""

from __future__ import annotations

# Resolve all inputs and outputs relative to this archive, from any directory.
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "_shared"))
from archive_runtime import ROOT as ARCHIVE_ROOT, DATA, FIGURES, export_dpi

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import QuadMesh
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd

import dre_heatmap as heatmap


OUTPUT_DIRECTORY = "fig0_global_overall"
OUTPUT_STEM = "fig2_surface_dre"
COLUMN_PERIODS = ("near_term", "long_term")
PERIOD_LABELS = {"near_term": "Near-term", "long_term": "Long-term"}
# Retain the current short labels and wrap the independent total diagnostic.
COMPONENT_LABELS = tuple(
    "Total\naerosol" if component == "PM" else component
    for component, _ in heatmap.DISPLAY_COMPONENTS
)
FIGURE_WIDTH_MM = 170.0
FIGURE_HEIGHT_MM = 148.0
FONT_SIZES = {
    "base": 9.5,
    "title": 10.5,
    "tick": 9.5,
    "annotation": 9.2,
    "colorbar": 9.2,
}
PUBLICATION_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT_SIZES["base"],
    "axes.unicode_minus": True,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
}


def _display_values(tables: dict[str, pd.DataFrame], band: str) -> np.ndarray:
    """Order the matrix and convert native W m-2 into the band's display units."""
    matrix = tables["matrix"].reindex(
        index=heatmap.SCENARIOS,
        columns=[component for component, _ in heatmap.DISPLAY_COMPONENTS],
    )
    values = matrix.to_numpy(dtype=float) * heatmap.BAND_SETTINGS[band]["value_scale"]
    if not np.isfinite(values).all():
        raise ValueError(f"{band} heatmap matrix contains missing or nonfinite values.")
    return values


def shared_color_limits(
    tables: dict[str, dict[str, dict[str, pd.DataFrame]]],
) -> dict[str, float]:
    """Retain the reference's symmetric scales, shared across both periods."""
    return {
        band: max(
            max(float(np.abs(_display_values(tables[period][band], band)).max())
                for period in COLUMN_PERIODS),
            1.0e-9,
        )
        for band in heatmap.BANDS
    }


def display_multiplier(band: str) -> str:
    """Derive the physical multiplier from value_scale, never from tick offsets."""
    scale = float(heatmap.BAND_SETTINGS[band]["value_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Display scale must be positive and finite.")
    if scale == 1.0:
        return ""
    exponent = -np.log10(scale)
    if np.isclose(exponent, round(exponent)):
        return rf" ($\times 10^{{{int(round(exponent))}}}$)"
    return rf" ($\times {1.0 / scale:g}$)"


def panel_title(period: str, band: str, letter: str) -> str:
    """Keep the title short enough for a double-column four-panel figure."""
    return f"({letter}) {PERIOD_LABELS[period]} {band}{display_multiplier(band)}"


def format_cell_value(value: float) -> str:
    """Use two decimals consistently and avoid signed, rounded-to-zero labels."""
    rounded = round(float(value), 2)
    return "0.00" if rounded == 0.0 else f"{rounded:+.2f}".replace("-", "\N{MINUS SIGN}")


def plot_panel(
    ax: plt.Axes,
    tables: dict[str, pd.DataFrame],
    band: str,
    title: str,
    color_limit: float,
    font_scale: float = 1.0,
    norm: TwoSlopeNorm | None = None,
) -> QuadMesh:
    """Draw vector cells and large labels; colour bars are managed per row."""
    values = _display_values(tables, band)
    required_limit = max(float(np.abs(values).max()), 1.0e-9)
    if not np.isfinite(color_limit) or color_limit < required_limit:
        raise ValueError("Colour limit must be finite and cover all heatmap values.")
    if not np.isfinite(font_scale) or font_scale <= 0:
        raise ValueError("Font scale must be positive and finite.")
    if norm is None:
        norm = TwoSlopeNorm(vmin=-color_limit, vcenter=0.0, vmax=color_limit)
    elif norm.vmin != -color_limit or norm.vmax != color_limit or norm.vcenter != 0:
        raise ValueError("Shared colour norm must match the specified zero-centred limit.")
    # Unlike imshow, the 35 coloured cells remain vector objects in the PDF.
    image = ax.pcolormesh(
        np.arange(values.shape[1] + 1) - 0.5,
        np.arange(values.shape[0] + 1) - 0.5,
        values,
        cmap=heatmap.DIFFERENCE_CMAP,
        norm=norm,
        shading="flat",
        edgecolors="white",
        linewidth=0.45,
        antialiased=False,
        rasterized=False,
    )
    ax.set_xlim(-0.5, values.shape[1] - 0.5)
    ax.set_ylim(values.shape[0] - 0.5, -0.5)
    ax.set_xticks(np.arange(len(COMPONENT_LABELS)), COMPONENT_LABELS)
    ax.set_yticks(
        np.arange(len(heatmap.SCENARIOS)),
        [heatmap.SCENARIO_LABELS[scenario] for scenario in heatmap.SCENARIOS],
    )
    ax.tick_params(
        axis="both", which="both", length=0, pad=3.5,
        labelsize=FONT_SIZES["tick"] * font_scale,
    )
    # Axis descriptors are already supplied in the caption; omit them here.
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axvline(len(COMPONENT_LABELS) - 1.5, color="#737373", linewidth=0.65)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            rgba = heatmap.DIFFERENCE_CMAP(norm(values[row, column]))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax.text(
                column, row, format_cell_value(values[row, column]),
                ha="center", va="center",
                color="white" if luminance < 0.52 else "#202020",
                fontsize=FONT_SIZES["annotation"] * font_scale,
                fontweight="bold" if column == len(COMPONENT_LABELS) - 1 else "normal",
            )
    ax.set_title(
        title, loc="left", pad=7.5,
        fontsize=FONT_SIZES["title"] * font_scale,
        fontweight="bold", color="#202020",
    )
    return image


def _validate_layout(width_mm: float, height_mm: float, font_scale: float) -> None:
    if not np.isfinite([width_mm, height_mm, font_scale]).all():
        raise ValueError("Figure dimensions and font scale must be finite.")
    if width_mm <= 0 or height_mm <= 0 or font_scale <= 0:
        raise ValueError("Figure dimensions and font scale must be positive.")


def plot_figure(
    tables: dict[str, dict[str, dict[str, pd.DataFrame]]],
    color_limits: dict[str, float] | None = None,
    width_mm: float = FIGURE_WIDTH_MM,
    height_mm: float = FIGURE_HEIGHT_MM,
    font_scale: float = 1.0,
) -> plt.Figure:
    """Use large panels at final publication size, with one colour bar per row."""
    _validate_layout(width_mm, height_mm, font_scale)
    limits = shared_color_limits(tables) if color_limits is None else color_limits
    # Scope styling to this figure; leave fig1/fig2's global styles unchanged.
    with mpl.rc_context(PUBLICATION_STYLE):
        figure = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), facecolor="white")
        grid = figure.add_gridspec(
            2, 3, width_ratios=(1.0, 1.0, 0.045),
            left=0.050, right=0.892, bottom=0.074, top=0.938,
            wspace=0.070, hspace=0.25,
        )
        for row, band in enumerate(heatmap.BANDS):
            norm = TwoSlopeNorm(vmin=-limits[band], vcenter=0.0, vmax=limits[band])
            image = None
            for column, period in enumerate(COLUMN_PERIODS):
                letter = chr(ord("a") + row * len(COLUMN_PERIODS) + column)
                ax = figure.add_subplot(grid[row, column])
                image = plot_panel(
                    ax, tables[period][band], band, panel_title(period, band, letter),
                    limits[band], font_scale, norm,
                )
                # The identical scenario rows are labelled once per band.
                ax.tick_params(axis="y", labelleft=(column == 0))
            cax = figure.add_subplot(grid[row, 2])
            colorbar = figure.colorbar(image, cax=cax)
            # The multiplier belongs to the two panel titles, not the colour bar.
            colorbar.set_label(
                r"Mean $\Delta$DRE (W m$^{-2}$)",
                labelpad=5.0, fontsize=FONT_SIZES["colorbar"] * font_scale,
            )
            locator = MaxNLocator(nbins=7, symmetric=True)
            ticks = locator.tick_values(-limits[band], limits[band])
            colorbar.set_ticks(ticks[np.abs(ticks) <= limits[band] * (1.0 + 1.0e-12)])
            colorbar.ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            colorbar.ax.yaxis.get_offset_text().set_visible(False)
            colorbar.ax.tick_params(
                labelsize=FONT_SIZES["colorbar"] * font_scale,
                length=2.5, width=0.6, pad=2.5,
            )
            colorbar.outline.set_linewidth(0.6)
            if colorbar.solids is not None:
                colorbar.solids.set_rasterized(False)
                # Avoid PDF-viewer hairline seams between adjacent colour strips.
                colorbar.solids.set_edgecolor("face")
        return figure


def save_outputs(
    root: Path,
    tables: dict[str, dict[str, dict[str, pd.DataFrame]]],
    color_limits: dict[str, float],
    dpi: int = heatmap.PNG_DPI,
    width_mm: float = FIGURE_WIDTH_MM,
    height_mm: float = FIGURE_HEIGHT_MM,
    font_scale: float = 1.0,
) -> dict[str, Path]:
    """Save fixed-size vector PDF and lossless PNG."""
    if dpi <= 0:
        raise ValueError("PNG dpi must be positive.")
    _validate_layout(width_mm, height_mm, font_scale)
    output_dir = FIGURES / "main"
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {suffix: output_dir / f"{OUTPUT_STEM}.{suffix}" for suffix in ("png", "pdf")}
    figure = plot_figure(tables, color_limits, width_mm, height_mm, font_scale)
    try:
        with mpl.rc_context(PUBLICATION_STYLE):
            # Do not use bbox_inches='tight': retain the exact publication size.
            figure.savefig(paths["png"], dpi=dpi, facecolor="white")
            figure.savefig(
                paths["pdf"], facecolor="white",
                metadata={
                    "Title": "Near- and long-term all-sky surface aerosol DRE changes",
                    "Subject": "SW and LW period-mean changes relative to M_2023",
                },
            )
    finally:
        plt.close(figure)
    return paths


def main(
    project_root: str | Path | None = None,
    dpi: int = heatmap.PNG_DPI,
    width_mm: float = FIGURE_WIDTH_MM,
    height_mm: float = FIGURE_HEIGHT_MM,
    font_scale: float = 1.0,
) -> dict:
    """Regenerate the publication figure without changing reference calculations."""
    if dpi <= 0:
        raise ValueError("PNG dpi must be positive.")
    _validate_layout(width_mm, height_mm, font_scale)
    years = tuple(sorted({
        year for period in COLUMN_PERIODS for year in heatmap.PERIODS[period]["years"]
    }))
    data = heatmap.load_data(project_root or DATA / "data_dre", years, heatmap.BANDS)
    period_data = {
        period: heatmap.select_period_data(data, heatmap.PERIODS[period]["years"], period)
        for period in COLUMN_PERIODS
    }
    tables = {period: heatmap.make_tables(subset) for period, subset in period_data.items()}
    color_limits = shared_color_limits(tables)
    table_dir = FIGURES / "main" / "derived" / "fig2_surface_dre"
    table_dir.mkdir(parents=True, exist_ok=True)
    data["snapshot"].to_csv(table_dir / "snapshot_means.csv", index=False)
    for period, band_tables in tables.items():
        for band, values in band_tables.items():
            for key, table in values.items():
                table.to_csv(table_dir / f"{period}_{band}_{key}.csv")
    paths = save_outputs(data["root"], tables, color_limits, dpi, width_mm, height_mm, font_scale)
    print(f"Figure size: {width_mm:g} x {height_mm:g} mm; PNG: {dpi} dpi")
    for path in paths.values():
        print(f"Saved: {path}")
    return {
        "data": data, "period_data": period_data, "tables": tables,
        "color_limits": color_limits, "paths": paths,
    }


def _run_cli() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--project-root", type=Path,
        help="Project directory containing data_dre/, or data_dre itself",
    )
    parser.add_argument(
        "--dpi", type=int, default=heatmap.PNG_DPI,
        help=f"PNG resolution (default: {heatmap.PNG_DPI})",
    )
    parser.add_argument(
        "--width-mm", type=float, default=FIGURE_WIDTH_MM,
        help=f"Exact exported figure width in mm (default: {FIGURE_WIDTH_MM:g})",
    )
    parser.add_argument(
        "--height-mm", type=float, default=FIGURE_HEIGHT_MM,
        help=f"Exact exported figure height in mm (default: {FIGURE_HEIGHT_MM:g})",
    )
    parser.add_argument(
        "--font-scale", type=float, default=1.0,
        help="Multiplier for all publication font sizes (default: 1)",
    )
    args = parser.parse_args()
    main(args.project_root, args.dpi, args.width_mm, args.height_mm, args.font_scale)


if __name__ == "__main__":
    _run_cli()
