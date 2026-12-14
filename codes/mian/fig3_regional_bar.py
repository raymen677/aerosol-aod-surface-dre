"""Figure 3. Global AOD and surface SW/LW responses to four independent regional experiments.

All responses use equal monthly weights (1/12 each) and cos(latitude) spatial weights.
Regional experiments are independent. The diamonds show the separate global response.

Run from the archive root with python codes/mian/fig3_regional_bar.py
Default output stem is figures/main/fig3_regional_bar.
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
from dre_inputs import global_cell_weights, equal_month_weights

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from matplotlib.ticker import StrMethodFormatter
import netCDF4 as nc
import numpy as np
from PIL import Image


# All presentation settings are expressed at the FINAL printed figure size.
OUT = FIGURES / "main"
OUT.mkdir(parents=True, exist_ok=True)
AOD_DATA = DATA / "data_aod"
DRE_DATA = DATA / "data_dre"
OUTPUT_STEM = "fig3_regional_bar"
PNG_DPI = export_dpi(600)
FIGURE_SIZE_MM = (170.0, 220.0)
FONT_FAMILY = "Arial"
FONT_SIZES = {"body": 6.0, "numbers": 6.0, "legend": 6.0, "panel": 7.0}
LEFT_MM, RIGHT_MM, COLUMN_GAP_MM = 13.2, 2.5, 4.4
PANEL_WIDTH_MM = (FIGURE_SIZE_MM[0] - LEFT_MM - RIGHT_MM - 2 * COLUMN_GAP_MM) / 3
PANEL_TOP_MM = (201.0, 132.5, 64.0)
PANEL_HEIGHT_MM = 36.0
TABLE_HEIGHT_MM = 12.0
TABLE_GAP_MM = 2.0
STRIP_HEIGHT_MM = 4.4
STRIP_GAP_MM = 2.0
YEARS = tuple(range(2030, 2101, 10))
SCENARIOS = ("h", "m", "l")
ROW_KEYS = ("AOD", "SW", "LW")
REGIONS = ("europe", "north_america", "east_asia", "other_regions")
EXPERIMENT_REGIONS = (*REGIONS, "all")
NAMES = {
    "europe": "Europe", "north_america": "North America",
    "east_asia": "East Asia", "other_regions": "Other regions",
}
COLORS = {
    "europe": "#C77B42", "north_america": "#447DAA",
    "east_asia": "#3B9A87", "other_regions": "#AAB4BF",
}
# Darker versions of the original hues improve small numeric-label contrast.
TEXT_COLORS = {
    "europe": "#8A4B1D", "north_america": "#205883",
    "east_asia": "#17695C", "other_regions": "#4E5C6A",
}
DIAGNOSTICS = {
    "aod": {"AOD": "RadAOD550nm_PM"},
    "dre": {"SW": "RadAllSkySWSurf_PM", "LW": "RadAllSkyLWSurf_PM"},
}
VALUE_SCALES = {"AOD": 1000.0, "SW": 1.0, "LW": 1000.0}
DECIMALS = {"AOD": 1, "SW": 2, "LW": 1}
ROW_LABELS = {
    "AOD": r"Global $\Delta$AOD$_{550}$ ($\times10^{-3}$)",
    "SW": r"Global SW $\Delta$DRE (W m$^{-2}$)",
    "LW": r"Global LW $\Delta$DRE ($\times10^{-3}$ W m$^{-2}$)",
}
# Consistent limits across H/M/L, without allocating plot height to labels.
Y_LIMITS = {"AOD": (-25.0, 7.0), "SW": (-0.4, 1.35), "LW": (-35.0, 6.0)}
Y_TICKS = {"AOD": (-20, -10, 0, 5), "SW": (0, 0.5, 1.0), "LW": (-30, -20, -10, 0)}


def region_prefixes(region):
    if region == "north_america":
        return ("north_america", "noth_america")
    if region in ("other", "other_regions"):
        return ("other", "other_regions")
    return (region,)


def source_file(kind, region, scenario, year, data_root):
    data_root = Path(data_root)
    if region == "all":
        candidates = [data_root / scenario / f"{kind}_{scenario}_{year}.nc"]
    else:
        prefixes = region_prefixes(region)
        folder_region = "other" if region in ("other", "other_regions") else region
        directory = data_root / f"{kind}_{folder_region}_{scenario}"
        candidates = [directory / f"{prefix}_{scenario}_{year}_{kind}.nc" for prefix in prefixes]
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {kind} input for {region}/{scenario}/{year}: {found}")
    return found[0]


def finite_values(variable):
    values = np.ma.asarray(variable[:])
    if np.ma.getmaskarray(values).any():
        raise ValueError(f"Missing data in {variable.name}")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite data in {variable.name}")
    return values


def time_weights(dataset):
    time = dataset["time"]
    dates = nc.num2date(time[:], time.units, getattr(time, "calendar", "standard"))
    return equal_month_weights(dates)


def read_diagnostic(dataset, name, units):
    variable = dataset[name]
    if variable.dimensions != ("time", "lat", "lon") or variable.units != units:
        raise ValueError(f"Unexpected dimensions or units: {dataset.filepath()}/{name}")
    return finite_values(variable)


def build_data(aod_root=AOD_DATA, dre_root=DRE_DATA):
    """Apply the same latitude and month weights to AOD and DRE."""
    tables = {key: {} for key in ROW_KEYS}
    for kind, root in (("aod", Path(aod_root)), ("dre", Path(dre_root))):
        baseline_path = root / "m" / f"{kind}_m_2023.nc"
        units = "1" if kind == "aod" else "W m-2"
        with nc.Dataset(baseline_path) as baseline:
            grid = {name: finite_values(baseline[name])
                    for name in ("lat", "lon", "lat_bnds", "lon_bnds")}
            monthly_weights = time_weights(baseline)
            base_arrays = {key: read_diagnostic(baseline, name, units)
                           for key, name in DIAGNOSTICS[kind].items()}
        weights = global_cell_weights(grid["lat"], grid["lon"])
        for scenario in SCENARIOS:
            responses = {key: np.empty((len(YEARS), len(EXPERIMENT_REGIONS)))
                         for key in DIAGNOSTICS[kind]}
            for year_index, year in enumerate(YEARS):
                for region_index, region in enumerate(EXPERIMENT_REGIONS):
                    path = source_file(kind, region, scenario, year, root)
                    with nc.Dataset(path) as experiment:
                        for name, values in grid.items():
                            np.testing.assert_array_equal(finite_values(experiment[name]), values,
                                                          err_msg=f"Grid mismatch: {path}")
                        if not np.array_equal(time_weights(experiment), monthly_weights):
                            raise ValueError(f"Simulation months differ from the baseline: {path}")
                        prefixes = region_prefixes(region)
                        expected = ({f"{scenario}_{year}"} if region == "all" else
                                    {f"{prefix}_{scenario}_{year}" for prefix in prefixes})
                        if getattr(experiment, "scenario", None) not in expected:
                            raise ValueError(f"Scenario metadata does not match the filename: {path}")
                        for key, name in DIAGNOSTICS[kind].items():
                            annual = np.average(read_diagnostic(experiment, name, units) - base_arrays[key], axis=0, weights=monthly_weights)
                            responses[key][year_index, region_index] = np.sum(annual * weights) / weights.sum()
            for key, response in responses.items():
                regional = response[:, :len(REGIONS)]
                scale = VALUE_SCALES[key]
                values, total = regional * scale, response[:, -1] * scale
                regional_sum = values.sum(axis=1)
                tables[key][scenario] = {
                    "values": values, "total": total, "regional_sum": regional_sum,
                    "all_minus_regional_sum": total - regional_sum,
                }
            print(f"Loaded {kind.upper()} global responses: {scenario.upper()}", flush=True)
    return tables


def signed_label(value, decimals):
    rounded = round(float(value), decimals)
    if rounded == 0:
        return f"{0:.{decimals}f}"
    return f"{rounded:+.{decimals}f}".replace("-", "\N{MINUS SIGN}")


def strip_style(value, maximum):
    fraction = min(abs(value) / maximum, 1.0)
    shade = plt.get_cmap("Oranges" if value > 0 else "Greys")(.08 + .82 * fraction)
    rgb = np.asarray(shade[:3])
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    luminance = float(linear @ np.array([.2126, .7152, .0722]))
    return shade, "white" if luminance < .23 else "#243641"


def mm_rect(left, bottom, width, height):
    return (left / FIGURE_SIZE_MM[0], bottom / FIGURE_SIZE_MM[1],
            width / FIGURE_SIZE_MM[0], height / FIGURE_SIZE_MM[1])


def draw_panel(figure, tables, key, scenario, row, col, strip_max):
    left = LEFT_MM + col * (PANEL_WIDTH_MM + COLUMN_GAP_MM)
    top = PANEL_TOP_MM[row]
    bottom = top - PANEL_HEIGHT_MM
    table_bottom = bottom - TABLE_GAP_MM - TABLE_HEIGHT_MM
    ax = figure.add_axes(mm_rect(left, bottom, PANEL_WIDTH_MM, PANEL_HEIGHT_MM))
    ax.set_gid(f"panel_{key}_{scenario}")
    ax.set_xlim(-.5, len(YEARS) - .5)
    ax.set_ylim(Y_LIMITS[key])
    ax.set_yticks(Y_TICKS[key])
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=FONT_SIZES["body"], length=2.0, width=.5, pad=2)
    if col == 0:
        ax.set_ylabel(ROW_LABELS[key], fontsize=FONT_SIZES["body"], labelpad=2.5)
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color("#68727A")
    ax.spines["left"].set_linewidth(.5)
    ax.spines["bottom"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E4E8EB", linewidth=.35)
    ax.axhline(0, color="#46515B", linewidth=.65, zorder=4)
    positive, negative = np.zeros(len(YEARS)), np.zeros(len(YEARS))
    x = np.arange(len(YEARS))
    data = tables[key][scenario]
    for region_index, region in enumerate(REGIONS):
        values = data["values"][:, region_index]
        base = np.where(values >= 0, positive, negative)
        edge_width = np.minimum(.4, np.abs(values) / np.ptp(Y_LIMITS[key])
                                * (PANEL_HEIGHT_MM / 25.4 * 72) * .25)
        bars = ax.bar(x, values, bottom=base, width=.74, color=COLORS[region],
                      edgecolor="white", linewidth=edge_width, zorder=3)
        for year, bar in zip(YEARS, bars):
            bar.set_gid(f"bar_{key}_{scenario}_{region}_{year}")
        positive += np.maximum(values, 0)
        negative += np.minimum(values, 0)
    if negative.min() < Y_LIMITS[key][0] or positive.max() > Y_LIMITS[key][1]:
        raise ValueError(f"Y_LIMITS[{key!r}] would clip bars")
    np.testing.assert_allclose(positive + negative, data["regional_sum"], rtol=0, atol=1e-12)
    ax.scatter(x, data["total"], marker="D", s=8, facecolor="#202020",
               edgecolor="white", linewidth=.35, zorder=5,
               label="All-region experiment", gid=f"all_region_{key}_{scenario}")
    figure.text(left / FIGURE_SIZE_MM[0], (top + 9.0) / FIGURE_SIZE_MM[1],
                f"({chr(97 + row * 3 + col)}) {key} · {scenario.upper()}",
                fontsize=FONT_SIZES["panel"], fontweight="bold", color="#263640")

    strip = figure.add_axes(mm_rect(left, top + STRIP_GAP_MM,
                                   PANEL_WIDTH_MM, STRIP_HEIGHT_MM))
    strip.set_gid(f"strip_{key}_{scenario}")
    strip.set_xlim(-.5, len(YEARS) - .5)
    strip.set_ylim(0, 1)
    for index, value in enumerate(data["total"]):
        shade, foreground = strip_style(value, strip_max)
        strip.add_patch(Rectangle((index - .5, 0), 1, 1, facecolor=shade,
                                  edgecolor="white", linewidth=.4))
        label = strip.text(index, .5, signed_label(value, DECIMALS[key]),
                           ha="center", va="center", fontsize=FONT_SIZES["numbers"], color=foreground)
        label.set_gid(f"total_{key}_{scenario}_{YEARS[index]}")
    strip.set_xticks([])
    strip.set_yticks([])
    for spine in strip.spines.values():
        spine.set_edgecolor("#7C858D")
        spine.set_linewidth(.4)

    table = figure.add_axes(mm_rect(left, table_bottom, PANEL_WIDTH_MM, TABLE_HEIGHT_MM))
    table.set_gid(f"numbers_{key}_{scenario}")
    table.set_xlim(-.5, len(YEARS) - .5)
    table.set_ylim(-.05, 4.05)
    table.axis("off")
    table.axhline(4.02, color="#D4DADF", linewidth=.4)
    for index in range(len(YEARS)):
        if index % 2 == 0:
            table.add_patch(Rectangle((index - .5, 0), 1, 4, facecolor="#F6F8FA",
                                      edgecolor="none", zorder=0))
    for region_index, region in enumerate(REGIONS):
        for index, value in enumerate(data["values"][:, region_index]):
            label = table.text(index, 3.5 - region_index, signed_label(value, DECIMALS[key]),
                               ha="center", va="center", fontsize=FONT_SIZES["numbers"],
                               color=TEXT_COLORS[region])
            label.set_gid(f"value_{key}_{scenario}_{region}_{YEARS[index]}")
    for index, year in enumerate(YEARS):
        x_mm = left + (index + .5) * PANEL_WIDTH_MM / len(YEARS)
        figure.text(x_mm / FIGURE_SIZE_MM[0], (table_bottom - 3.5) / FIGURE_SIZE_MM[1],
                    str(year), ha="center", va="baseline", fontsize=FONT_SIZES["body"],
                    color="#384650", gid=f"year_{key}_{scenario}_{year}")


def check_figure(figure):
    """Require true final-size fonts, complete labels, and collision-free text."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    texts = [item for item in figure.findobj(Text) if item.get_visible() and item.get_text().strip()]
    boxes = []
    for text in texts:
        box = text.get_window_extent(renderer)
        if not np.isfinite(box.extents).all():
            raise ValueError(f"Nonfinite text placement: {text.get_text()}")
        if box.x0 < -1 or box.y0 < -1 or box.x1 > figure.bbox.x1 + 1 or box.y1 > figure.bbox.y1 + 1:
            raise ValueError(f"Text outside figure: {text.get_text()}")
        if text.get_fontsize() < 6.0 or FONT_FAMILY not in text.get_fontfamily():
            raise ValueError(f"Unexpected final font: {text.get_text()}")
        boxes.append((text, box))
    for index, (first, a) in enumerate(boxes):
        for second, b in boxes[index + 1:]:
            if min(a.x1, b.x1) - max(a.x0, b.x0) > .5 and min(a.y1, b.y1) - max(a.y0, b.y0) > .5:
                raise ValueError(f"Overlapping text: {first.get_text()} / {second.get_text()}")
    assert sum(str(item.get_gid() or "").startswith("value_") for item in texts) == 288
    assert sum(str(item.get_gid() or "").startswith("total_") for item in texts) == 72
    assert sum(str(item.get_gid() or "").startswith("year_") for item in texts) == 72
    print(f"Verified {len(texts)} text objects; Arial 6-7 pt; no text overlaps or clipping", flush=True)


def plot_figure(tables):
    font_manager.findfont(FONT_FAMILY, fallback_to_default=False)
    plt.rcParams.update({
        "font.family": FONT_FAMILY, "font.size": FONT_SIZES["body"],
        "mathtext.fontset": "custom", "mathtext.rm": FONT_FAMILY,
        "mathtext.it": f"{FONT_FAMILY}:italic", "mathtext.bf": f"{FONT_FAMILY}:bold",
        "mathtext.sf": FONT_FAMILY, "mathtext.fallback": None,
        "axes.unicode_minus": True, "axes.linewidth": .5,
        "pdf.fonttype": 42, "pdf.use14corefonts": False,
        "savefig.bbox": None, "figure.autolayout": False,
    })
    figure = plt.figure(figsize=tuple(value / 25.4 for value in FIGURE_SIZE_MM), facecolor="white")
    handles = [Patch(facecolor=COLORS[region], edgecolor="none", label=NAMES[region]) for region in REGIONS]
    handles.append(Line2D([0], [0], marker="D", markersize=3, linestyle="",
                          markerfacecolor="#202020", markeredgecolor="white",
                          markeredgewidth=.35, label="All-region experiment"))
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .994),
                  ncol=5, frameon=False, fontsize=FONT_SIZES["legend"], handlelength=1.4,
                  columnspacing=1.3, handletextpad=.55)
    try:
        for row, key in enumerate(ROW_KEYS):
            strip_max = (20.0 if key == "AOD" else
                         max(float(np.abs(tables[key][scenario]["total"]).max()) for scenario in SCENARIOS))
            for col, scenario in enumerate(SCENARIOS):
                draw_panel(figure, tables, key, scenario, row, col, strip_max or 1.0)
        figure.text(.54, .017, "Emission year", ha="center", fontsize=FONT_SIZES["body"], color="#263640")
        check_figure(figure)
        return figure
    except Exception:
        plt.close(figure)
        raise


def save_outputs(tables, dpi=PNG_DPI):
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("DPI must be a positive integer")
    figure = plot_figure(tables)
    table_dir = OUT / "derived" / "fig3_regional_bar"
    table_dir.mkdir(parents=True, exist_ok=True)
    import csv
    with (table_dir / "regional_responses.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "scenario", "year", "source", "value", "units"])
        for metric, scenarios in tables.items():
            units = "1" if metric == "AOD" else "W m-2"
            for scenario, table in scenarios.items():
                scale = VALUE_SCALES[metric]
                for index, year in enumerate(YEARS):
                    for region_index, region in enumerate(REGIONS):
                        writer.writerow([metric, scenario, year, region, table["values"][index, region_index] / scale, units])
                    writer.writerow([metric, scenario, year, "all", table["total"][index] / scale, units])
    paths = {extension: OUT / f"{OUTPUT_STEM}.{extension}" for extension in ("png", "pdf")}
    try:
        for extension, path in paths.items():
            figure.savefig(path, dpi=dpi, facecolor="white", bbox_inches=None,
                           metadata={"Title": "Global AOD and surface SW/LW DRE responses"})
            print(f"Saved {path}", flush=True)
    finally:
        plt.close(figure)
    with Image.open(paths["png"]) as image:
        image.verify()
    with Image.open(paths["png"]) as image:
        if abs(image.info["dpi"][0] - dpi) > .1:
            raise ValueError("Unexpected PNG resolution")
    print(f"Final figure: {FIGURE_SIZE_MM[0]:g} x {FIGURE_SIZE_MM[1]:g} mm; {dpi} dpi", flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-aod", type=Path, default=AOD_DATA, help="AOD data_aod directory")
    parser.add_argument("--data-dre", type=Path, default=DRE_DATA, help="DRE data_dre directory")
    parser.add_argument("--dpi", type=int, default=PNG_DPI, help="PNG resolution (default: 600)")
    args = parser.parse_args()
    save_outputs(build_data(args.data_aod, args.data_dre), args.dpi)


if __name__ == "__main__":
    main()
