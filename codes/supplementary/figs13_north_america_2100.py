"""Figure S13. North America AOD, surface SW and LW maps for 2100.

Average monthly differences with equal weights (1/12 each) across all months of 2023.

Run from the archive root with python codes/supplementary/figs13_north_america_2100.py
Default output stem is figures/supplementary/figs13_north_america_2100.
"""

from __future__ import annotations

# Resolve all inputs and outputs relative to this archive, from any directory.
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.path.insert(0, str(_ArchivePath(__file__).resolve().parents[1] / "_shared"))
from archive_runtime import ROOT as ARCHIVE_ROOT, DATA, FIGURES, export_dpi

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path

for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_variable, "1")

import cartopy.crs as ccrs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FuncFormatter
import netCDF4 as nc
import numpy as np


OUTPUT_ROOT = FIGURES / "supplementary"
DRE_ROOT = DATA / "data_dre"
AOD_ROOT = DATA / "data_aod"
YEARS = (2050, 2100)
SCENARIOS = ("h", "hl", "m", "ml", "l", "ln", "vl")
REGIONAL_SCENARIOS = ("h", "m", "l")
REGION_KEY = 'north_america'
REGIONS = (REGION_KEY,)
COMPONENTS = ("OC", "BC", "SU", "NI")
METRICS = ("AOD", "SW", "LW")
REGION_NAMES = {"europe": "Europe", "north_america": "North America",
                "east_asia": "East Asia", "other": "Other regions"}
SOURCE_BOXES = {"europe": (-10, 40, 35, 70),
                "north_america": (-125, -65, 22, 50),
                "east_asia": (95, 145, 14, 50)}  # west, east, south, north
METRIC_HEADINGS = {"AOD": r"$\Delta$AOD$_{550\,\mathrm{nm}}$",
                   "SW": r"SW $\Delta$DRE",
                   "LW": r"LW $\Delta$DRE"}
METRIC_UNITS = {"AOD": "dimensionless", "SW": r"W m$^{-2}$", "LW": r"W m$^{-2}$"}
PREFIXES = {"europe": ("europe",), "east_asia": ("east_asia",),
            "north_america": ("north_america", "noth_america"),
            "other": ("other", "other_regions")}
# Match the existing global maps. Triangular colourbar ends identify overflow.
# These are linear scales, with the SAME limits for 2050/2100 and all scenarios.
GLOBAL_LIMITS = {"AOD": 0.40, "SW": 25.0, "LW": 0.90}
COMPONENT_LIMITS = {
    "OC": {"AOD": 0.20, "SW": 5.0, "LW": 0.40},
    "BC": {"AOD": 0.02, "SW": 3.5, "LW": 0.40},
    "SU": {"AOD": 0.25, "SW": 7.0, "LW": 0.40},
    "NI": {"AOD": 0.25, "SW": 5.0, "LW": 0.40},
}
CMAP = LinearSegmentedColormap.from_list(
    "spatial_summary_diverging",
    [plt.get_cmap("RdBu_r")(value) for value in np.linspace(0.08, 0.92, 257)], N=257)
CMAP.set_bad((1, 1, 1, 0))
PROJECTION = ccrs.Robinson(central_longitude=10)
GEOGRAPHIC = ccrs.PlateCarree()

# User typography: main labels 10 pt bold, AOD subscripts 7 pt, colourbar ticks 6 pt.
FONT_SIZE_PT = 10.0
SCRIPT_SIZE_PT = 7.0
SCENARIO_FONT_SIZE_PT = 10.0
TICK_FONT_SIZE_PT = 6.0


@dataclass
class Field:
    values: np.ndarray
    source: Path
    baseline: Path
    variables: tuple[str, ...]
    averaging: str

    def summary(self):
        return {"source": str(self.source), "baseline": str(self.baseline),
                "variables": self.variables, "averaging": self.averaging,
                "shape": self.values.shape,
                "min": float(self.values.min()), "max": float(self.values.max()),
                "field_sha256": hashlib.sha256(self.values.tobytes()).hexdigest()}


def read_values(variable):
    values = np.ma.asarray(variable[:])
    if np.ma.getmaskarray(values).any():
        raise ValueError(f"Missing values in {variable.name}")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite values in {variable.name}")
    return values


class Inputs:
    """Validate monthly coordinates/units, then retain only annual differences."""

    def __init__(self, aod_root=AOD_ROOT, dre_root=DRE_ROOT):
        self.roots = {"AOD": Path(aod_root), "DRE": Path(dre_root)}
        self.bases = {kind: root / "m" / f"{kind.lower()}_m_2023.nc"
                      for kind, root in self.roots.items()}
        self.base = {}
        self.fields = {}
        for kind, path in self.bases.items():
            with nc.Dataset(path) as dataset:
                grid = {key: read_values(dataset[key])
                        for key in ("lat", "lon", "lat_bnds", "lon_bnds")}
                dates = nc.num2date(dataset["time"][:], dataset["time"].units,
                                   getattr(dataset["time"], "calendar", "standard"))
                if [(d.year, d.month) for d in dates] != [(2023, m) for m in range(1, 13)]:
                    raise ValueError(f"Expected January--December 2023: {path}")
                if kind == "AOD":
                    self.grid = grid
                    self.dates = list(dates)
                    self.oc_aod = "OC" if "RadAOD550nm_OC" in dataset.variables else "OA"
                else:
                    for key, values in grid.items():
                        np.testing.assert_array_equal(values, self.grid[key])
                    if list(dates) != self.dates:
                        raise ValueError("AOD/DRE timestamps differ")
                wanted = set()
                for metric in (("AOD",) if kind == "AOD" else ("SW", "LW")):
                    for component in ("PM", *COMPONENTS):
                        wanted.update(self.variables(metric, component))
                self.base[kind] = {variable: self.read_monthly(dataset, variable, kind)
                                   for variable in wanted}
        if self.grid["lat"].size != 46 or self.grid["lon"].size != 72:
            raise ValueError("Expected the complete 46 x 72 GEOS-Chem global grid")
        for key in ("lat", "lon"):
            bounds = self.grid[key + "_bnds"]
            np.testing.assert_allclose(bounds[:-1, 1], bounds[1:, 0], rtol=0, atol=1e-10)
        self.lat_edges = np.r_[self.grid["lat_bnds"][:, 0], self.grid["lat_bnds"][-1, 1]]
        self.lon_edges = np.r_[self.grid["lon_bnds"][:, 0], self.grid["lon_bnds"][-1, 1]]

    def variables(self, metric, component):
        if metric == "AOD":
            parts = (self.oc_aod,) if component == "OC" else (("NI", "AM") if component == "NI" else (component,))
            return tuple(f"RadAOD550nm_{part}" for part in parts)
        parts = ("OA",) if component == "OC" else (("NI", "AM") if component == "NI" else (component,))
        return tuple(f"RadAllSky{metric}Surf_{part}" for part in parts)

    @staticmethod
    def read_monthly(dataset, variable, kind):
        source = dataset[variable]
        if source.dimensions != ("time", "lat", "lon") or source.shape != (12, 46, 72):
            raise ValueError(f"Unexpected dimensions: {dataset.filepath()}: {variable}")
        expected_units = "1" if kind == "AOD" else "W m-2"
        if getattr(source, "units", None) != expected_units:
            raise ValueError(f"Unexpected units: {dataset.filepath()}: {variable}")
        return read_values(source)

    def path(self, kind, region, scenario, year):
        root = self.roots[kind]
        prefix = kind.lower()
        if region == "all":
            candidates = [root / scenario / f"{prefix}_{scenario}_{year}.nc"]
        else:
            folder = root / f"{prefix}_{region}_{scenario}"
            candidates = [folder / f"{name}_{scenario}_{year}_{prefix}.nc" for name in PREFIXES[region]]
        found = [path for path in candidates if path.is_file()]
        if len(found) != 1:
            raise FileNotFoundError(f"Expected one experiment: {candidates}; found {found}")
        return found[0]

    def load_case(self, region, scenario, year, components=("PM",)):
        for kind in ("AOD", "DRE"):
            path = self.path(kind, region, scenario, year)
            metrics = ("AOD",) if kind == "AOD" else ("SW", "LW")
            with nc.Dataset(path) as dataset:
                allowed_prefixes = ("",) if region == "all" else PREFIXES[region]
                allowed_scenarios = {f"{prefix + '_' if prefix else ''}{scenario}_{year}"
                                     for prefix in allowed_prefixes}
                scenario_attribute = getattr(dataset, "scenario", None)
                if scenario_attribute is not None and str(scenario_attribute) not in allowed_scenarios:
                    raise ValueError(f"Scenario metadata does not match {path}")
                for key, values in self.grid.items():
                    # Some global exports omit bounds; exact centre agreement
                    # allows the common baseline's native grid edges to be used.
                    if key.endswith("_bnds") and key not in dataset.variables:
                        continue
                    np.testing.assert_array_equal(read_values(dataset[key]), values)
                dates = nc.num2date(dataset["time"][:], dataset["time"].units,
                                   getattr(dataset["time"], "calendar", "standard"))
                if list(dates) != self.dates:
                    raise ValueError(f"Monthly dates differ from Base: {path}")
                for metric in metrics:
                    for component in components:
                        variables = self.variables(metric, component)
                        # Subtract constituent monthly fields before combining NI + AM.
                        monthly = sum(self.read_monthly(dataset, variable, kind) - self.base[kind][variable]
                                      for variable in variables)
                        values = np.mean(monthly, axis=0, dtype=np.float64)
                        averaging = "2023 equal-month mean"
                        self.fields[region, scenario, year, metric, component] = Field(
                            values, path, self.bases[kind], variables, averaging)

    def load(self):
        for region in REGIONS:
            for scenario in REGIONAL_SCENARIOS:
                for year in YEARS:
                    self.load_case(region, scenario, year, ("PM",))
            print(f"Loaded {REGION_NAMES[region]} / H, M, L / 2050, 2100", flush=True)
        return self

    def get(self, region, scenario, year, metric, component="PM"):
        return self.fields[region, scenario, year, metric, component]


def style():
    plt.rcParams.update({"font.family": "Arial", "font.size": FONT_SIZE_PT,
                         "axes.labelsize": FONT_SIZE_PT, "axes.titlesize": FONT_SIZE_PT,
                         "xtick.labelsize": TICK_FONT_SIZE_PT, "ytick.labelsize": TICK_FONT_SIZE_PT,
                         "legend.fontsize": FONT_SIZE_PT, "figure.titlesize": FONT_SIZE_PT,
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                         "axes.unicode_minus": True, "axes.linewidth": 0.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.facecolor": "white", "figure.facecolor": "white"})


def nice_limit(magnitude):
    if magnitude <= 0:
        return 1.0
    scale = 10.0 ** np.floor(np.log10(magnitude))
    for step in (1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if step * scale >= magnitude * (1 - 1e-12):
            return float(step * scale)
    raise ValueError(magnitude)


def regional_limits(inputs):
    return {(region, metric): nice_limit(max(
        float(np.max(np.abs(inputs.get(region, scenario, year, metric).values)))
        for scenario in REGIONAL_SCENARIOS for year in YEARS))
            for region in REGIONS for metric in METRICS}


def mm_axes(fig, x, y, width, height, **kwargs):
    figure_width, figure_height = fig.get_size_inches() * 25.4
    return fig.add_axes([x / figure_width, y / figure_height,
                         width / figure_width, height / figure_height], **kwargs)


def text_mm(fig, x, y, text, **kwargs):
    width, height = fig.get_size_inches() * 25.4
    return fig.text(x / width, y / height, text, **kwargs)


def scripted_label(fig, x_mm, y_mm, text, script, *, superscript=False, suffix=""):
    """Centre a bold 10 pt label with a proportional 7 pt AOD script."""
    renderer = fig.canvas.get_renderer()
    main_font = FontProperties(family="Arial", size=FONT_SIZE_PT, weight="bold")
    script_font = FontProperties(family="Arial", size=SCRIPT_SIZE_PT, weight="bold")
    main_width = renderer.get_text_width_height_descent(text, main_font, False)[0]
    script_width = renderer.get_text_width_height_descent(script, script_font, False)[0]
    suffix_width = renderer.get_text_width_height_descent(suffix, main_font, False)[0]
    pixels_per_mm = fig.dpi / 25.4
    script_gap = (0.4 if superscript else 0.0) * fig.dpi / 72
    suffix_gap = (0.4 if suffix else 0.0) * fig.dpi / 72
    total_width = main_width + script_gap + script_width + suffix_gap + suffix_width
    x_start = x_mm - total_width / (2 * pixels_per_mm)
    baseline = y_mm - 0.6
    main = text_mm(fig, x_start, baseline, text, fontsize=FONT_SIZE_PT,
                   fontweight="bold", ha="left", va="baseline")
    shift = (4.0 if superscript else -2.0) * 25.4 / 72
    small = text_mm(fig, x_start + (main_width + script_gap) / pixels_per_mm, baseline + shift,
                    script, fontsize=SCRIPT_SIZE_PT, fontweight="bold", ha="left", va="baseline")
    if suffix:
        text_mm(fig, x_start + (main_width + script_gap + script_width + suffix_gap) / pixels_per_mm,
                baseline, suffix, fontsize=FONT_SIZE_PT, fontweight="bold", ha="left", va="baseline")
    return main, small


def metric_heading(fig, x_mm, y_mm, metric):
    if metric == "AOD":
        return scripted_label(fig, x_mm, y_mm, "\u0394AOD", "550 nm")
    return text_mm(fig, x_mm, y_mm, f"{metric} \u0394DRE", fontsize=FONT_SIZE_PT,
                   fontweight="bold", ha="center", va="center")



def emission_box(axis, box, fixed=False):
    west, east, south, north = box
    x = np.r_[np.linspace(west, east, 60), np.full(60, east),
              np.linspace(east, west, 60), np.full(60, west)]
    y = np.r_[np.full(60, south), np.linspace(south, north, 60),
              np.full(60, north), np.linspace(north, south, 60)]
    axis.plot(x, y, transform=GEOGRAPHIC, color="#444444" if fixed else "#252525",
              linewidth=0.6, linestyle=(0, (3.2, 2)), zorder=5)


def draw_map(fig, inputs, field, x, top, width, limit, letter, region=None):
    height = width / 1.971655
    axis = mm_axes(fig, x, top - height, width, height, projection=PROJECTION)
    axis.set_global()
    mesh = axis.pcolormesh(inputs.lon_edges, inputs.lat_edges, field.values,
                          transform=GEOGRAPHIC, cmap=CMAP, norm=Normalize(-limit, limit),
                          shading="flat", rasterized=True, zorder=1)
    axis.coastlines(resolution="110m", color="#575757", linewidth=0.35, zorder=3)
    axis.gridlines(xlocs=np.arange(-180, 181, 60), ylocs=[-60, -30, 0, 30, 60],
                   linewidth=0.25, color="#777777", alpha=0.35, linestyle=":", zorder=2)
    axis.spines["geo"].set_linewidth(0.45)
    axis.spines["geo"].set_edgecolor("#777777")
    axis.text(0.008, 0.995, f"({letter})", transform=axis.transAxes,
              va="top", ha="left", fontsize=FONT_SIZE_PT, fontweight="bold", clip_on=False)
    if region == "other":
        for box in SOURCE_BOXES.values():
            emission_box(axis, box, fixed=True)
    elif region is not None:
        emission_box(axis, SOURCE_BOXES[region])
    return mesh


def number(value, _position=None):
    if abs(value) < 1e-14:
        return "0"
    return f"{value:.3g}".replace("-", "\N{MINUS SIGN}")


def colorbar(fig, x, y, width, limit, label=None, extend="neither", year=None):
    axis = mm_axes(fig, x, y, width, 1.45)
    bar = fig.colorbar(ScalarMappable(norm=Normalize(-limit, limit), cmap=CMAP),
                       cax=axis, orientation="horizontal", ticks=np.linspace(-limit, limit, 5),
                       format=FuncFormatter(number), extend=extend, extendfrac=0.035)
    bar.ax.tick_params(labelsize=TICK_FONT_SIZE_PT, length=1.7, width=0.45, pad=1.5)
    bar.outline.set_linewidth(0.4)
    if year is not None:
        # One text run preserves native kerning and avoids superscript overlap.
        year_label = f"{year} (W/m\N{SUPERSCRIPT TWO})" if label == METRIC_UNITS["SW"] else str(year)
        text_mm(fig, x + width / 2, y - 7.2, year_label,
                fontsize=FONT_SIZE_PT, fontweight="bold", ha="center", va="baseline")
    elif label == METRIC_UNITS["SW"]:
        scripted_label(fig, x + width / 2, y - 5.0, "W m", "\N{MINUS SIGN}2", superscript=True)
    elif label:
        bar.set_label(label, fontsize=FONT_SIZE_PT, fontweight="bold", labelpad=1.6)
    return bar


def validate_layout(fig):
    """Fail on text outside the physical page; performed before every export."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    page = fig.bbox
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text():
            continue
        if text.get_fontsize() not in (FONT_SIZE_PT, SCRIPT_SIZE_PT, SCENARIO_FONT_SIZE_PT, TICK_FONT_SIZE_PT):
            raise ValueError(f"Unexpected publication font size: {text.get_text()!r}: {text.get_fontsize()}")
        if text.get_fontsize() == FONT_SIZE_PT and text.get_fontweight() not in ("bold", "heavy", 700, 800, 900):
            raise ValueError(f"Main labels must be bold: {text.get_text()!r}")
        bounds = text.get_window_extent(renderer)
        if bounds.width and bounds.height and (bounds.x0 < -1 or bounds.y0 < -1 or
                                               bounds.x1 > page.x1 + 1 or bounds.y1 > page.y1 + 1):
            raise ValueError(f"Text outside figure: {text.get_text()!r}: {bounds.bounds}")


def panel_info(field, row, column, scenario, year, metric, component="PM", region="all", limit=None):
    info = field.summary()
    info.update(row=row, column=column, scenario=scenario.upper(), year=year,
                metric=metric, component=component, source_region=region, color_limit=limit)
    if limit:
        info["overflow_cells"] = int(np.count_nonzero(np.abs(field.values) > limit))
    return info


def export(fig, stem, caption, panels, args):
    validate_layout(fig)
    info = {"title": stem, "baseline": "M-2023", "projection": "Robinson (10E)",
            "native_grid": "46 x 72; exact geographic cell edges; no interpolation",
            "typography": {"font": "Arial", "main_pt": FONT_SIZE_PT,
                           "aod_subscript_pt": SCRIPT_SIZE_PT,
                           "dre_unit_superscript": "Arial superscript-two glyph",
                           "scenario_pt": SCENARIO_FONT_SIZE_PT,
                           "metric_pt": FONT_SIZE_PT, "panel_label_pt": FONT_SIZE_PT,
                           "year_pt": FONT_SIZE_PT, "tick_pt": TICK_FONT_SIZE_PT,
                           "year_location": "below each colorbar",
                           "figure_width_mm": float(fig.get_size_inches()[0] * 25.4)},
            "panels": panels}
    stem = "figs13_north_america_2100"
    path = args.output / stem
    for fmt in args.formats:
        metadata = ({"Title": stem, "Description": caption,
                     "ScientificMetadata": json.dumps(info, ensure_ascii=True),
                     "Software": f"{Path(__file__).name} / Matplotlib / Cartopy"}
                    if fmt == "png" else
                    {"Title": stem, "Subject": caption,
                     "Keywords": "AOD; surface DRE; CMIP7; M-2023; Robinson; GEOS-Chem",
                     "Creator": Path(__file__).name})
        fig.savefig(path.with_suffix("." + fmt), dpi=args.dpi, bbox_inches=None,
                    facecolor="white", metadata=metadata)
    plt.close(fig)
    gc.collect()
    print(f"Saved {stem}: {len(panels)} panels, {'/'.join(args.formats)}", flush=True)
    return stem, caption





def regional_figure(inputs, year, limits, args):
    region = REGION_KEY
    fig = plt.figure(figsize=(170 / 25.4, 110 / 25.4), dpi=100)
    left, width, gap, top, pitch = 14.0, 49.0, 3.0, 100.0, 28.5
    for column, metric in enumerate(METRICS):
        metric_heading(fig, left + column * (width + gap) + width / 2,
                       104.0, metric)
    panels = []
    for row, scenario in enumerate(REGIONAL_SCENARIOS):
        row_top = top - row * pitch
        text_mm(fig, 7.5, row_top - width / 1.971655 / 2, scenario.upper(),
                fontsize=SCENARIO_FONT_SIZE_PT, fontweight="bold", ha="center", va="center")
        for column, metric in enumerate(METRICS):
            field = inputs.get(region, scenario, year, metric)
            limit = limits[region, metric]
            draw_map(fig, inputs, field, left + column * (width + gap), row_top,
                     width, limit, chr(97 + row * 3 + column), region=region)
            panels.append(panel_info(field, row, column, scenario, year, metric,
                                     region=region, limit=limit))
    for column, metric in enumerate(METRICS):
        colorbar(fig, left + column * (width + gap) + 2, 10.5, width - 4,
                 limits[region, metric], None if metric == "AOD" else METRIC_UNITS[metric], year=year)
    caption = (f"Global responses to {REGION_NAMES[region]} anthropogenic emissions in {year} "
               "relative to the common Base (M-2023). Rows show H, M, and L; columns show "
               "total AOD at 550 nm, all-sky surface SW DRE, and all-sky surface LW DRE. "
               "For AOD and DRE, monthly experiment-minus-Base differences are "
               "averaged equally across the 12 months of 2023. "
               "AOD is dimensionless; DRE is in W m-2. Each metric has a symmetric linear "
               "colour scale shared across H/M/L and 2050/2100 for this source. "
               "Dashed boxes identify the changed source domain in the Europe, East Asia, and "
               "North America experiments. In the independent Other regions experiment, emissions "
               "outside the three boxes change, while emissions inside remain at M-2023. "
               "Other regions is not a residual. Total aerosol uses the independent PM diagnostic. "
               "All experiments use 2023 meteorology; the year identifies emissions.")
    return export(fig, f"{region}_{year}_aod_sw_lw", caption, panels, args)





def write_notes(captions, args):
    """Scientific field provenance is embedded in PNG metadata by export()."""
    pass



def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aod-root", type=Path, default=AOD_ROOT)
    parser.add_argument("--dre-root", type=Path, default=DRE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--dpi", type=int, default=export_dpi(600))
    parser.add_argument("--formats", nargs="+", choices=("png", "pdf"), default=("png", "pdf"))
    return parser.parse_args()


def main():
    args = parse_args()
    if args.dpi < 72:
        raise ValueError("DPI must be at least 72")
    args.output.mkdir(parents=True, exist_ok=True)
    style()
    inputs = Inputs(args.aod_root, args.dre_root).load()
    limits = regional_limits(inputs)
    captions = [regional_figure(inputs, 2100, limits, args)]
    write_notes(captions, args)
    print(f"Complete: {len(captions)} figures in {args.output}", flush=True)


if __name__ == "__main__":
    main()
