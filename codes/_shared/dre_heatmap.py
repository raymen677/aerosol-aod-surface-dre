"""Monthly surface DRE differences and period tables for Figure 2.

Use codes/mian/fig2_surface_dre.py for export.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import xarray as xr

from dre_inputs import annual_field, global_cell_weights
import dre_projection as projection_source


YEARS = projection_source.YEARS
SCENARIOS = projection_source.SCENARIOS
SCENARIO_LABELS = projection_source.SCENARIO_LABELS
BASE_SCENARIO = projection_source.BASE_SCENARIO
BASE_YEAR = projection_source.BASE_YEAR
BANDS = ("SW", "LW")
OUTPUT_DIRECTORY = "fig2_global_heatmap"
from archive_runtime import export_dpi
PNG_DPI = export_dpi(600)
MONTHS_PER_SNAPSHOT = 12
PERIODS = {
    "near_term": {"label": "Near-term", "years": projection_source.NEAR_TERM_YEARS},
    "long_term": {"label": "Long-term", "years": projection_source.LONG_TERM_YEARS},
}

# Match the reference's column order, but retain NI as the combined output name.
DISPLAY_COMPONENTS = (
    ("OA", "OA"),
    ("BC", "BC"),
    ("NI", "NI"),
    ("SU", "SU"),
    ("PM", "Total aerosol"),
)
BAND_SETTINGS = {
    "SW": {
        "value_scale": 1.0,
        "unit_label": r"W m$^{-2}$",
        "unit_note": "W m\u207b\u00b2",
    },
    "LW": {
        "value_scale": 1_000.0,
        "unit_label": r"$\times 10^{-3}$ W m$^{-2}$",
        "unit_note": "10\u207b\u00b3 W m\u207b\u00b2",
    },
}
FONT_SIZES = {
    "base": 11,
    "title": 15,
    "subtitle": 10.5,
    "axis_label": 11.5,
    "tick": 10.5,
    "annotation": 11,
    "colorbar": 10.5,
    "note": 9,
}
DIFFERENCE_CMAP = LinearSegmentedColormap.from_list(
    "component_surface_dre_difference",
    ["#2166AC", "#67A9CF", "#D1E5F0", "#F7F7F7", "#FDDBC7", "#EF8A62", "#B2182B"],
    N=256,
)

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": FONT_SIZES["base"],
        "axes.unicode_minus": False,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def validate_years(years: Sequence[int]) -> tuple[int, ...]:
    """Require a nonempty, unique subset of the available future snapshots."""
    selected = tuple(int(year) for year in years)
    if not selected:
        raise ValueError("Select at least one snapshot year.")
    if len(set(selected)) != len(selected):
        raise ValueError("Snapshot years must not be repeated.")
    unsupported = sorted(set(selected) - set(YEARS))
    if unsupported:
        raise ValueError(f"Unsupported snapshot years: {unsupported}; available: {YEARS}")
    return tuple(sorted(selected))


def validate_bands(bands: Sequence[str]) -> tuple[str, ...]:
    selected = tuple(str(band).upper() for band in bands)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select at least one radiation band, without duplicates.")
    unsupported = sorted(set(selected) - set(BANDS))
    if unsupported:
        raise ValueError(f"Unsupported radiation bands: {unsupported}; available: {BANDS}")
    return selected


def component_variables(band: str, component: str) -> tuple[str, ...]:
    """Share the projection script's NI+AM definition and independent PM."""
    return projection_source.SOURCE_VARIABLES[f"RadAllSky{band}Surf_{component}"]


def load_components(path: Path, bands: Sequence[str] = BANDS) -> xr.Dataset:
    """Read only the diagnostics needed for the retained aerosol components."""
    variables = tuple(
        dict.fromkeys(
            variable
            for band in bands
            for component, _ in DISPLAY_COMPONENTS
            for variable in component_variables(band, component)
        )
    )
    with xr.open_dataset(path) as dataset:
        missing = [name for name in variables if name not in dataset.data_vars]
        if missing:
            raise KeyError(f"{path} is missing required surface DRE variables: {missing}")
        for variable in variables:
            if set(dataset[variable].dims) != {"time", "lat", "lon"}:
                raise ValueError(
                    f"{path}: {variable} must have only time/lat/lon dimensions; "
                    f"found {dataset[variable].dims}"
                )
        return (
            dataset[list(variables)]
            .transpose("time", "lat", "lon")
            .astype("float64")
            .load()
        )


def combine_components(dataset: xr.Dataset, band: str) -> xr.Dataset:
    """Combine NI+AM on the monthly grid, using joint valid-cell support."""
    fields = {}
    for component, _ in DISPLAY_COMPONENTS:
        variables = component_variables(band, component)
        combined = dataset[variables[0]]
        for variable in variables[1:]:
            combined = combined + dataset[variable]
        fields[component] = combined
    return xr.Dataset(fields)


def global_month_mean(field: xr.Dataset, weights: xr.DataArray) -> xr.Dataset:
    """Use cosine latitude weights and the length of each month in 2023."""
    return annual_field(field.weighted(weights).mean(("lat", "lon"), skipna=True))


def load_data(
    project_root: str | Path | None = None,
    years: Sequence[int] = YEARS,
    bands: Sequence[str] = BANDS,
) -> dict:
    """Subtract the common M_2023 field before spatial or temporal averaging."""
    years = validate_years(years)
    bands = validate_bands(bands)
    root = projection_source.find_project_root(project_root)
    source_root = next(
        directory
        for directory in (root / projection_source.INPUT_DIRECTORY, root)
        if (directory / BASE_SCENARIO / f"dre_{BASE_SCENARIO}_{BASE_YEAR}.nc").is_file()
    )
    baseline_path = source_root / BASE_SCENARIO / f"dre_{BASE_SCENARIO}_{BASE_YEAR}.nc"
    baseline = load_components(baseline_path, bands)
    if baseline.sizes["time"] != MONTHS_PER_SNAPSHOT:
        raise ValueError(f"{baseline_path} must contain 12 monthly fields.")
    weights = xr.DataArray(
        global_cell_weights(baseline.lat.values, baseline.lon.values),
        coords={"lat": baseline.lat, "lon": baseline.lon},
        dims=("lat", "lon"),
    )
    baseline_fields = {band: combine_components(baseline, band) for band in bands}
    baseline_mean = {
        band: global_month_mean(baseline_fields[band], weights) for band in bands
    }
    records = []

    for scenario in SCENARIOS:
        for year in years:
            path = source_root / scenario / f"dre_{scenario}_{year}.nc"
            future = load_components(path, bands)
            try:
                future, baseline_aligned = xr.align(future, baseline, join="exact")
            except ValueError as exc:
                raise ValueError(
                    f"Coordinates do not match between {path} and {baseline_path}"
                ) from exc
            # The reference subtracts the monthly grids before any averaging.
            anomaly = future - baseline_aligned
            for band in bands:
                delta_mean = global_month_mean(combine_components(anomaly, band), weights)
                absolute_mean = global_month_mean(combine_components(future, band), weights)
                for component, label in DISPLAY_COMPONENTS:
                    base = float(baseline_mean[band][component])
                    absolute = float(absolute_mean[component])
                    delta = float(delta_mean[component])
                    if not np.isfinite([base, absolute, delta]).all():
                        raise ValueError(
                            f"Nonfinite DRE mean for {scenario.upper()} {year} {band} {component}"
                        )
                    records.append(
                        {
                            "radiation_band": band,
                            "scenario": scenario,
                            "scenario_label": SCENARIO_LABELS[scenario],
                            "year": year,
                            "component": component,
                            "component_label": label.replace("\n", " "),
                            "variable": f"RadAllSky{band}Surf_{component}",
                            "source_variables": " + ".join(component_variables(band, component)),
                            "baseline_dre_W_m-2": base,
                            "absolute_dre_W_m-2": absolute,
                            "delta_dre_vs_m_2023_W_m-2": delta,
                        }
                    )
        print(f"Loaded {SCENARIO_LABELS[scenario]}: {len(years)} snapshots", flush=True)

    return {
        "root": root,
        "source_root": source_root,
        "baseline_path": baseline_path,
        "years": years,
        "bands": bands,
        "baseline_mean": baseline_mean,
        "n_months_per_snapshot": baseline.sizes["time"],
        "snapshot": pd.DataFrame(records),
    }


def summarize_snapshots(snapshot: pd.DataFrame, years: tuple[int, ...]) -> pd.DataFrame:
    """Mean the selected snapshots equally; do not integrate over intervening years."""
    summary = (
        snapshot.groupby(
            [
                "radiation_band", "scenario", "scenario_label", "component",
                "component_label", "variable", "source_variables",
            ],
            sort=False,
            as_index=False,
        )
        .agg(
            **{
                "baseline_dre_W_m-2": ("baseline_dre_W_m-2", "mean"),
                "mean_absolute_dre_W_m-2": ("absolute_dre_W_m-2", "mean"),
                "mean_delta_dre_vs_m_2023_W_m-2": ("delta_dre_vs_m_2023_W_m-2", "mean"),
                "n_snapshots": ("year", "count"),
            }
        )
    )
    summary["snapshot_years"] = ",".join(map(str, years))
    summary["n_months_per_snapshot"] = MONTHS_PER_SNAPSHOT
    summary["n_monthly_fields"] = summary["n_snapshots"] * MONTHS_PER_SNAPSHOT
    summary["averaging_method"] = (
        "grid difference vs M_2023; cos(latitude)-weighted monthly mean; "
        "equal-month mean; equal-snapshot time mean"
    )
    return summary


def make_tables(data: dict) -> dict[str, dict[str, pd.DataFrame]]:
    """Build one 7-scenario x 5-component matrix for each radiation band."""
    tables = {}
    for band in data["bands"]:
        snapshot = data["snapshot"].loc[data["snapshot"]["radiation_band"] == band].copy()
        summary = summarize_snapshots(snapshot, data["years"])
        period_key = data.get("period", "custom")
        summary.insert(0, "period", period_key)
        snapshot.insert(0, "period", period_key)
        matrix = summary.pivot(
            index="scenario", columns="component", values="mean_delta_dre_vs_m_2023_W_m-2"
        )
        matrix = matrix.reindex(
            index=SCENARIOS, columns=[component for component, _ in DISPLAY_COMPONENTS]
        )
        if not np.isfinite(matrix.to_numpy()).all():
            raise ValueError(f"{band} heatmap matrix contains missing or nonfinite values.")
        tables[band] = {"matrix": matrix, "summary": summary, "snapshot": snapshot}
    return tables


def validate_periods(periods: Sequence[str]) -> tuple[str, ...]:
    selected = tuple(periods)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select at least one period, without duplicates.")
    unsupported = sorted(set(selected) - set(PERIODS))
    if unsupported:
        raise ValueError(f"Unsupported periods: {unsupported}; available: {tuple(PERIODS)}")
    return selected


def select_period_data(data: dict, years: Sequence[int], period: str) -> dict:
    """Select a period without re-reading the common baseline or monthly grids."""
    years = validate_years(years)
    if not set(years).issubset(data["years"]):
        raise ValueError(f"Selected period years {years} were not all loaded.")
    return {
        **data,
        "period": period,
        "years": years,
        "snapshot": data["snapshot"].loc[data["snapshot"]["year"].isin(years)].copy(),
    }


def period_label(years: tuple[int, ...]) -> str:
    for settings in PERIODS.values():
        if years == settings["years"]:
            return (
                f"{settings['label']} ({years[0]}\u2013{years[-1]})"
                f"  |  Time mean of {len(years)} snapshots"
            )
    if len(years) == 1:
        return f"{years[0]} snapshot time mean"
    return f"Time mean: {', '.join(map(str, years))} ({len(years)} snapshots)"


def plot_figure(
    data: dict,
    tables: dict[str, pd.DataFrame],
    band: str,
    color_limit: float | None = None,
) -> plt.Figure:
    """Use the reference layout and one symmetric, zero-centred scale per band."""
    settings = BAND_SETTINGS[band]
    values = tables["matrix"].to_numpy(dtype=float) * settings["value_scale"]
    required_limit = max(float(np.max(np.abs(values))), 1.0e-9)
    limit = required_limit if color_limit is None else float(color_limit)
    if not np.isfinite(limit) or limit < required_limit:
        raise ValueError("Colour limit must be finite and cover all heatmap values.")
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    fig = plt.figure(figsize=(10.0, 7.25), facecolor="white")
    ax = fig.add_axes((0.115, 0.285, 0.745, 0.520))
    cax = fig.add_axes((0.883, 0.285, 0.021, 0.520))
    image = ax.imshow(
        values, cmap=DIFFERENCE_CMAP, norm=norm, aspect="auto", interpolation="nearest"
    )
    ax.set_xticks(
        np.arange(len(DISPLAY_COMPONENTS)), [label for _, label in DISPLAY_COMPONENTS]
    )
    ax.set_yticks(
        np.arange(len(SCENARIOS)), [SCENARIO_LABELS[scenario] for scenario in SCENARIOS]
    )
    ax.tick_params(axis="both", which="major", length=0, pad=10, labelsize=FONT_SIZES["tick"])
    ax.set_xlabel("Aerosol component", labelpad=15, fontsize=FONT_SIZES["axis_label"])
    ax.set_ylabel("Emission scenario", labelpad=14, fontsize=FONT_SIZES["axis_label"])
    ax.set_xticks(np.arange(-0.5, values.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, values.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # The last column is diagnosed total PM, not a sum of component columns.
    ax.axvline(len(DISPLAY_COMPONENTS) - 1.5, color="#707070", linewidth=1.25)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = values[row, column]
            rgba = DIFFERENCE_CMAP(norm(value))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            label = "0.000" if abs(value) < 0.0005 else f"{value:+.2f}"
            ax.text(
                column, row, label, ha="center", va="center",
                color="white" if luminance < 0.52 else "#202020",
                fontsize=FONT_SIZES["annotation"],
                fontweight="semibold" if column == len(DISPLAY_COMPONENTS) - 1 else "normal",
            )
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label(
        rf"Mean $\Delta$DRE ({settings['unit_label']})",
        labelpad=11,
        fontsize=FONT_SIZES["colorbar"],
    )
    colorbar.ax.tick_params(labelsize=FONT_SIZES["colorbar"], length=3, width=0.8)
    colorbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=7, symmetric=True))
    colorbar.outline.set_linewidth(0.7)
    fig.text(
        0.115, 0.925, f"Emission-scenario impact on {band} surface DRE",
        ha="left", va="center", fontsize=FONT_SIZES["title"],
        fontweight="bold", color="#202020",
    )
    fig.text(
        0.115, 0.875,
        f"{period_label(data['years'])}  |  Relative to M_{BASE_YEAR}",
        ha="left", va="center", fontsize=FONT_SIZES["subtitle"], color="#555555",
    )
    years_text = ", ".join(map(str, data["years"]))
    monthly_fields = data["n_months_per_snapshot"] * len(data["years"])
    scale_note = (
        "Near-/long-term scales are shared."
        if data.get("shared_period_scale") else "Zero-centred colour scale."
    )
    fig.text(
        0.115, 0.035,
        f"Monthly grid difference vs M_{BASE_YEAR}; cos(latitude) and equal monthly weights.\n"
        f"{monthly_fields} monthly fields: {years_text} ({len(data['years'])} snapshots, equally weighted).\n"
        f"Blue: decrease; red: increase. Values in {settings['unit_note']}. {scale_note}\n"
        "NI = NI + AM; PM is diagnosed independently; DU/SS excluded.",
        ha="left", va="bottom", fontsize=FONT_SIZES["note"],
        color="#555555", linespacing=1.6,
    )
    return fig


def output_stem(band: str, years: tuple[int, ...]) -> str:
    stem = f"fig2_all_sky_{band.lower()}_surface_component_mean_heatmap"
    for period, settings in PERIODS.items():
        if years == settings["years"]:
            return f"{stem}_{period}_{years[0]}_{years[-1]}"
    return stem + "_" + "_".join(map(str, years))


def save_outputs(
    root: Path,
    data: dict,
    tables: dict[str, dict[str, pd.DataFrame]],
    color_limits: dict[str, float] | None = None,
) -> dict[str, dict[str, Path]]:
    """Save SW/LW PNG and PDF figures under their period's subdirectory."""
    period = data.get("period", "custom")
    if period not in (*PERIODS, "custom"):
        raise ValueError(f"Unsupported output period: {period}")
    output_dir = Path(__file__).resolve().parent / period
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for band in data["bands"]:
        stem = output_stem(band, data["years"])
        band_paths = {suffix: output_dir / f"{stem}.{suffix}" for suffix in ("png", "pdf")}
        figure = plot_figure(
            data, tables[band], band,
            color_limit=color_limits[band] if color_limits is not None else None,
        )
        try:
            figure.savefig(band_paths["png"], dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
            figure.savefig(band_paths["pdf"], bbox_inches="tight", facecolor="white")
        finally:
            plt.close(figure)
        paths[band] = band_paths
    return paths


def main(
    project_root: str | Path | None = None,
    years: Sequence[int] | None = None,
    bands: Sequence[str] = BANDS,
    periods: Sequence[str] | None = None,
) -> dict:
    """Default to the two period means, with matching colour scales per band."""
    if years is not None and periods is not None:
        raise ValueError("Choose either custom years or named periods, not both.")
    if years is not None:
        selected_years = validate_years(years)
        selected_periods = {"custom": selected_years}
    else:
        selected_periods = {
            period: PERIODS[period]["years"]
            for period in validate_periods(tuple(PERIODS) if periods is None else periods)
        }
        selected_years = tuple(sorted({year for period_years in selected_periods.values() for year in period_years}))

    data = load_data(project_root, selected_years, bands)
    period_data = {
        period: select_period_data(data, period_years, period)
        for period, period_years in selected_periods.items()
    }
    for subset in period_data.values():
        subset["shared_period_scale"] = len(period_data) > 1
    tables = {period: make_tables(subset) for period, subset in period_data.items()}
    # In display units: same symmetric limits for both periods within SW/LW.
    color_limits = {
        band: max(
            max(float(np.abs(period_tables[band]["matrix"].to_numpy()).max())
                for period_tables in tables.values()) * BAND_SETTINGS[band]["value_scale"],
            1.0e-9,
        )
        for band in data["bands"]
    }
    paths = {
        period: save_outputs(data["root"], subset, tables[period], color_limits)
        for period, subset in period_data.items()
    }
    print(f"\nBaseline: {data['baseline_path']}")
    for period, subset in period_data.items():
        print(f"\n{period_label(subset['years'])}")
        for band in data["bands"]:
            print(f"\nArea-weighted time-mean delta {band} surface DRE (W m-2):")
            print(tables[period][band]["matrix"].to_string(float_format=lambda value: f"{value:+.8f}"))
            for path in paths[period][band].values():
                print(f"Saved: {path}")
    return {
        "data": data, "period_data": period_data, "tables": tables,
        "paths": paths, "color_limits": color_limits,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--project-root", type=Path,
        help="Project directory containing data_dre/, or data_dre itself",
    )
    period_selection = parser.add_mutually_exclusive_group()
    period_selection.add_argument(
        "--periods", choices=tuple(PERIODS), nargs="+",
        help="Periods to generate (default: near_term long_term)",
    )
    period_selection.add_argument(
        "--years", type=int, nargs="+",
        help="Override periods with a custom snapshot-year time mean",
    )
    parser.add_argument(
        "--bands", type=str.upper, choices=BANDS, nargs="+", default=BANDS,
        help="Surface radiation bands (default: SW LW)",
    )
    args = parser.parse_args()
    main(args.project_root, args.years, args.bands, args.periods)
