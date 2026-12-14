"""Create one normalized Taylor diagram for all GEOS-Chem validation datasets.

The script uses the final 4 x 5 degree, time-mean validation point tables
written by ``evaluation_aeronet.py``, ``evaluation_merra2.py``,
``evaluation_ceres.py``, and ``evaluation_modis.py``.  Eleven comparisons
are shown on a common normalized Taylor diagram:

* AERONET LAND and MAN AOD;
* MERRA-2 total AOD, dust, sea salt, organic carbon, black carbon, and sulfate;
* CERES all-sky longwave and shortwave surface fluxes; and
* MODIS AOD.

AERONET statistics are unweighted, consistent with its matched sparse 4 x 5
dataset.  MERRA-2, CERES, and MODIS statistics use the GEOS-Chem grid-cell
area weights stored in their final validation tables.  Normalization by each
observation field's standard deviation allows variables with different units
to appear in the same diagram.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


DEFAULT_YEAR = 2023
DEFAULT_OUTPUT_DIR = Path("evaluation_taylor")


@dataclass(frozen=True)
class DatasetSpec:
    """Definition of one observation/model comparison in the Taylor diagram."""

    label: str
    source_dataset: str
    path: Path
    weighting: str
    color: str
    marker: str


DATASET_LABELS = (
    "AERONET LAND",
    "AERONET MAN",
    "MERRA-2 Total AOD",
    "MERRA-2 Dust",
    "MERRA-2 Sea salt",
    "MERRA-2 Organic carbon",
    "MERRA-2 Black carbon",
    "MERRA-2 Sulfate",
    "CERES All-sky LW surface",
    "CERES All-sky SW surface",
    "MODIS AOD",
)


def default_dataset_specs(
    year: int = DEFAULT_YEAR,
    *,
    aeronet_path: Path | None = None,
    merra2_path: Path | None = None,
    ceres_path: Path | None = None,
    modis_path: Path | None = None,
) -> list[DatasetSpec]:
    """Return the eleven default comparisons and their plotting styles."""
    aeronet = aeronet_path or Path("evaluation_aeronet") / (
        f"time_mean_validation_points_{year}.csv"
    )
    merra2 = merra2_path or Path("evaluation_merra2") / (
        f"time_mean_validation_points_{year}.csv"
    )
    ceres = ceres_path or Path("evaluation_ceres") / (
        f"time_mean_validation_points_{year}.csv"
    )
    modis = modis_path or Path("evaluation_modis") / (
        f"time_mean_validation_points_{year}.csv"
    )
    return [
        DatasetSpec(
            "AERONET LAND",
            "AERONET land 4x5 matched-cell time means",
            Path(aeronet),
            "unweighted",
            "#0072B2",
            "o",
        ),
        DatasetSpec(
            "AERONET MAN",
            "AERONET MAN 4x5 matched-cell time means",
            Path(aeronet),
            "unweighted",
            "#D55E00",
            "s",
        ),
        DatasetSpec(
            "MERRA-2 Total AOD",
            "Total AOD",
            Path(merra2),
            "GEOS-Chem grid-cell area",
            "#CC79A7",
            "D",
        ),
        DatasetSpec(
            "MERRA-2 Dust",
            "Dust",
            Path(merra2),
            "GEOS-Chem grid-cell area",
            "#8C564B",
            "X",
        ),
        DatasetSpec(
            "MERRA-2 Sea salt",
            "Sea salt",
            Path(merra2),
            "GEOS-Chem grid-cell area",
            "#17BECF",
            "h",
        ),
        DatasetSpec(
            "MERRA-2 Organic carbon",
            "Organic carbon",
            Path(merra2),
            "GEOS-Chem grid-cell area",
            "#BCBD22",
            "<",
        ),
        DatasetSpec(
            "MERRA-2 Black carbon",
            "Black carbon",
            Path(merra2),
            "GEOS-Chem grid-cell area",
            "#4D4D4D",
            ">",
        ),
        DatasetSpec(
            "MERRA-2 Sulfate",
            "Sulfate",
            Path(merra2),
            "GEOS-Chem grid-cell area",
            "#9467BD",
            "*",
        ),
        DatasetSpec(
            "CERES All-sky LW surface",
            "All-sky LW surface",
            Path(ceres),
            "GEOS-Chem grid-cell area",
            "#E69F00",
            "^",
        ),
        DatasetSpec(
            "CERES All-sky SW surface",
            "All-sky SW surface",
            Path(ceres),
            "GEOS-Chem grid-cell area",
            "#009E73",
            "v",
        ),
        DatasetSpec(
            "MODIS AOD",
            "MODIS AOD",
            Path(modis),
            "GEOS-Chem grid-cell area",
            "#56B4E9",
            "P",
        ),
    ]


def calculate_taylor_statistics(
    observation: np.ndarray | pd.Series,
    model: np.ndarray | pd.Series,
    weights: np.ndarray | pd.Series | None = None,
) -> dict[str, float | int]:
    """Calculate weighted or unweighted normalized Taylor statistics.

    Population standard deviations (weighted population definitions when
    weights are supplied) are used.  Rows with non-finite values, non-finite
    weights, or non-positive weights are excluded.
    """
    obs = np.asarray(observation, dtype=float).ravel()
    mod = np.asarray(model, dtype=float).ravel()
    if obs.size != mod.size:
        raise ValueError("observation and model must have equal size")

    if weights is None:
        weight = np.ones(obs.size, dtype=float)
    else:
        weight = np.asarray(weights, dtype=float).ravel()
        if weight.size != obs.size:
            raise ValueError("weights must have the same size as observation and model")

    good = np.isfinite(obs) & np.isfinite(mod) & np.isfinite(weight) & (weight > 0.0)
    obs = obs[good]
    mod = mod[good]
    weight = weight[good]
    n = int(obs.size)
    result: dict[str, float | int] = {
        "N": n,
        "obs_mean": np.nan,
        "model_mean": np.nan,
        "obs_std": np.nan,
        "model_std": np.nan,
        "correlation": np.nan,
        "centered_rmse": np.nan,
        "normalized_model_std": np.nan,
        "normalized_centered_rmse": np.nan,
    }
    if n == 0:
        return result

    weight_sum = float(np.sum(weight))
    obs_mean = float(np.sum(weight * obs) / weight_sum)
    model_mean = float(np.sum(weight * mod) / weight_sum)
    obs_anomaly = obs - obs_mean
    model_anomaly = mod - model_mean
    obs_std = float(np.sqrt(np.sum(weight * obs_anomaly**2) / weight_sum))
    model_std = float(np.sqrt(np.sum(weight * model_anomaly**2) / weight_sum))
    centered_rmse = float(
        np.sqrt(np.sum(weight * (model_anomaly - obs_anomaly) ** 2) / weight_sum)
    )
    result.update({
        "obs_mean": obs_mean,
        "model_mean": model_mean,
        "obs_std": obs_std,
        "model_std": model_std,
        "centered_rmse": centered_rmse,
    })

    if obs_std > 0.0 and model_std > 0.0:
        covariance = float(np.sum(weight * obs_anomaly * model_anomaly) / weight_sum)
        correlation = float(np.clip(covariance / (obs_std * model_std), -1.0, 1.0))
        result["correlation"] = correlation
        result["normalized_model_std"] = model_std / obs_std
        result["normalized_centered_rmse"] = centered_rmse / obs_std
    elif obs_std > 0.0 and model_std == 0.0:
        # A constant model has zero correlation by convention in this output.
        result["correlation"] = 0.0
        result["normalized_model_std"] = 0.0
        result["normalized_centered_rmse"] = centered_rmse / obs_std
    return result


def read_validation_dataset(spec: DatasetSpec) -> pd.DataFrame:
    """Read, select, and validate one final time-mean dataset."""
    path = Path(spec.path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Taylor input table not found: {path}. Run the corresponding "
            "evaluation script first."
        )
    table = pd.read_csv(path)
    required = {"dataset", "obs", "model"}
    if spec.weighting != "unweighted":
        required.add("area_weight")
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    table = table.loc[table["dataset"].astype(str) == spec.source_dataset].copy()
    if table.empty:
        available = sorted(pd.read_csv(path, usecols=["dataset"])["dataset"].dropna().unique())
        raise ValueError(
            f"Dataset {spec.source_dataset!r} was not found in {path}; "
            f"available datasets: {available}"
        )

    numeric_columns = ["obs", "model"]
    if spec.weighting != "unweighted":
        numeric_columns.append("area_weight")
    for column in numeric_columns:
        table[column] = pd.to_numeric(table[column], errors="coerce")

    finite = np.isfinite(table["obs"].to_numpy(float)) & np.isfinite(
        table["model"].to_numpy(float)
    )
    if spec.weighting != "unweighted":
        area_weight = table["area_weight"].to_numpy(float)
        finite &= np.isfinite(area_weight) & (area_weight > 0.0)
    table = table.loc[finite].copy().reset_index(drop=True)
    if table.empty:
        raise ValueError(f"No valid observation/model pairs found for {spec.label} in {path}")
    return table


def build_summary(
    datasets: Sequence[tuple[DatasetSpec, pd.DataFrame]],
) -> pd.DataFrame:
    """Build the complete CSV-ready Taylor-statistics summary."""
    rows: list[dict[str, float | int | str]] = []
    for spec, table in datasets:
        weights = (
            table["area_weight"] if spec.weighting != "unweighted" else None
        )
        stats = calculate_taylor_statistics(table["obs"], table["model"], weights)
        row: dict[str, float | int | str] = {
            "dataset": spec.label,
            "source_dataset": spec.source_dataset,
            "weighting": spec.weighting,
            "source_file": str(spec.path),
            **stats,
        }
        if "valid_month_count" in table.columns:
            valid_months = pd.to_numeric(table["valid_month_count"], errors="coerce")
            finite_months = valid_months[np.isfinite(valid_months)]
            if not finite_months.empty:
                row["mean_valid_month_count"] = float(finite_months.mean())
                row["minimum_valid_month_count"] = int(finite_months.min())
                row["maximum_valid_month_count"] = int(finite_months.max())
        rows.append(row)
    return pd.DataFrame(rows)


def _format_axis_value(value: float) -> str:
    """Format a compact numeric tick/annotation for publication figures."""
    if np.isclose(value, 0.0):
        return "0"
    if np.isclose(value, 1.0):
        return "1"
    if value < 1.0:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _add_correlation_axis(ax: plt.Axes, theta_max: float) -> None:
    """Draw a clean correlation scale on the outer edge of the polar axes."""
    correlations = np.array(
        [1.0, 0.99, 0.95, 0.90, 0.80, 0.60, 0.40, 0.0, -0.4, -0.8, -1.0]
    )
    correlations = correlations[correlations >= np.cos(theta_max) - 1.0e-12]
    angles = np.arccos(correlations)
    ax.set_xticks(angles)
    ax.set_xticklabels([f"{value:g}" for value in correlations])
    ax.tick_params(axis="x", pad=6, length=0, colors="#3B3B3B", labelsize=8.5)


def plot_taylor_diagram(
    summary: pd.DataFrame,
    specs: Sequence[DatasetSpec],
    output_stem: Path,
    *,
    title: str,
) -> None:
    """Save a publication-ready normalized Taylor diagram as PNG and PDF.

    The plot is deliberately restrained: a colour-blind-safe palette, a compact
    legend, light major guides, and a separate key for the physical
    meaning of marker shape.  The PDF is vector output; the PNG is provided at
    600 dpi for raster-only workflows.
    """
    if summary.empty:
        raise ValueError("Cannot plot an empty Taylor-statistics summary")

    finite_corr = pd.to_numeric(summary["correlation"], errors="coerce").to_numpy()
    finite_radius = pd.to_numeric(
        summary["normalized_model_std"], errors="coerce"
    ).to_numpy()
    finite = np.isfinite(finite_corr) & np.isfinite(finite_radius)
    if not np.any(finite):
        raise ValueError("No datasets have finite Taylor coordinates")

    theta_max = float(np.pi if np.nanmin(finite_corr[finite]) < 0.0 else np.pi / 2.0)
    max_radius = max(1.55, float(np.nanmax(finite_radius[finite]) * 1.12))
    styles = {spec.label: spec for spec in specs}

    # Nature-style defaults: modest text, no heavy boxes, and editable PDF text.
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 8.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.2,
        "axes.linewidth": 0.7,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(7.2, 4.9), dpi=150)
    # The diagram occupies the left ~60%; the right column is a clean key.
    ax = fig.add_axes((0.075, 0.145, 0.565, 0.735), projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_thetamin(0.0)
    ax.set_thetamax(np.degrees(theta_max))
    ax.set_ylim(0.0, max_radius)
    ax.set_facecolor("white")

    theta = np.linspace(0.0, theta_max, 600)
    radius = np.linspace(0.0, max_radius, 600)
    theta_grid, radius_grid = np.meshgrid(theta, radius)
    normalized_crmse = np.sqrt(
        1.0 + radius_grid**2 - 2.0 * radius_grid * np.cos(theta_grid)
    )

    # Centered-RMSE contours are the main diagnostic in a Taylor diagram.
    contour_max = float(np.nanmax(normalized_crmse))
    contour_start = 0.2
    contour_stop = min(max(1.0, contour_max * 0.84), max_radius * 1.03)
    contour_levels = np.linspace(contour_start, contour_stop, 5)
    contour = ax.contour(
        theta_grid,
        radius_grid,
        normalized_crmse,
        levels=contour_levels,
        colors="#8A8A8A",
        linewidths=0.55,
        linestyles="--",
        zorder=1,
    )
    ax.clabel(
        contour,
        inline=True,
        fontsize=7.0,
        fmt=lambda value: f"{value:.2f}",
        inline_spacing=4,
        colors="#666666",
    )

    # Observation reference: sigma_model / sigma_obs = 1.
    ax.plot(theta, np.ones_like(theta), color="#222222", lw=1.05, zorder=3)
    _add_correlation_axis(ax, theta_max)
    radius_ticks = np.arange(0.0, np.ceil(max_radius * 2.0) / 2.0 + 0.001, 0.5)
    radius_ticks = radius_ticks[radius_ticks <= max_radius + 1.0e-12]
    ax.set_yticks(radius_ticks)
    ax.set_yticklabels([_format_axis_value(value) for value in radius_ticks])
    ax.set_rlabel_position(82.0 if theta_max <= np.pi / 2.0 else 110.0)
    ax.tick_params(axis="y", pad=2, length=0, colors="#444444", labelsize=8.0)
    ax.grid(color="#C8C8C8", alpha=0.72, linewidth=0.48)
    ax.spines["polar"].set_color("#333333")
    ax.spines["polar"].set_linewidth(0.75)

    for _, row in summary.iterrows():
        label = str(row["dataset"])
        spec = styles.get(label)
        if spec is None:
            continue
        correlation = float(row["correlation"])
        radius_value = float(row["normalized_model_std"])
        if not (np.isfinite(correlation) and np.isfinite(radius_value)):
            continue
        angle = float(np.arccos(np.clip(correlation, -1.0, 1.0)))
        ax.plot(
            angle,
            radius_value,
            marker=spec.marker,
            markersize=11.0,
            color=spec.color,
            markeredgecolor="white",
            markeredgewidth=0.55,
            linestyle="none",
            zorder=7,
        )

    # Draw the observation reference star last and outside the polar clip box;
    # theta=0 lies on the lower boundary, otherwise the star is visibly cut.
    ax.plot(
        [0.0],
        [1.0],
        marker="*",
        markersize=14.0,
        color="#222222",
        markeredgecolor="white",
        markeredgewidth=0.6,
        linestyle="none",
        clip_on=False,
        zorder=12,
    )

    # Keep only the dimensionless normalized-standard-deviation label.
    fig.text(
        0.028,
        0.515,
        r"$(\sigma_\mathrm{model}/\sigma_\mathrm{obs})$",
        ha="center",
        va="center",
        rotation=90,
        fontsize=9.2,
        color="#222222",
    )

    # Right-hand key: colour encodes the dataset; marker shape identifies its
    # measurement family.  Splitting these prevents an 11-line legend from
    # dominating the plotting area.
    legend_handles = []
    legend_labels = []
    for spec in specs:
        row = summary.loc[summary["dataset"].astype(str) == spec.label]
        if row.empty:
            continue
        row = row.iloc[0]
        correlation = float(row["correlation"])
        radius_value = float(row["normalized_model_std"])
        if not (np.isfinite(correlation) and np.isfinite(radius_value)):
            continue
        legend_handles.append(
            Line2D(
                [0], [0], marker=spec.marker, linestyle="none",
                markerfacecolor=spec.color, markeredgecolor="white",
                markeredgewidth=0.65, markersize=9.0,
            )
        )
        legend_labels.append(
            f"{spec.label}\nR={correlation:.3f}"
        )

    legend = fig.legend(
        legend_handles,
        legend_labels,
        loc="upper left",
        bbox_to_anchor=(0.665, 0.885),
        ncol=1,
        fontsize=7.0,
        frameon=False,
        handletextpad=0.45,
        labelspacing=0.45,
        borderaxespad=0.0,
        handlelength=1.0,
    )
    for text in legend.get_texts():
        text.set_color("#262626")


    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_method_file(path: Path, year: int, specs: Sequence[DatasetSpec]) -> None:
    """Write a concise record of the inputs and statistical definitions."""
    lines = [
        f"Multi-dataset normalized Taylor-diagram validation for {year}",
        "",
        "Input definition:",
        "- Each input row is a final GEOS-Chem 4 x 5 degree time-mean validation cell.",
        "- AERONET LAND and MAN use month/grid-cell matched products from evaluation_aeronet.py.",
        "- MERRA-2, CERES, and MODIS use conservatively regridded final validation products.",
        "",
        "Statistics:",
        "- AERONET: unweighted across sampled matched grid cells.",
        "- MERRA-2, CERES, MODIS: weighted by GEOS-Chem spherical grid-cell area.",
        "- Standard deviations use the population definition (ddof=0).",
        "- Correlation is the weighted or unweighted Pearson correlation of anomalies.",
        "- Centered RMSE is calculated after removing each field's corresponding mean.",
        "- Diagram radius = model standard deviation / observation standard deviation.",
        "- Diagram angle = arccos(correlation).",
        "- Dashed contours = centered RMSE / observation standard deviation.",
        "- Normalization permits AOD and radiative-flux variables to share one diagram.",
        "",
        "Datasets:",
    ]
    for spec in specs:
        lines.append(
            f"- {spec.label}: source dataset={spec.source_dataset}; "
            f"weighting={spec.weighting}; file={spec.path}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument("--aeronet", type=Path, default=None)
    parser.add_argument("--merra2", type=Path, default=None)
    parser.add_argument("--ceres", type=Path, default=None)
    parser.add_argument("--modis", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--output-stem",
        type=str,
        default=None,
        help="Output filename stem inside --output-dir (default: taylor_diagram_YEAR).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = default_dataset_specs(
        args.year,
        aeronet_path=args.aeronet,
        merra2_path=args.merra2,
        ceres_path=args.ceres,
        modis_path=args.modis,
    )
    datasets = [(spec, read_validation_dataset(spec)) for spec in specs]
    summary = build_summary(datasets)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / f"taylor_statistics_{args.year}.csv"
    summary.to_csv(summary_path, index=False, float_format="%.9g")
    write_method_file(
        args.output_dir / "validation_method.txt",
        args.year,
        specs,
    )

    output_name = args.output_stem or f"taylor_diagram_{args.year}"
    output_stem = args.output_dir / output_name
    plot_taylor_diagram(
        summary,
        specs,
        output_stem,
        title=(
            f"GEOS-Chem evaluation ({args.year})"
        ),
    )

    display_columns = [
        "dataset",
        "weighting",
        "N",
        "correlation",
        "normalized_model_std",
        "normalized_centered_rmse",
    ]
    print(summary[display_columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Taylor statistics: {summary_path.resolve()}")
    print(f"Taylor diagram: {output_stem.with_suffix('.png').resolve()}")


if __name__ == "__main__":
    main()
