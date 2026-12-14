"""Shared Robinson-map rendering for all geographic figures in this project.

The implementation follows ``evaluation/validation_common.py``: GEOS-Chem
4 x 5 fields are drawn from their exact cell edges with ``pcolormesh`` rather
than treating cell centres as corners or using display-sized scatter markers.
Figure 1 can additionally request a smooth, display-only interpolation to a
finer grid without changing the underlying model data.
"""

from __future__ import annotations

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap, ListedColormap


FIELD_CMAP = LinearSegmentedColormap.from_list(
    "aod_field",
    ["#FFF7EC", "#FDD49E", "#FC8D59", "#D7301F", "#7F0000"],
    N=256,
)
BIAS_CMAP = LinearSegmentedColormap.from_list(
    "aod_bias",
    ["#2166AC", "#67A9CF", "#D1E5F0", "#F7F7F7", "#FDDBC7", "#EF8A62", "#B2182B"],
    N=256,
)

# ECMWF/CAMS aerosol optical-depth colours transcribed from the supplied
# aerosol-forecast legend.  The low-value under-range is intentionally white
# so that clean background regions remain readable against the basemap.
ECMWF_AOD_COLORS = (
    "#D2D6EA",
    "#A7AED6",
    "#8791BE",
    "#A2A790",
    "#BDBC64",
    "#D7D138",
    "#F2E60A",
    "#F3C509",
    "#F5A407",
    "#F78305",
    "#F86104",
    "#FA4002",
    "#FC1F00",
    "#FE0000",
)
ECMWF_AOD_CMAP = ListedColormap(ECMWF_AOD_COLORS, name="ecmwf_cams_aod")
ECMWF_AOD_CMAP.set_under("#FFFFFF")
ECMWF_AOD_CMAP.set_over("#FF0000")
# CAMS/ECMWF legend thresholds (14 colour intervals, plus under/over ranges).
ECMWF_AOD_BOUNDARIES = np.array(
    [0.10, 0.16, 0.23, 0.29, 0.36, 0.42, 0.49, 0.55, 0.61, 0.68, 0.74, 0.81, 0.87, 0.94, 3.00],
    dtype=float,
)
ECMWF_AOD_TICKS = ECMWF_AOD_BOUNDARIES.copy()

# Canonical GEOS-Chem global 4 x 5 grid.  Polar latitude boxes are 2 degrees
# wide and interior boxes are 4 degrees wide.  The longitude cell centred at
# -180 degrees crosses the map seam, hence the first edge is -182.5 degrees.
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


def set_spatial_style() -> None:
    """Apply the compact publication style used by the evaluation maps."""
    mpl.rcParams.update(
        {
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
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _as_model_4x5_array(field: xr.DataArray) -> np.ndarray:
    """Validate and return a latitude-by-longitude GEOS-Chem 4 x 5 array."""
    if "lat" not in field.dims or "lon" not in field.dims:
        raise ValueError(f"Spatial field must have lat/lon dimensions; found {field.dims}.")
    extra_dims = [dim for dim in field.dims if dim not in {"lat", "lon"}]
    if extra_dims:
        raise ValueError(
            f"Spatial field must be two-dimensional after aggregation; extra dimensions: {extra_dims}."
        )

    arranged = field.transpose("lat", "lon")
    lat = np.asarray(arranged["lat"].values, dtype=float)
    lon = np.asarray(arranged["lon"].values, dtype=float)
    if not np.allclose(lat, MODEL_4X5_LAT, rtol=0.0, atol=1.0e-8):
        raise ValueError("Latitude coordinates do not match the canonical GEOS-Chem 4 x 5 grid.")
    if not np.allclose(lon, MODEL_4X5_LON, rtol=0.0, atol=1.0e-8):
        raise ValueError("Longitude coordinates do not match the canonical GEOS-Chem 4 x 5 grid.")
    return np.asarray(arranged.values, dtype=float)


def _interpolate_model_4x5_field(
    field: xr.DataArray,
    display_resolution: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate a model field to a finer regular grid for display only.

    The input remains the canonical 4 x 5 GEOS-Chem field.  The returned grid
    is bilinearly interpolated in latitude/longitude and is not intended to
    add physical information to the model output.
    """
    if not np.isfinite(display_resolution) or display_resolution <= 0.0:
        raise ValueError("display_resolution must be a positive finite number.")
    n_lon_float = 360.0 / display_resolution
    n_lat_float = 178.0 / display_resolution
    n_lon = int(round(n_lon_float))
    n_lat_intervals = int(round(n_lat_float))
    if not np.isclose(n_lon_float, n_lon) or not np.isclose(n_lat_float, n_lat_intervals):
        raise ValueError("display_resolution must divide 360 and 178 degrees exactly.")

    values = _as_model_4x5_array(field)
    # Add the first longitude column at 180 degrees so interpolation remains
    # periodic across the Robinson projection seam.  This is implemented with
    # NumPy rather than xarray.interp so the plotting script does not require
    # SciPy merely for display resampling.
    periodic_values = np.concatenate([values, values[:, :1]], axis=1)
    periodic_lon = np.concatenate([MODEL_4X5_LON, [180.0]])

    target_lon = np.linspace(-180.0, 180.0 - display_resolution, n_lon)
    target_lat = np.linspace(-89.0, 89.0, n_lat_intervals + 1)
    along_lon = np.vstack(
        [np.interp(target_lon, periodic_lon, row) for row in periodic_values]
    )
    fine_values = np.column_stack(
        [np.interp(target_lat, MODEL_4X5_LAT, along_lon[:, column])
         for column in range(target_lon.size)]
    )

    lon_edges = np.concatenate(
        [target_lon - display_resolution / 2.0, [target_lon[-1] + display_resolution / 2.0]]
    )
    lat_edges = np.empty(target_lat.size + 1, dtype=float)
    lat_edges[0] = -90.0
    lat_edges[-1] = 90.0
    lat_edges[1:-1] = 0.5 * (target_lat[:-1] + target_lat[1:])
    return lon_edges, lat_edges, np.ma.masked_invalid(fine_values)


def setup_robinson_axis(
    ax,
    *,
    show_borders: bool = False,
    grid_spacing: tuple[float, float] = (60.0, 30.0),
) -> None:
    """Apply Robinson coastlines, optional borders, gridlines, and frame."""
    ax.set_global()
    try:
        ax.add_feature(
            cfeature.LAND.with_scale("110m"),
            facecolor="#F2F2F2",
            edgecolor="none",
            zorder=0,
        )
        ax.coastlines(
            resolution="110m",
            linewidth=0.38,
            color="#303030",
            zorder=4,
        )
        if show_borders:
            ax.add_feature(
                cfeature.BORDERS.with_scale("110m"),
                edgecolor="#555555",
                linewidth=0.22,
                alpha=0.70,
                zorder=4,
            )
    except Exception:
        # Map data should still render if Natural Earth features are unavailable.
        pass
    x_step, y_step = grid_spacing
    ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,
        xlocs=np.arange(-180, 181, x_step),
        ylocs=np.arange(-90, 91, y_step),
        linewidth=0.25,
        color="#777777",
        alpha=0.35,
        linestyle=(0, (2, 2)),
        zorder=1,
    )
    try:
        ax.spines["geo"].set_linewidth(0.55)
        ax.spines["geo"].set_edgecolor("#333333")
    except Exception:
        pass


def plot_model_4x5_field(
    ax,
    field: xr.DataArray,
    *,
    cmap,
    norm,
    display_resolution: float | None = None,
):
    """Draw a GEOS-Chem field with exact cells or a finer display grid.

    ``display_resolution`` is intentionally opt-in so existing figures keep
    their exact-cell rendering.  Figure 1 uses 1 degree only to reduce visible
    blockiness in the exported spatial map.
    """
    if display_resolution is None:
        values = np.ma.masked_invalid(_as_model_4x5_array(field))
        lon_edges = MODEL_4X5_LON_EDGES
        lat_edges = MODEL_4X5_LAT_EDGES
        edgecolors = (1.0, 1.0, 1.0, 0.24)
        linewidth = 0.10
    else:
        lon_edges, lat_edges, values = _interpolate_model_4x5_field(field, display_resolution)
        edgecolors = "none"
        linewidth = 0.0

    return ax.pcolormesh(
        lon_edges,
        lat_edges,
        values,
        shading="flat",
        cmap=cmap,
        norm=norm,
        transform=ccrs.PlateCarree(),
        edgecolors=edgecolors,
        linewidth=linewidth,
        antialiased=True,
        alpha=0.98,
        rasterized=True,
        zorder=3,
    )


def style_colorbar(colorbar) -> None:
    """Match colorbar ticks and outline to the evaluation spatial figures."""
    colorbar.ax.tick_params(direction="in", length=2.5, width=0.55, pad=2)
    colorbar.outline.set_linewidth(0.55)
