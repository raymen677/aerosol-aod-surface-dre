"""Conservative spherical regridding for regular latitude/longitude grids.

The validation workflows use this module to aggregate fine-resolution CERES,
MODIS, and MERRA-2 fields to the native GEOS-Chem grid.  Source and target
cell boundaries are intersected explicitly, so a fine cell crossing a 4 x 5
degree model boundary is split between the affected target cells rather than
assigned by its centre.
"""
from __future__ import annotations

import numpy as np
import xarray as xr

from validation_common import normalize_longitudes


def _validate_centers(values: np.ndarray, label: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"{label} coordinates must be a finite one-dimensional array")
    return values


def latitude_bounds(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Infer latitude cell bounds and return them with the centre sort order.

    A global centre-defined grid is reconstructed from the south-pole boundary.
    This exactly recovers the GEOS-Chem 4 x 5 grid's 2-degree polar boxes.  A
    midpoint fallback handles grids such as MERRA-2 that include centres at the
    geographic poles (and therefore have half-width endpoint cells).
    """
    centers = _validate_centers(centers, "Latitude")
    order = np.argsort(centers)
    sorted_centers = centers[order]
    if np.any(np.diff(sorted_centers) <= 0.0):
        raise ValueError("Latitude coordinates must be unique")

    reconstructed = np.empty(sorted_centers.size + 1, dtype=float)
    reconstructed[0] = -90.0
    for index, center in enumerate(sorted_centers):
        reconstructed[index + 1] = 2.0 * center - reconstructed[index]
    is_global = (
        np.isclose(reconstructed[-1], 90.0, atol=1.0e-6)
        and np.all(np.diff(reconstructed) > 0.0)
        and np.all(sorted_centers > reconstructed[:-1])
        and np.all(sorted_centers < reconstructed[1:])
    )
    if is_global:
        reconstructed[0], reconstructed[-1] = -90.0, 90.0
        return reconstructed, order

    bounds = np.empty(sorted_centers.size + 1, dtype=float)
    if sorted_centers.size == 1:
        bounds[:] = (-90.0, 90.0)
    else:
        bounds[1:-1] = 0.5 * (sorted_centers[:-1] + sorted_centers[1:])
        bounds[0] = sorted_centers[0] - (bounds[1] - sorted_centers[0])
        bounds[-1] = sorted_centers[-1] + (sorted_centers[-1] - bounds[-2])
        bounds = np.clip(bounds, -90.0, 90.0)
    if np.any(np.diff(bounds) <= 0.0):
        raise ValueError("Could not infer valid latitude bounds")
    return bounds, order


def periodic_longitude_intervals(
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return continuous periodic cell intervals and the centre sort order."""
    centers = _validate_centers(centers, "Longitude")
    wrapped = np.mod(centers, 360.0)
    order = np.argsort(wrapped)
    sorted_centers = wrapped[order]
    if np.any(np.diff(sorted_centers) <= 1.0e-10):
        raise ValueError("Longitude coordinates must be unique modulo 360 degrees")

    edges = np.empty(sorted_centers.size + 1, dtype=float)
    if sorted_centers.size == 1:
        edges[:] = (sorted_centers[0] - 180.0, sorted_centers[0] + 180.0)
    else:
        edges[0] = 0.5 * (sorted_centers[-1] - 360.0 + sorted_centers[0])
        edges[1:-1] = 0.5 * (sorted_centers[:-1] + sorted_centers[1:])
        edges[-1] = edges[0] + 360.0
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("Could not infer valid periodic longitude bounds")
    return edges, order


def latitude_overlap_matrix(
    source_lat: np.ndarray,
    target_lat: np.ndarray,
    *,
    target_edges: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return spherical meridional overlaps and complete target factors."""
    source_bounds, source_order = latitude_bounds(source_lat)
    target_lat = _validate_centers(target_lat, "Target latitude")

    if target_edges is None:
        target_bounds, target_order = latitude_bounds(target_lat)
    else:
        target_edges = np.asarray(target_edges, dtype=float)
        if target_edges.ndim != 1 or target_edges.size != target_lat.size + 1:
            raise ValueError("target_edges must have one more element than target_lat")
        if np.any(np.diff(target_edges) <= 0.0):
            raise ValueError("target_edges must be strictly increasing")
        target_order = np.argsort(target_lat)
        if not np.array_equal(target_order, np.arange(target_lat.size)):
            raise ValueError("Explicit target latitude edges require increasing target_lat")
        target_bounds = target_edges

    sorted_overlap = np.zeros((target_order.size, source_order.size), dtype=float)
    for target_index in range(target_order.size):
        south = np.maximum(target_bounds[target_index], source_bounds[:-1])
        north = np.minimum(target_bounds[target_index + 1], source_bounds[1:])
        good = north > south
        sorted_overlap[target_index, good] = (
            np.sin(np.deg2rad(north[good])) - np.sin(np.deg2rad(south[good]))
        )

    overlap = np.zeros_like(sorted_overlap)
    overlap[np.ix_(target_order, source_order)] = sorted_overlap
    target_factor_sorted = (
        np.sin(np.deg2rad(target_bounds[1:]))
        - np.sin(np.deg2rad(target_bounds[:-1]))
    )
    target_factor = np.empty_like(target_factor_sorted)
    target_factor[target_order] = target_factor_sorted
    return overlap, target_factor


def longitude_overlap_matrix(
    source_lon: np.ndarray,
    target_lon: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return periodic zonal overlap widths and target widths in radians."""
    source_edges, source_order = periodic_longitude_intervals(source_lon)
    target_edges, target_order = periodic_longitude_intervals(target_lon)
    sorted_overlap = np.zeros((target_order.size, source_order.size), dtype=float)

    for target_index in range(target_order.size):
        target_west = target_edges[target_index]
        target_east = target_edges[target_index + 1]
        for source_index in range(source_order.size):
            source_west = source_edges[source_index]
            source_east = source_edges[source_index + 1]
            overlap_degrees = 0.0
            for shift in (-360.0, 0.0, 360.0):
                overlap_degrees += max(
                    0.0,
                    min(target_east, source_east + shift)
                    - max(target_west, source_west + shift),
                )
            sorted_overlap[target_index, source_index] = np.deg2rad(overlap_degrees)

    overlap = np.zeros_like(sorted_overlap)
    overlap[np.ix_(target_order, source_order)] = sorted_overlap
    target_width_sorted = np.deg2rad(np.diff(target_edges))
    target_width = np.empty_like(target_width_sorted)
    target_width[target_order] = target_width_sorted
    return overlap, target_width


def grid_cell_area_weights(
    latitude: np.ndarray,
    longitude: np.ndarray,
    *,
    latitude_edges: np.ndarray | None = None,
) -> np.ndarray:
    """Return exact spherical target-cell areas on a unit sphere."""
    _, lat_factor = latitude_overlap_matrix(
        latitude,
        latitude,
        target_edges=latitude_edges,
    )
    _, lon_width = longitude_overlap_matrix(longitude, longitude)
    return lat_factor[:, None] * lon_width[None, :]


def conservative_area_average(
    native: xr.DataArray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
    *,
    target_lat_edges: np.ndarray | None = None,
    field_name: str | None = None,
    coverage_name: str | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Conservatively aggregate a regular lat/lon field to a target grid.

    All dimensions other than ``lat`` and ``lon`` are preserved (for these
    validations the optional leading dimension is ``time``).  Missing source
    values are omitted from the area-weighted numerator, and the second return
    value gives finite source area divided by full target-cell area.
    """
    if "lat" not in native.dims or "lon" not in native.dims:
        raise ValueError("Native field must have lat and lon dimensions")

    leading_dims = [dim for dim in native.dims if dim not in {"lat", "lon"}]
    ordered = native.transpose(*leading_dims, "lat", "lon")
    values = np.asarray(ordered.values, dtype=float)
    source_lat = np.asarray(ordered.lat.values, dtype=float)
    source_lon = np.asarray(ordered.lon.values, dtype=float)
    target_lat = np.asarray(target_lat, dtype=float)
    target_lon = normalize_longitudes(target_lon)

    lat_overlap, target_lat_factor = latitude_overlap_matrix(
        source_lat,
        target_lat,
        target_edges=target_lat_edges,
    )
    lon_overlap, target_lon_width = longitude_overlap_matrix(source_lon, target_lon)
    target_area = target_lat_factor[:, None] * target_lon_width[None, :]

    leading_shape = values.shape[:-2]
    flat_values = values.reshape((-1, source_lat.size, source_lon.size))
    means = np.full((flat_values.shape[0], target_lat.size, target_lon.size), np.nan)
    coverages = np.zeros_like(means)

    for field_index, field in enumerate(flat_values):
        finite = np.isfinite(field)
        finite_area = lat_overlap @ finite.astype(float) @ lon_overlap.T
        weighted_sum = lat_overlap @ np.where(finite, field, 0.0) @ lon_overlap.T
        np.divide(
            weighted_sum,
            finite_area,
            out=means[field_index],
            where=finite_area > 0.0,
        )
        np.divide(
            finite_area,
            target_area,
            out=coverages[field_index],
            where=target_area > 0.0,
        )
    coverages = np.clip(coverages, 0.0, 1.0)

    output_shape = (*leading_shape, target_lat.size, target_lon.size)
    output_dims = (*leading_dims, "lat", "lon")
    coords: dict[str, object] = {
        dim: ordered.coords[dim] for dim in leading_dims if dim in ordered.coords
    }
    coords.update({"lat": target_lat, "lon": target_lon})

    field_da = xr.DataArray(
        means.reshape(output_shape),
        dims=output_dims,
        coords=coords,
        name=field_name or f"{native.name or 'field'}_on_target_grid",
        attrs={
            "spatial_aggregation": "exact spherical-area conservative average",
        },
    )
    coverage_da = xr.DataArray(
        coverages.reshape(output_shape),
        dims=output_dims,
        coords=coords,
        name=coverage_name or f"{native.name or 'field'}_finite_area_fraction",
        attrs={
            "long_name": "finite source overlap area divided by full target grid-cell area",
        },
    )
    return field_da, coverage_da


def cosine_weights(latitude, longitude):
    """Relative weights for statistical summaries on the GEOS-Chem grid."""
    lat = np.asarray(latitude, dtype=float)
    return np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], (len(lat), len(longitude)))
