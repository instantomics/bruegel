from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SpatialMosaic:
    tile_indices: np.ndarray
    group_indices: np.ndarray
    origin: tuple[float, float]
    tile_size: tuple[float, float]
    group_count: int

    def tile_bounds(self, tile_x: int, tile_y: int) -> tuple[float, float, float, float]:
        x_min = self.origin[0] + int(tile_x) * self.tile_size[0]
        y_min = self.origin[1] + int(tile_y) * self.tile_size[1]
        return x_min, y_min, x_min + self.tile_size[0], y_min + self.tile_size[1]


@dataclass(frozen=True, slots=True)
class SpatialMosaicPartition:
    group_labels: np.ndarray
    tile_indices: np.ndarray
    origin: tuple[float, float]
    included_items: np.ndarray
    tile_ids: tuple[str, ...]


def assign_spatial_mosaic(
    coordinates,
    *,
    tile_size: float | Sequence[float],
    group_count: int = 3,
    origin: Sequence[float] = (0.0, 0.0),
) -> SpatialMosaic:
    """Assign physical coordinates to fixed tiles and diagonal mosaic groups."""

    values = np.asarray(coordinates, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("coordinates must have shape [items, 2]")
    if not np.isfinite(values).all():
        raise ValueError("coordinates must be finite")
    dimensions = _tile_size(tile_size)
    grid_origin = _origin(origin)
    if isinstance(group_count, bool) or not isinstance(group_count, (int, np.integer)):
        raise TypeError("group_count must be an integer")
    group_count = int(group_count)
    if group_count < 1:
        raise ValueError("group_count must be positive")
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = (values - grid_origin) / dimensions
    max_index = np.iinfo(np.int64).max
    if not np.isfinite(scaled).all() or np.any(np.abs(scaled) > max_index):
        raise ValueError("tile indices exceed the supported integer range")
    nearest = np.rint(scaled)
    subtraction_scale = np.maximum(np.abs(values), np.abs(grid_origin))
    tolerance = 16 * np.finfo(np.float64).eps * np.maximum(1.0, subtraction_scale) / dimensions
    scaled = np.where(np.abs(scaled - nearest) <= tolerance, nearest, scaled)
    tile_indices = np.floor(scaled).astype(np.int64)
    group_indices = np.mod(tile_indices[:, 0] + tile_indices[:, 1], group_count)
    tile_indices.setflags(write=False)
    group_indices.setflags(write=False)
    return SpatialMosaic(
        tile_indices=tile_indices,
        group_indices=group_indices,
        origin=grid_origin,
        tile_size=dimensions,
        group_count=group_count,
    )


def summarize_mosaic_tiles(mosaic: SpatialMosaic) -> np.ndarray:
    """Return sorted tile x/y, mosaic group, and item count rows."""

    if not isinstance(mosaic, SpatialMosaic):
        raise TypeError("mosaic must be a SpatialMosaic")
    if len(mosaic.tile_indices) == 0:
        return np.empty((0, 4), dtype=np.int64)
    tiles, counts = np.unique(mosaic.tile_indices, axis=0, return_counts=True)
    groups = np.mod(tiles[:, 0] + tiles[:, 1], mosaic.group_count)
    return np.column_stack((tiles, groups, counts)).astype(np.int64, copy=False)


def partition_spatial_mosaic(
    coordinates,
    *,
    tile_size: float | Sequence[float],
    group_names: Sequence[str],
    sections: Sequence[str],
    min_items_per_tile: int,
) -> SpatialMosaicPartition:
    """Label physical tiles and exclude tiles below a shared size threshold."""

    values = np.asarray(coordinates, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError("coordinates must have shape [items, 2] and not be empty")
    names = tuple(group_names)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("group_names must contain non-empty strings")
    if len(names) != len(set(names)):
        raise ValueError("group_names must be unique")
    section_values = tuple(sections)
    if len(section_values) != len(values) or any(not value for value in section_values):
        raise ValueError("sections must align to coordinates")
    if isinstance(min_items_per_tile, bool) or min_items_per_tile < 1:
        raise ValueError("min_items_per_tile must be positive")

    origin = tuple(float(value) for value in values.min(axis=0))
    mosaic = assign_spatial_mosaic(
        values,
        tile_size=tile_size,
        group_count=len(names),
        origin=origin,
    )
    labels = np.asarray(names)[mosaic.group_indices]
    tile_ids = tuple(
        f"{section}--tile-{int(tile[0])}-{int(tile[1])}"
        for section, tile in zip(section_values, mosaic.tile_indices, strict=True)
    )
    counts: dict[str, int] = {}
    for tile_id in tile_ids:
        counts[tile_id] = counts.get(tile_id, 0) + 1
    included = np.asarray(
        [counts[tile_id] >= min_items_per_tile for tile_id in tile_ids],
        dtype=np.bool_,
    )
    labels.setflags(write=False)
    included.setflags(write=False)
    return SpatialMosaicPartition(
        group_labels=labels,
        tile_indices=mosaic.tile_indices,
        origin=origin,
        included_items=included,
        tile_ids=tile_ids,
    )


def _tile_size(value: float | Sequence[float]) -> tuple[float, float]:
    values = np.asarray(value, dtype=np.float64)
    if values.ndim == 0:
        values = np.repeat(values, 2)
    if values.shape != (2,) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("tile_size must contain one or two positive finite values")
    return float(values[0]), float(values[1])


def _origin(value: Sequence[float]) -> tuple[float, float]:
    values = np.asarray(value, dtype=np.float64)
    if values.shape != (2,) or not np.isfinite(values).all():
        raise ValueError("origin must contain two finite values")
    return float(values[0]), float(values[1])


__all__ = [
    "SpatialMosaic",
    "SpatialMosaicPartition",
    "assign_spatial_mosaic",
    "partition_spatial_mosaic",
    "summarize_mosaic_tiles",
]
