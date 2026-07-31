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
    scaled = (values - grid_origin) / dimensions
    nearest = np.rint(scaled)
    tolerance = 16 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(scaled))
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


__all__ = ["SpatialMosaic", "assign_spatial_mosaic", "summarize_mosaic_tiles"]
