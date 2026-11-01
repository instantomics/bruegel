"""Histological zones: which zone, and so which transcript panel, applies at a point.

Zones may overlap; the smallest zone containing a point wins, so a rough background zone can
enclose finer ones. Points in no zone belong to no zone and fall back to the active panel.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry

from .annotation_projects import ZONE_FIELD


@dataclass(frozen=True)
class ZoneIndex:
    vocabulary: tuple[str, ...]
    # Zone polygons from smallest to largest, with their vocabulary positions.
    geometries: tuple[BaseGeometry, ...]
    positions: tuple[int, ...]
    revision: str

    def zone_of_points(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vocabulary position of each point's zone, -1 outside every zone."""
        result = np.full(len(xs), -1, dtype=np.int16)
        for geometry, position in zip(self.geometries, self.positions, strict=True):
            left, bottom, right, top = geometry.bounds
            candidates = np.flatnonzero(
                (result < 0) & (xs >= left) & (xs <= right) & (ys >= bottom) & (ys <= top)
            )
            if len(candidates):
                inside = shapely.intersects_xy(geometry, xs[candidates], ys[candidates])
                result[candidates[inside]] = position
        return result

    def zone_at(self, x: float, y: float) -> str | None:
        position = int(self.zone_of_points(np.asarray([x]), np.asarray([y]))[0])
        return self.vocabulary[position] if position >= 0 else None

    def zone_of_cell(self, geometry: BaseGeometry) -> str | None:
        """The zone at the cell's centroid, or at an interior point when the centroid is outside."""
        point = geometry.centroid
        if not geometry.contains(point):
            point = geometry.representative_point()
        return self.zone_at(point.x, point.y)


def build_zone_index(geojson: Mapping[str, Any], vocabulary: list[str], revision: str) -> ZoneIndex:
    """Index the zone polygons; features without a known zone value are not zones yet."""
    zones: list[tuple[float, BaseGeometry, int]] = []
    for feature in geojson.get("features", []):
        value = (feature.get("properties") or {}).get(ZONE_FIELD)
        if value not in vocabulary:
            continue
        geometry = shape(feature["geometry"])
        if not isinstance(geometry, (Polygon, MultiPolygon)) or geometry.is_empty:
            continue
        shapely.prepare(geometry)
        zones.append((geometry.area, geometry, vocabulary.index(value)))
    zones.sort(key=lambda item: item[0])
    return ZoneIndex(
        vocabulary=tuple(vocabulary),
        geometries=tuple(item[1] for item in zones),
        positions=tuple(item[2] for item in zones),
        revision=revision,
    )
