from __future__ import annotations

import json
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiPolygon, Polygon, shape


ANNOTATION_METADATA = (
    "classification",
    "instance_id",
    "confidence",
    "completeness",
    "orientation",
    "annotator",
    "review_status",
    "annotation_source",
)
RASTER_COLUMNS = (
    "bin_id",
    *ANNOTATION_METADATA,
    "coverage_fraction",
    "signed_boundary_distance",
)


@dataclass(frozen=True)
class QuPathAnnotation:
    """One validated QuPath polygon and its source annotation metadata."""

    geometry: Polygon | MultiPolygon
    classification: str
    instance_id: str
    confidence: Any
    completeness: Any
    orientation: str
    annotator: str
    review_status: str
    annotation_source: str

    def metadata(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in ANNOTATION_METADATA}


def read_qupath_geojson(path: str | Path) -> tuple[QuPathAnnotation, ...]:
    """Read and validate polygon annotations exported as QuPath GeoJSON."""

    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return validate_qupath_geojson(payload)


def validate_qupath_geojson(payload: Mapping[str, Any]) -> tuple[QuPathAnnotation, ...]:
    """Validate a GeoJSON FeatureCollection against the annotation contract."""

    if not isinstance(payload, Mapping) or payload.get("type") != "FeatureCollection":
        raise ValueError("QuPath GeoJSON must be a FeatureCollection")
    features = payload.get("features")
    if not isinstance(features, list):
        raise ValueError("GeoJSON FeatureCollection must contain a feature list")

    annotations = []
    seen_ids: set[str] = set()
    for index, feature in enumerate(features):
        if not isinstance(feature, Mapping) or feature.get("type") != "Feature":
            raise ValueError(f"GeoJSON feature {index} is not a Feature")
        properties = feature.get("properties")
        if not isinstance(properties, Mapping):
            raise ValueError(f"GeoJSON feature {index} has no properties object")
        if properties.get("objectType", "annotation") != "annotation":
            raise ValueError(f"GeoJSON feature {index} is not a QuPath annotation")
        metadata = properties.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError(f"GeoJSON feature {index} metadata must be an object")

        classification_value = properties.get("classification", metadata.get("classification"))
        if isinstance(classification_value, Mapping):
            classification_value = classification_value.get("name")
        instance_value = properties.get(
            "instance_id", metadata.get("instance_id", feature.get("id"))
        )
        values = {
            "classification": classification_value,
            "instance_id": instance_value,
            **{
                name: properties.get(name, metadata.get(name))
                for name in ANNOTATION_METADATA
                if name not in {"classification", "instance_id"}
            },
        }
        missing = [name for name, value in values.items() if value is None]
        if missing:
            raise ValueError(f"GeoJSON feature {index} is missing metadata: {missing}")
        for name in (
            "classification",
            "instance_id",
            "orientation",
            "annotator",
            "review_status",
            "annotation_source",
        ):
            if not isinstance(values[name], str) or not values[name].strip():
                raise ValueError(f"GeoJSON feature {index} metadata {name!r} must be non-empty")
        for name in ("confidence", "completeness"):
            value = values[name]
            if not isinstance(value, (str, bool, int, float)):
                raise ValueError(f"GeoJSON feature {index} metadata {name!r} must be scalar")
            if isinstance(value, str) and not value.strip():
                raise ValueError(f"GeoJSON feature {index} metadata {name!r} must be non-empty")
            if isinstance(value, Real) and not isinstance(value, bool) and not np.isfinite(value):
                raise ValueError(f"GeoJSON feature {index} metadata {name!r} must be finite")
        confidence = values["confidence"]
        if isinstance(confidence, Real) and not isinstance(confidence, bool):
            confidence = float(confidence)
            if not 0 <= confidence <= 1:
                raise ValueError(
                    f"GeoJSON feature {index} numeric confidence must be between 0 and 1"
                )

        geometry_payload = feature.get("geometry")
        if not isinstance(geometry_payload, Mapping):
            raise ValueError(f"GeoJSON feature {index} has no geometry object")
        geometry = shape(geometry_payload)
        if not isinstance(geometry, (Polygon, MultiPolygon)):
            raise ValueError(f"GeoJSON feature {index} must be a Polygon or MultiPolygon")
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError(f"GeoJSON feature {index} has an empty or invalid geometry")
        if not np.isfinite(np.asarray(geometry.bounds)).all():
            raise ValueError(f"GeoJSON feature {index} has non-finite coordinates")

        instance_id = values["instance_id"]
        if instance_id in seen_ids:
            raise ValueError(f"Duplicate annotation instance_id: {instance_id}")
        seen_ids.add(instance_id)
        annotations.append(
            QuPathAnnotation(
                geometry=geometry,
                classification=values["classification"],
                instance_id=instance_id,
                confidence=confidence,
                completeness=values["completeness"],
                orientation=values["orientation"],
                annotator=values["annotator"],
                review_status=values["review_status"],
                annotation_source=values["annotation_source"],
            )
        )
    return tuple(annotations)


def rasterize_qupath_annotations(
    annotations: QuPathAnnotation | Sequence[QuPathAnnotation],
    bin_centers: pd.DataFrame | np.ndarray,
    *,
    bin_size: float,
    bin_ids: Iterable[Any] | None = None,
    x_column: str = "pxl_col_in_fullres",
    y_column: str = "pxl_row_in_fullres",
    chunk_size: int = 100_000,
) -> pd.DataFrame:
    """Rasterize annotations to exact square-bin coverage and signed distance.

    Coordinates and ``bin_size`` must use the same units. Distance is measured
    from each bin center to the polygon boundary and is positive inside,
    negative outside, and zero on a boundary. The result is long-form, with one
    row per annotation and bin, so overlapping instances remain lossless.
    """

    frames = list(
        iter_rasterized_qupath_annotations(
            annotations,
            bin_centers,
            bin_size=bin_size,
            bin_ids=bin_ids,
            x_column=x_column,
            y_column=y_column,
            chunk_size=chunk_size,
        )
    )
    if not frames:
        return pd.DataFrame(columns=RASTER_COLUMNS)
    return pd.concat(frames, ignore_index=True).loc[:, RASTER_COLUMNS]


def rasterize_qupath_annotation(
    annotation: QuPathAnnotation,
    bin_centers: pd.DataFrame | np.ndarray,
    *,
    bin_size: float,
    bin_ids: Iterable[Any] | None = None,
    x_column: str = "pxl_col_in_fullres",
    y_column: str = "pxl_row_in_fullres",
    chunk_size: int = 100_000,
) -> pd.DataFrame:
    """Rasterize one annotation without constructing an annotation-by-bin table."""

    results = iter_rasterized_qupath_annotations(
        (annotation,),
        bin_centers,
        bin_size=bin_size,
        bin_ids=bin_ids,
        x_column=x_column,
        y_column=y_column,
        chunk_size=chunk_size,
    )
    return next(results)


def iter_rasterized_qupath_annotations(
    annotations: QuPathAnnotation | Iterable[QuPathAnnotation],
    bin_centers: pd.DataFrame | np.ndarray,
    *,
    bin_size: float,
    bin_ids: Iterable[Any] | None = None,
    x_column: str = "pxl_col_in_fullres",
    y_column: str = "pxl_row_in_fullres",
    chunk_size: int = 100_000,
) -> Iterator[pd.DataFrame]:
    """Yield one all-bin coverage/distance table per annotation."""

    if isinstance(annotations, QuPathAnnotation):
        annotations = (annotations,)
    coordinates, ids = _prepare_bins(
        bin_centers,
        bin_ids=bin_ids,
        x_column=x_column,
        y_column=y_column,
    )
    _validate_raster_config(bin_size, chunk_size)
    for annotation in annotations:
        if not isinstance(annotation, QuPathAnnotation):
            raise TypeError("annotations must contain QuPathAnnotation objects")
        yield _rasterize_annotation(
            annotation,
            coordinates,
            ids,
            bin_size=float(bin_size),
            chunk_size=chunk_size,
        )


def _prepare_bins(
    bin_centers: pd.DataFrame | np.ndarray,
    *,
    bin_ids: Iterable[Any] | None,
    x_column: str,
    y_column: str,
) -> tuple[np.ndarray, np.ndarray]:

    if isinstance(bin_centers, pd.DataFrame):
        missing = {x_column, y_column}.difference(bin_centers.columns)
        if missing:
            raise ValueError(f"bin_centers is missing coordinate columns: {sorted(missing)}")
        coordinates = bin_centers[[x_column, y_column]].to_numpy(dtype=np.float64)
        if bin_ids is None:
            bin_ids = bin_centers.index.to_numpy(copy=True)
    else:
        coordinates = np.asarray(bin_centers, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("bin_centers must have shape (n_bins, 2) in (x, y) order")
    if not np.isfinite(coordinates).all():
        raise ValueError("bin_centers must contain finite coordinates")
    if bin_ids is None:
        ids = np.arange(len(coordinates))
    else:
        ids = np.asarray(list(bin_ids), dtype=object)
        if len(ids) != len(coordinates):
            raise ValueError("bin_ids length must match bin_centers")
    if pd.Index(ids).has_duplicates:
        raise ValueError("bin_ids must be unique")
    return coordinates, ids


def _validate_raster_config(bin_size: float, chunk_size: int) -> None:
    if isinstance(bin_size, bool) or not isinstance(bin_size, Real):
        raise TypeError("bin_size must be numeric")
    if not np.isfinite(bin_size) or bin_size <= 0:
        raise ValueError("bin_size must be finite and positive")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")


def _rasterize_annotation(
    annotation: QuPathAnnotation,
    coordinates: np.ndarray,
    ids: np.ndarray,
    *,
    bin_size: float,
    chunk_size: int,
) -> pd.DataFrame:
    pieces = []
    half = bin_size / 2
    for start in range(0, len(coordinates), chunk_size):
        stop = min(start + chunk_size, len(coordinates))
        x = coordinates[start:stop, 0]
        y = coordinates[start:stop, 1]
        squares = shapely.box(x - half, y - half, x + half, y + half)
        coverage = np.asarray(
            shapely.area(shapely.intersection(squares, annotation.geometry)), dtype=float
        ) / (bin_size * bin_size)
        points = shapely.points(x, y)
        distance = np.asarray(
            shapely.distance(points, annotation.geometry.boundary), dtype=float
        )
        inside = np.asarray(shapely.covers(annotation.geometry, points), dtype=bool)
        signed_distance = np.where(inside, distance, -distance)
        signed_distance[distance == 0] = 0.0
        pieces.append(
            pd.DataFrame(
                {
                    "bin_id": ids[start:stop],
                    **{
                        name: [value] * (stop - start)
                        for name, value in annotation.metadata().items()
                    },
                    "coverage_fraction": np.clip(coverage, 0.0, 1.0),
                    "signed_boundary_distance": signed_distance,
                }
            )
        )
    if not pieces:
        return pd.DataFrame(columns=RASTER_COLUMNS)
    return pd.concat(pieces, ignore_index=True).loc[:, RASTER_COLUMNS]
