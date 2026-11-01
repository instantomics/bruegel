from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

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
RASTER_VALUE_COLUMNS = ("bin_id", "coverage_fraction", "signed_boundary_distance")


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
    bin_centers: pd.DataFrame | np.ndarray | None = None,
    *,
    bin_size: float | None = None,
    bin_ids: Iterable[Any] | None = None,
    bin_polygons: Sequence[Polygon | MultiPolygon] | None = None,
    bin_to_image_affine: Sequence[float] | np.ndarray | None = None,
    x_column: str = "pxl_col_in_fullres",
    y_column: str = "pxl_row_in_fullres",
    chunk_size: int = 100_000,
    include_metadata: bool = True,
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
            bin_polygons=bin_polygons,
            bin_to_image_affine=bin_to_image_affine,
            x_column=x_column,
            y_column=y_column,
            chunk_size=chunk_size,
            include_metadata=include_metadata,
        )
    )
    columns = RASTER_COLUMNS if include_metadata else RASTER_VALUE_COLUMNS
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True).loc[:, list(columns)]


def rasterize_qupath_annotation(
    annotation: QuPathAnnotation,
    bin_centers: pd.DataFrame | np.ndarray | None = None,
    *,
    bin_size: float | None = None,
    bin_ids: Iterable[Any] | None = None,
    bin_polygons: Sequence[Polygon | MultiPolygon] | None = None,
    bin_to_image_affine: Sequence[float] | np.ndarray | None = None,
    x_column: str = "pxl_col_in_fullres",
    y_column: str = "pxl_row_in_fullres",
    chunk_size: int = 100_000,
    include_metadata: bool = True,
) -> pd.DataFrame:
    """Rasterize one annotation without constructing an annotation-by-bin table."""

    results = iter_rasterized_qupath_annotations(
        (annotation,),
        bin_centers,
        bin_size=bin_size,
        bin_ids=bin_ids,
        bin_polygons=bin_polygons,
        bin_to_image_affine=bin_to_image_affine,
        x_column=x_column,
        y_column=y_column,
        chunk_size=chunk_size,
        include_metadata=include_metadata,
    )
    return next(results)


def iter_rasterized_qupath_annotations(
    annotations: QuPathAnnotation | Iterable[QuPathAnnotation],
    bin_centers: pd.DataFrame | np.ndarray | None = None,
    *,
    bin_size: float | None = None,
    bin_ids: Iterable[Any] | None = None,
    bin_polygons: Sequence[Polygon | MultiPolygon] | None = None,
    bin_to_image_affine: Sequence[float] | np.ndarray | None = None,
    x_column: str = "pxl_col_in_fullres",
    y_column: str = "pxl_row_in_fullres",
    chunk_size: int = 100_000,
    include_metadata: bool = True,
) -> Iterator[pd.DataFrame]:
    """Yield one materialized all-bin table per annotation for compatibility."""

    current_annotation = None
    chunks = []
    for annotation, chunk in iter_rasterized_qupath_chunks(
        annotations,
        bin_centers,
        bin_size=bin_size,
        bin_ids=bin_ids,
        bin_polygons=bin_polygons,
        bin_to_image_affine=bin_to_image_affine,
        x_column=x_column,
        y_column=y_column,
        chunk_size=chunk_size,
        include_metadata=include_metadata,
    ):
        if current_annotation is not None and annotation is not current_annotation:
            yield pd.concat(chunks, ignore_index=True)
            chunks = []
        current_annotation = annotation
        chunks.append(chunk)
    if current_annotation is not None:
        yield pd.concat(chunks, ignore_index=True)


def iter_rasterized_qupath_chunks(
    annotations: QuPathAnnotation | Iterable[QuPathAnnotation],
    bin_centers: pd.DataFrame | np.ndarray | None = None,
    *,
    bin_size: float | None = None,
    bin_ids: Iterable[Any] | None = None,
    bin_polygons: Sequence[Polygon | MultiPolygon] | None = None,
    bin_to_image_affine: Sequence[float] | np.ndarray | None = None,
    x_column: str = "pxl_col_in_fullres",
    y_column: str = "pxl_row_in_fullres",
    chunk_size: int = 100_000,
    include_metadata: bool = True,
) -> Iterator[tuple[QuPathAnnotation, pd.DataFrame]]:
    """Yield bounded per-annotation chunks in annotation-major order.

    Provide either square-bin centers and ``bin_size`` or exact image-coordinate
    ``bin_polygons``. ``bin_to_image_affine`` maps physical square coordinates
    to image coordinates. A six-value affine uses Shapely's
    ``(a, b, d, e, xoff, yoff)`` convention; a homogeneous 3x3 matrix is also
    accepted. When metadata is omitted, the yielded annotation retains the
    chunk's identity without repeating object columns for every bin.
    """

    if isinstance(annotations, QuPathAnnotation):
        annotations = (annotations,)
    coordinates, polygons, ids = _prepare_bins(
        bin_centers,
        bin_ids=bin_ids,
        bin_polygons=bin_polygons,
        x_column=x_column,
        y_column=y_column,
    )
    affine = _validate_raster_config(
        bin_size,
        bin_polygons=polygons,
        bin_to_image_affine=bin_to_image_affine,
        chunk_size=chunk_size,
        include_metadata=include_metadata,
    )
    for annotation in annotations:
        if not isinstance(annotation, QuPathAnnotation):
            raise TypeError("annotations must contain QuPathAnnotation objects")
        if not len(ids):
            columns = RASTER_COLUMNS if include_metadata else RASTER_VALUE_COLUMNS
            yield annotation, pd.DataFrame(columns=columns)
            continue
        for start in range(0, len(ids), chunk_size):
            stop = min(start + chunk_size, len(ids))
            footprints = (
                _square_footprints(coordinates[start:stop], float(bin_size), affine)
                if polygons is None
                else np.asarray(polygons[start:stop], dtype=object)
            )
            yield annotation, _rasterize_chunk(
                annotation,
                footprints,
                ids[start:stop],
                include_metadata=include_metadata,
            )


def _prepare_bins(
    bin_centers: pd.DataFrame | np.ndarray | None,
    *,
    bin_ids: Iterable[Any] | None,
    bin_polygons: Sequence[Polygon | MultiPolygon] | None,
    x_column: str,
    y_column: str,
) -> tuple[np.ndarray | None, Sequence[Polygon | MultiPolygon] | None, np.ndarray]:

    if (bin_centers is None) == (bin_polygons is None):
        raise ValueError("Provide exactly one of bin_centers or bin_polygons")
    if bin_polygons is not None:
        if not hasattr(bin_polygons, "__len__") or not hasattr(bin_polygons, "__getitem__"):
            raise TypeError("bin_polygons must be a reusable sequence")
        for index, polygon in enumerate(bin_polygons):
            if not isinstance(polygon, (Polygon, MultiPolygon)):
                raise TypeError(f"bin polygon {index} is not a Polygon or MultiPolygon")
            if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
                raise ValueError(f"bin polygon {index} is empty, invalid, or has zero area")
            if not np.isfinite(np.asarray(polygon.bounds)).all():
                raise ValueError(f"bin polygon {index} has non-finite coordinates")
        coordinates = None
        n_bins = len(bin_polygons)
    elif isinstance(bin_centers, pd.DataFrame):
        missing = {x_column, y_column}.difference(bin_centers.columns)
        if missing:
            raise ValueError(f"bin_centers is missing coordinate columns: {sorted(missing)}")
        coordinates = bin_centers[[x_column, y_column]].to_numpy(dtype=np.float64)
        if bin_ids is None:
            bin_ids = bin_centers.index.to_numpy(copy=True)
    else:
        coordinates = np.asarray(bin_centers, dtype=np.float64)
    if coordinates is not None:
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("bin_centers must have shape (n_bins, 2) in (x, y) order")
        if not np.isfinite(coordinates).all():
            raise ValueError("bin_centers must contain finite coordinates")
        n_bins = len(coordinates)
    if bin_ids is None:
        ids = np.arange(n_bins)
    else:
        ids = np.asarray(list(bin_ids), dtype=object)
        if len(ids) != n_bins:
            raise ValueError("bin_ids length must match the number of bins")
    if pd.Index(ids).has_duplicates:
        raise ValueError("bin_ids must be unique")
    return coordinates, bin_polygons, ids


def _validate_raster_config(
    bin_size: float | None,
    *,
    bin_polygons: Sequence[Polygon | MultiPolygon] | None,
    bin_to_image_affine: Sequence[float] | np.ndarray | None,
    chunk_size: int,
    include_metadata: bool,
) -> np.ndarray | None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(include_metadata, bool):
        raise TypeError("include_metadata must be boolean")
    if bin_polygons is not None:
        if bin_size is not None or bin_to_image_affine is not None:
            raise ValueError("bin_size and affine are not used with exact bin_polygons")
        return None
    if isinstance(bin_size, bool) or not isinstance(bin_size, Real):
        raise TypeError("bin_size must be numeric for square bins")
    if not np.isfinite(bin_size) or bin_size <= 0:
        raise ValueError("bin_size must be finite and positive")
    return _normalize_affine(bin_to_image_affine)


def _normalize_affine(
    affine: Sequence[float] | np.ndarray | None,
) -> np.ndarray | None:
    if affine is None:
        return None
    values = np.asarray(affine, dtype=np.float64)
    if values.shape == (6,):
        a, b, d, e, xoff, yoff = values
        matrix = np.asarray([[a, b, xoff], [d, e, yoff], [0.0, 0.0, 1.0]])
    elif values.shape == (3, 3):
        matrix = values.copy()
        if not np.allclose(matrix[2], [0.0, 0.0, 1.0]):
            raise ValueError("Affine matrix must have homogeneous final row [0, 0, 1]")
    else:
        raise ValueError("Affine must contain six values or have shape (3, 3)")
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:2, :2])) <= np.finfo(float).tiny:
        raise ValueError("Affine must be finite and invertible")
    return matrix


def _square_footprints(
    centers: np.ndarray,
    bin_size: float,
    affine: np.ndarray | None,
) -> np.ndarray:
    half = bin_size / 2
    if affine is None:
        return shapely.box(
            centers[:, 0] - half,
            centers[:, 1] - half,
            centers[:, 0] + half,
            centers[:, 1] + half,
        )
    offsets = np.asarray(
        [[-half, -half], [half, -half], [half, half], [-half, half], [-half, -half]]
    )
    corners = centers[:, None, :] + offsets[None, :, :]
    transformed = corners @ affine[:2, :2].T + affine[:2, 2]
    return shapely.polygons(transformed)


def _rasterize_chunk(
    annotation: QuPathAnnotation,
    footprints: np.ndarray,
    ids: np.ndarray,
    *,
    include_metadata: bool,
) -> pd.DataFrame:
    areas = np.asarray(shapely.area(footprints), dtype=float)
    coverage = np.asarray(
        shapely.area(shapely.intersection(footprints, annotation.geometry)), dtype=float
    ) / areas
    points = shapely.centroid(footprints)
    distance = np.asarray(shapely.distance(points, annotation.geometry.boundary), dtype=float)
    inside = np.asarray(shapely.covers(annotation.geometry, points), dtype=bool)
    signed_distance = np.where(inside, distance, -distance)
    signed_distance[distance == 0] = 0.0
    data = {
        "bin_id": ids,
        "coverage_fraction": np.clip(coverage, 0.0, 1.0),
        "signed_boundary_distance": signed_distance,
    }
    columns = RASTER_VALUE_COLUMNS
    if include_metadata:
        data.update(
            {
                name: [value] * len(ids)
                for name, value in annotation.metadata().items()
            }
        )
        columns = RASTER_COLUMNS
    return pd.DataFrame(data).loc[:, list(columns)]
