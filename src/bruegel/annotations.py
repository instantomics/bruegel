from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from shapely import union_all
from shapely.errors import ShapelyError
from shapely.geometry import (
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    box,
    mapping,
    shape,
)

_FIELD_TYPES = {"str": str, "int": int, "float": float, "bool": bool}
_GEOMETRY_TYPES = {
    "point": (Point, MultiPoint),
    "path": (LineString, MultiLineString),
    "polygon": (Polygon, MultiPolygon),
}
VectorGeometry = Point | MultiPoint | LineString | MultiLineString | Polygon | MultiPolygon


@dataclass(frozen=True)
class AnnotationField:
    """One editable annotation property and its validation contract."""

    name: str
    value_type: type | str = str
    choices: tuple[Any, ...] = ()
    default: Any = None
    required: bool = False
    minimum: int | float | None = None
    maximum: int | float | None = None
    multiple: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Annotation field name must be a non-empty string")
        if self.name == "instance_id":
            raise ValueError("instance_id is reserved")
        value_type = _normalize_field_type(self.value_type)
        object.__setattr__(self, "value_type", value_type)
        if not isinstance(self.multiple, bool):
            raise TypeError("Annotation field multiple must be bool")
        choices = tuple(self.choices)
        object.__setattr__(self, "choices", choices)
        _validate_field_bounds(self.name, value_type, self.minimum, self.maximum)
        if self.default is not None:
            _validate_field_value(
                self.name,
                self.default,
                value_type,
                choices,
                self.minimum,
                self.maximum,
                multiple=self.multiple,
            )
            if self.multiple:
                object.__setattr__(self, "default", list(self.default))
        for choice in choices:
            _validate_field_value(
                self.name,
                choice,
                value_type,
                (),
                self.minimum,
                self.maximum,
            )
        if len(choices) != len(set(choices)):
            raise ValueError(f"Annotation field {self.name!r} choices must be unique")


@dataclass(frozen=True)
class VectorAnnotation:
    """A tool-neutral vector feature in full-resolution image (x, y) coordinates."""

    geometry: VectorGeometry
    instance_id: str
    properties: Mapping[str, Any]

    def __post_init__(self) -> None:
        _validate_geometry(self.geometry, "annotation")
        if not isinstance(self.instance_id, str) or not self.instance_id.strip():
            raise ValueError("instance_id must be a non-empty string")
        if not isinstance(self.properties, Mapping):
            raise TypeError("properties must be a mapping")
        properties = dict(self.properties)
        if "instance_id" in properties:
            raise ValueError("instance_id must not also occur in properties")
        _validate_json_object(properties, "properties")
        object.__setattr__(self, "properties", MappingProxyType(properties))


@dataclass(frozen=True)
class PolygonNormalizationResult:
    """A normalized GeoJSON document and the polygon features it changed."""

    geojson: dict[str, Any]
    changed_feature_ids: tuple[str, ...]


def normalize_polygon_annotations(
    payload: Mapping[str, Any], extent: Sequence[float], *, disjoint: bool = True
) -> PolygonNormalizationResult:
    """Clip polygons and make same-kind interiors disjoint, preserving larger shapes.

    Without ``disjoint``, only polygons crossing the extent change.
    """

    if payload.get("type") != "FeatureCollection" or not isinstance(payload.get("features"), list):
        raise ValueError("Annotation GeoJSON must be a FeatureCollection")
    if len(extent) != 4 or any(
        isinstance(value, bool) or not isinstance(value, (int, float)) for value in extent
    ):
        raise ValueError("extent must contain four numeric values")
    xmin, ymin, xmax, ymax = (float(value) for value in extent)
    if not all(math.isfinite(value) for value in (xmin, ymin, xmax, ymax)):
        raise ValueError("extent values must be finite")
    if xmin >= xmax or ymin >= ymax:
        raise ValueError("extent must be [xmin, ymin, xmax, ymax]")
    clipping_box = box(xmin, ymin, xmax, ymax)

    features = []
    changed_indices: set[int] = set()
    polygon_groups: dict[object, list[int]] = {}
    for index, feature in enumerate(payload["features"]):
        context = _feature_context(feature, index)
        if not isinstance(feature, Mapping) or feature.get("type") != "Feature":
            raise ValueError(f"{context} is not a Feature")
        geometry_payload = feature.get("geometry")
        if not isinstance(geometry_payload, Mapping):
            raise TypeError(f"{context} has no geometry object")
        try:
            geometry = shape(geometry_payload)
        except (AttributeError, KeyError, TypeError, ValueError, ShapelyError) as error:
            raise ValueError(f"{context} has invalid geometry") from error
        if not isinstance(geometry, (Polygon, MultiPolygon)):
            features.append(dict(feature))
            continue
        _validate_geometry(geometry, context, geometry_types=("polygon",))
        if not disjoint and clipping_box.covers(geometry):
            features.append(dict(feature))
            continue
        clipped = geometry if clipping_box.covers(geometry) else geometry.intersection(clipping_box)
        polygons = _polygon_parts(clipped)
        if not polygons:
            raise ValueError(f"{context} lies outside the normalization extent")
        normalized = max(polygons, key=lambda polygon: (polygon.area, polygon.wkb))
        _validate_geometry(normalized, f"Normalized {context}", geometry_types=("polygon",))
        if not isinstance(geometry, Polygon) or not geometry.equals(normalized):
            changed_indices.add(index)
        features.append({**feature, "geometry": mapping(normalized)})
        properties = feature.get("properties")
        group = properties.get("annotation_kind") if isinstance(properties, Mapping) else None
        if disjoint and group != "Type region":
            polygon_groups.setdefault(group, []).append(index)

    for indices in polygon_groups.values():
        occupied: list[Polygon] = []
        occupied_ids: list[str] = []
        for index in sorted(
            indices,
            key=lambda item: (
                -shape(features[item]["geometry"]).area,
                _feature_identifier(features[item], item),
            ),
        ):
            polygon = shape(features[index]["geometry"])
            if occupied:
                overlap = union_all(occupied)
                if polygon.intersection(overlap).area > 1e-9:
                    polygons = _polygon_parts(polygon.difference(overlap))
                    context = _feature_context(features[index], index)
                    if not polygons:
                        covering = [
                            identifier
                            for other, identifier in zip(occupied, occupied_ids, strict=True)
                            if other.intersection(polygon).area > 1e-9
                        ]
                        raise ValueError(
                            f"{context} is fully covered by larger same-kind polygons: "
                            + ", ".join(covering)
                        )
                    polygon = max(polygons, key=lambda item: (item.area, item.wkb))
                    _validate_geometry(
                        polygon,
                        f"Overlap-normalized {context}",
                        geometry_types=("polygon",),
                    )
                    features[index] = {**features[index], "geometry": mapping(polygon)}
                    changed_indices.add(index)
            occupied.append(polygon)
            occupied_ids.append(_feature_identifier(features[index], index))

    return PolygonNormalizationResult(
        geojson={**payload, "features": features},
        changed_feature_ids=tuple(
            _feature_identifier(features[index], index) for index in sorted(changed_indices)
        ),
    )


def _polygon_parts(geometry: Any) -> list[Polygon]:
    if isinstance(geometry, Polygon):
        return [geometry] if geometry.area > 0 else []
    return [
        polygon
        for part in getattr(geometry, "geoms", ())
        for polygon in ([part] if isinstance(part, Polygon) else list(getattr(part, "geoms", ())))
        if isinstance(polygon, Polygon) and polygon.area > 0
    ]


def _feature_context(feature: Any, index: int) -> str:
    """Name a feature in messages by its ID, which annotators can find, not its file position."""
    if isinstance(feature, Mapping):
        identifier = _feature_identifier(feature, index)
        if identifier != f"feature-{index}":
            return f"GeoJSON feature {identifier}"
    return f"GeoJSON feature at position {index}"


def _feature_identifier(feature: Mapping[str, Any], index: int) -> str:
    properties = feature.get("properties")
    identifier = feature.get("id")
    if identifier is None and isinstance(properties, Mapping):
        identifier = properties.get("instance_id")
    return str(identifier) if identifier is not None else f"feature-{index}"


def read_annotations_geojson(
    path: str | Path,
    *,
    fields: Sequence[AnnotationField | Mapping[str, Any]] | None = None,
    fixed_properties: Mapping[str, Any] | None = None,
    require_complete: bool = True,
    geometry_types: str | Iterable[str] | None = None,
) -> tuple[VectorAnnotation, ...]:
    """Read vector annotations from a GeoJSON FeatureCollection."""

    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return validate_annotations_geojson(
        payload,
        fields=fields,
        fixed_properties=fixed_properties,
        require_complete=require_complete,
        geometry_types=geometry_types,
    )


def validate_annotations_geojson(
    payload: Mapping[str, Any],
    *,
    fields: Sequence[AnnotationField | Mapping[str, Any]] | None = None,
    fixed_properties: Mapping[str, Any] | None = None,
    require_complete: bool = True,
    geometry_types: str | Iterable[str] | None = None,
) -> tuple[VectorAnnotation, ...]:
    """Validate and normalize a tool-neutral vector FeatureCollection."""

    if not isinstance(payload, Mapping) or payload.get("type") != "FeatureCollection":
        raise ValueError("Annotation GeoJSON must be a FeatureCollection")
    features = payload.get("features")
    if not isinstance(features, list):
        raise ValueError("GeoJSON FeatureCollection must contain a feature list")
    schema = _normalize_fields(fields or ())
    fixed = _normalize_fixed_properties(fixed_properties)
    allowed_geometry_types = _normalize_geometry_types(geometry_types)
    annotations = []
    seen_ids: set[str] = set()
    for index, feature in enumerate(features):
        context = _feature_context(feature, index)
        if not isinstance(feature, Mapping) or feature.get("type") != "Feature":
            raise ValueError(f"{context} is not a Feature")
        raw_properties = feature.get("properties", {})
        if not isinstance(raw_properties, Mapping):
            raise ValueError(f"{context} properties must be an object")
        properties = _flatten_compatible_properties(raw_properties)
        instance_id = properties.pop("instance_id", feature.get("id", None))
        if not isinstance(instance_id, str) or not instance_id.strip():
            raise ValueError(f"{context} has no non-empty instance_id")
        if instance_id in seen_ids:
            raise ValueError(f"Duplicate annotation instance_id: {instance_id}")
        seen_ids.add(instance_id)

        geometry_payload = feature.get("geometry")
        if not isinstance(geometry_payload, Mapping):
            raise ValueError(f"{context} has no geometry object")
        geometry = shape(geometry_payload)
        _validate_geometry(geometry, context, geometry_types=allowed_geometry_types)
        _validate_properties(
            properties,
            schema,
            fixed,
            require_complete=require_complete,
            context=context,
        )
        annotations.append(VectorAnnotation(geometry, instance_id, properties))
    return tuple(annotations)


def annotations_to_geojson(
    annotations: Iterable[VectorAnnotation],
    *,
    fields: Sequence[AnnotationField | Mapping[str, Any]] | None = None,
    fixed_properties: Mapping[str, Any] | None = None,
    require_complete: bool = True,
    geometry_types: str | Iterable[str] | None = None,
) -> dict[str, Any]:
    """Return a deterministic GeoJSON mapping sorted by annotation ID."""

    schema = _normalize_fields(fields or ())
    fixed = _normalize_fixed_properties(fixed_properties)
    allowed_geometry_types = _normalize_geometry_types(geometry_types)
    normalized = tuple(annotations)
    ids = [annotation.instance_id for annotation in normalized]
    if len(ids) != len(set(ids)):
        duplicate = next(identifier for identifier in ids if ids.count(identifier) > 1)
        raise ValueError(f"Duplicate annotation instance_id: {duplicate}")
    features = []
    for annotation in sorted(normalized, key=lambda item: item.instance_id):
        if not isinstance(annotation, VectorAnnotation):
            raise TypeError("annotations must contain VectorAnnotation objects")
        _validate_geometry(
            annotation.geometry,
            f"Annotation {annotation.instance_id!r}",
            geometry_types=allowed_geometry_types,
        )
        properties = dict(annotation.properties)
        _validate_properties(
            properties,
            schema,
            fixed,
            require_complete=require_complete,
            context=f"Annotation {annotation.instance_id!r}",
        )
        features.append(
            {
                "type": "Feature",
                "id": annotation.instance_id,
                "geometry": mapping(annotation.geometry),
                "properties": {"instance_id": annotation.instance_id, **properties},
            }
        )
    return {
        "type": "FeatureCollection",
        "coordinateSystem": "full-resolution image pixels (x, y)",
        "features": features,
    }


def write_annotations_geojson(
    annotations: Iterable[VectorAnnotation],
    path: str | Path,
    *,
    fields: Sequence[AnnotationField | Mapping[str, Any]] | None = None,
    fixed_properties: Mapping[str, Any] | None = None,
    require_complete: bool = True,
    geometry_types: str | Iterable[str] | None = None,
) -> Path:
    """Validate and atomically write deterministic annotation GeoJSON."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = annotations_to_geojson(
        annotations,
        fields=fields,
        fixed_properties=fixed_properties,
        require_complete=require_complete,
        geometry_types=geometry_types,
    )
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


class AnnotationSession:
    """Headless annotation state with validated defaults and atomic autosaves."""

    def __init__(
        self,
        path: str | Path,
        *,
        fields: Sequence[AnnotationField | Mapping[str, Any]],
        mode: str,
        source: str,
        annotations: Iterable[VectorAnnotation] = (),
        autosave: bool = True,
        geometry_types: str | Iterable[str] | None = None,
    ) -> None:
        if not isinstance(mode, str) or not mode.strip():
            raise ValueError("mode must be a non-empty string")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty string")
        self.path = Path(path)
        self.fields = _normalize_fields(fields)
        if len({field.name for field in self.fields}) != len(self.fields):
            raise ValueError("Annotation field names must be unique")
        if {"mode", "source"}.intersection(field.name for field in self.fields):
            raise ValueError("mode and source are fixed properties, not editable fields")
        self.mode = mode
        self.source = source
        self.autosave = bool(autosave)
        self.geometry_types = _normalize_geometry_types(geometry_types)
        self._annotations: dict[str, VectorAnnotation] = {}
        self.replace_annotations(annotations, save=False)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        fields: Sequence[AnnotationField | Mapping[str, Any]],
        mode: str,
        source: str,
        autosave: bool = True,
        geometry_types: str | Iterable[str] | None = None,
    ) -> AnnotationSession:
        """Load an existing draft, or create empty state when no file exists."""

        path = Path(path)
        schema = _normalize_fields(fields)
        allowed_geometry_types = _normalize_geometry_types(geometry_types)
        annotations: Iterable[VectorAnnotation] = ()
        if path.exists():
            loaded = read_annotations_geojson(
                path,
                require_complete=False,
                geometry_types=allowed_geometry_types,
            )
            normalized = []
            for annotation in loaded:
                properties = dict(annotation.properties)
                for field in schema:
                    properties.setdefault(field.name, _field_default(field))
                properties.setdefault("mode", mode)
                properties.setdefault("source", source)
                normalized.append(
                    VectorAnnotation(annotation.geometry, annotation.instance_id, properties)
                )
            annotations = normalized
        return cls(
            path,
            fields=schema,
            mode=mode,
            source=source,
            annotations=annotations,
            autosave=autosave,
            geometry_types=allowed_geometry_types,
        )

    @property
    def annotations(self) -> tuple[VectorAnnotation, ...]:
        return tuple(self._annotations[key] for key in sorted(self._annotations))

    @property
    def fixed_properties(self) -> dict[str, str]:
        return {"mode": self.mode, "source": self.source}

    def draft_defaults(self) -> dict[str, Any]:
        return {
            **{field.name: _field_default(field) for field in self.fields},
            **self.fixed_properties,
        }

    def add(
        self,
        geometry: VectorGeometry,
        properties: Mapping[str, Any] | None = None,
        *,
        instance_id: str | None = None,
    ) -> VectorAnnotation:
        identifier = instance_id or self.new_instance_id()
        if identifier in self._annotations:
            raise ValueError(f"Duplicate annotation instance_id: {identifier}")
        values = self.draft_defaults()
        if properties:
            values.update(properties)
        annotation = VectorAnnotation(geometry, identifier, values)
        self._validate_annotation(annotation, require_complete=False)
        self._annotations[identifier] = annotation
        self._autosave()
        return annotation

    def update_geometry(self, instance_id: str, geometry: VectorGeometry) -> VectorAnnotation:
        current = self._get(instance_id)
        updated = VectorAnnotation(geometry, instance_id, current.properties)
        self._validate_annotation(updated, require_complete=False)
        self._annotations[instance_id] = updated
        self._autosave()
        return updated

    def update_metadata(self, instance_id: str, values: Mapping[str, Any]) -> VectorAnnotation:
        current = self._get(instance_id)
        unknown = set(values).difference(
            {field.name for field in self.fields} | set(self.fixed_properties)
        )
        if unknown:
            raise ValueError(f"Unknown annotation properties: {sorted(unknown)}")
        for name, expected in self.fixed_properties.items():
            if name in values and values[name] != expected:
                raise ValueError(f"Property {name!r} is fixed to {expected!r}")
        properties = dict(current.properties)
        properties.update(values)
        updated = VectorAnnotation(current.geometry, instance_id, properties)
        self._validate_annotation(updated, require_complete=False)
        self._annotations[instance_id] = updated
        self._autosave()
        return updated

    def delete(self, instance_id: str) -> None:
        self._get(instance_id)
        del self._annotations[instance_id]
        self._autosave()

    def replace_annotations(
        self, annotations: Iterable[VectorAnnotation], *, save: bool | None = None
    ) -> None:
        replacement: dict[str, VectorAnnotation] = {}
        for annotation in annotations:
            if annotation.instance_id in replacement:
                raise ValueError(f"Duplicate annotation instance_id: {annotation.instance_id}")
            self._validate_annotation(annotation, require_complete=False)
            replacement[annotation.instance_id] = annotation
        self._annotations = replacement
        if save is True or (save is None and self.autosave):
            self.save()

    def new_instance_id(self) -> str:
        while True:
            identifier = f"annotation-{uuid.uuid4().hex}"
            if identifier not in self._annotations:
                return identifier

    def save(self) -> Path:
        return write_annotations_geojson(
            self.annotations,
            self.path,
            fields=self.fields,
            fixed_properties=self.fixed_properties,
            require_complete=False,
            geometry_types=self.geometry_types,
        )

    def export_reviewed(
        self,
        path: str | Path,
        *,
        reviewed_field: str = "review_status",
        reviewed_value: Any = "reviewed",
    ) -> Path:
        reviewed = tuple(
            annotation
            for annotation in self.annotations
            if annotation.properties.get(reviewed_field) == reviewed_value
        )
        return write_annotations_geojson(
            reviewed,
            path,
            fields=self.fields,
            fixed_properties=self.fixed_properties,
            require_complete=True,
            geometry_types=self.geometry_types,
        )

    def _validate_annotation(self, annotation: VectorAnnotation, *, require_complete: bool) -> None:
        if not isinstance(annotation, VectorAnnotation):
            raise TypeError("annotations must contain VectorAnnotation objects")
        _validate_geometry(
            annotation.geometry,
            f"Annotation {annotation.instance_id!r}",
            geometry_types=self.geometry_types,
        )
        _validate_properties(
            annotation.properties,
            self.fields,
            self.fixed_properties,
            require_complete=require_complete,
            context=f"Annotation {annotation.instance_id!r}",
        )

    def _get(self, instance_id: str) -> VectorAnnotation:
        try:
            return self._annotations[instance_id]
        except KeyError as error:
            raise KeyError(f"Unknown annotation instance_id: {instance_id}") from error

    def _autosave(self) -> None:
        if self.autosave:
            self.save()


def _normalize_fields(
    fields: Sequence[AnnotationField | Mapping[str, Any]],
) -> tuple[AnnotationField, ...]:
    normalized = tuple(
        field if isinstance(field, AnnotationField) else AnnotationField(**dict(field))
        for field in fields
    )
    names = [field.name for field in normalized]
    if len(names) != len(set(names)):
        raise ValueError("Annotation field names must be unique")
    return normalized


def _field_default(field: AnnotationField) -> Any:
    if field.multiple and field.default is not None:
        return list(field.default)
    return field.default


def _normalize_field_type(value_type: type | str) -> type:
    if isinstance(value_type, str):
        try:
            return _FIELD_TYPES[value_type]
        except KeyError as error:
            raise ValueError(f"Unsupported annotation field type: {value_type!r}") from error
    if value_type not in _FIELD_TYPES.values():
        raise ValueError("Annotation field type must be str, int, float, or bool")
    return value_type


def _normalize_geometry_types(
    geometry_types: str | Iterable[str] | None,
) -> tuple[str, ...]:
    if geometry_types is None:
        return ("polygon",)
    values = (geometry_types,) if isinstance(geometry_types, str) else tuple(geometry_types)
    if not values:
        raise ValueError("geometry_types must contain at least one geometry type")
    unknown = set(values).difference(_GEOMETRY_TYPES)
    if unknown:
        raise ValueError(
            f"Unsupported annotation geometry types: {sorted(unknown)!r}; "
            f"expected values from {sorted(_GEOMETRY_TYPES)!r}"
        )
    return tuple(name for name in _GEOMETRY_TYPES if name in values)


def _normalize_fixed_properties(values: Mapping[str, Any] | None) -> dict[str, Any]:
    fixed = {} if values is None else dict(values)
    _validate_json_object(fixed, "fixed_properties")
    return fixed


def _validate_properties(
    properties: Mapping[str, Any],
    fields: Sequence[AnnotationField],
    fixed: Mapping[str, Any],
    *,
    require_complete: bool,
    context: str,
) -> None:
    _validate_json_object(properties, f"{context} properties")
    for name, expected in fixed.items():
        if properties.get(name) != expected:
            raise ValueError(f"{context} property {name!r} must equal {expected!r}")
    for field in fields:
        value = properties.get(field.name)
        if value is None:
            if require_complete and field.required:
                raise ValueError(f"{context} required property {field.name!r} is incomplete")
            continue
        if require_complete and field.required and field.multiple and not value:
            raise ValueError(f"{context} required property {field.name!r} is incomplete")
        _validate_field_value(
            field.name,
            value,
            field.value_type,
            field.choices,
            field.minimum,
            field.maximum,
            multiple=field.multiple,
        )


def _validate_field_value(
    name: str,
    value: Any,
    value_type: type,
    choices: Sequence[Any],
    minimum: float | None,
    maximum: float | None,
    *,
    multiple: bool = False,
) -> None:
    if multiple:
        if not isinstance(value, list):
            raise TypeError(f"Annotation property {name!r} must be an array")
        for element in value:
            _validate_field_value(name, element, value_type, choices, minimum, maximum)
        if len(value) != len(set(value)):
            raise ValueError(f"Annotation property {name!r} must not contain duplicates")
        return
    valid_type = isinstance(value, value_type)
    if value_type is int:
        valid_type = valid_type and not isinstance(value, bool)
    elif value_type is float:
        valid_type = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not valid_type:
        raise TypeError(f"Annotation property {name!r} must be {value_type.__name__}")
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"Annotation property {name!r} must be finite")
    if value_type is str and not value.strip():
        raise ValueError(f"Annotation property {name!r} must be non-empty")
    if choices and value not in choices:
        raise ValueError(f"Annotation property {name!r} must be one of {list(choices)!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"Annotation property {name!r} must be at least {minimum!r}")
    if maximum is not None and value > maximum:
        raise ValueError(f"Annotation property {name!r} must be at most {maximum!r}")


def _validate_field_bounds(
    name: str,
    value_type: type,
    minimum: float | None,
    maximum: float | None,
) -> None:
    for bound_name, bound in (("minimum", minimum), ("maximum", maximum)):
        if bound is None:
            continue
        if value_type not in (int, float):
            raise ValueError(
                f"Annotation field {name!r} {bound_name} requires an int or float field"
            )
        if isinstance(bound, bool) or not isinstance(bound, (int, float)):
            raise TypeError(f"Annotation field {name!r} {bound_name} must be numeric")
        if isinstance(bound, float) and not math.isfinite(bound):
            raise ValueError(f"Annotation field {name!r} {bound_name} must be finite")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(f"Annotation field {name!r} minimum must not exceed maximum")


def _validate_geometry(
    geometry: Any,
    context: str,
    *,
    geometry_types: str | Iterable[str] | None = tuple(_GEOMETRY_TYPES),
) -> None:
    geometry_type = next(
        (name for name, classes in _GEOMETRY_TYPES.items() if isinstance(geometry, classes)),
        None,
    )
    if geometry_type is None:
        raise ValueError(
            f"{context} geometry must be a Point, MultiPoint, LineString, "
            "MultiLineString, Polygon, or MultiPolygon"
        )
    allowed = _normalize_geometry_types(geometry_types)
    if geometry_type not in allowed:
        raise ValueError(
            f"{context} geometry type {geometry_type!r} is not allowed; "
            f"expected one of {list(allowed)!r}"
        )
    if geometry.is_empty:
        raise ValueError(f"{context} has an empty geometry")
    if not all(math.isfinite(value) for value in _coordinate_values(mapping(geometry))):
        raise ValueError(f"{context} has non-finite coordinates")
    if not geometry.is_valid:
        raise ValueError(f"{context} has an invalid geometry")
    if geometry_type == "polygon" and geometry.area <= 0:
        raise ValueError(f"{context} has a zero-area polygon geometry")
    if geometry_type == "path" and geometry.length <= 0:
        raise ValueError(f"{context} has a zero-length path geometry")


def _coordinate_values(geometry_mapping: Mapping[str, Any]) -> Iterable[float]:
    values = geometry_mapping["coordinates"]
    stack = [values]
    while stack:
        value = stack.pop()
        if isinstance(value, (int, float)):
            yield value
        else:
            stack.extend(value)


def _flatten_compatible_properties(raw: Mapping[str, Any]) -> dict[str, Any]:
    properties = dict(raw)
    properties.pop("objectType", None)
    nested = properties.pop("metadata", {})
    if nested is not None and not isinstance(nested, Mapping):
        raise ValueError("GeoJSON properties.metadata must be an object")
    flattened = dict(nested or {})
    flattened.update(properties)
    classification = flattened.get("classification")
    if isinstance(classification, Mapping):
        flattened["classification"] = classification.get("name")
    return flattened


def _validate_json_object(value: Mapping[str, Any], context: str) -> None:
    if not all(isinstance(key, str) for key in value):
        raise TypeError(f"{context} keys must be strings")
    try:
        json.dumps(dict(value), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{context} must contain finite JSON values") from error


# Compatibility aliases; QuPath-specific APIs remain in bruegel.qupath.
Annotation = VectorAnnotation
PolygonAnnotation = VectorAnnotation
read_annotation_geojson = read_annotations_geojson
write_annotation_geojson = write_annotations_geojson


__all__ = [
    "Annotation",
    "AnnotationField",
    "AnnotationSession",
    "PolygonAnnotation",
    "VectorAnnotation",
    "annotations_to_geojson",
    "read_annotation_geojson",
    "read_annotations_geojson",
    "validate_annotations_geojson",
    "write_annotation_geojson",
    "write_annotations_geojson",
]
