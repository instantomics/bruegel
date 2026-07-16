from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from shapely.geometry import MultiPolygon, Polygon, mapping, shape


_FIELD_TYPES = {"str": str, "int": int, "float": float, "bool": bool}


@dataclass(frozen=True)
class AnnotationField:
    """One editable annotation property and its validation contract."""

    name: str
    value_type: type | str = str
    choices: tuple[Any, ...] = ()
    default: Any = None
    required: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Annotation field name must be a non-empty string")
        if self.name == "instance_id":
            raise ValueError("instance_id is reserved")
        value_type = _normalize_field_type(self.value_type)
        object.__setattr__(self, "value_type", value_type)
        choices = tuple(self.choices)
        object.__setattr__(self, "choices", choices)
        if self.default is not None:
            _validate_field_value(self.name, self.default, value_type, choices)
        for choice in choices:
            _validate_field_value(self.name, choice, value_type, ())


@dataclass(frozen=True)
class PolygonAnnotation:
    """A tool-neutral polygon feature in full-resolution image (x, y) coordinates."""

    geometry: Polygon | MultiPolygon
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


def read_annotations_geojson(
    path: str | Path,
    *,
    fields: Sequence[AnnotationField | Mapping[str, Any]] | None = None,
    fixed_properties: Mapping[str, Any] | None = None,
    require_complete: bool = True,
) -> tuple[PolygonAnnotation, ...]:
    """Read polygon annotations from a GeoJSON FeatureCollection."""

    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return validate_annotations_geojson(
        payload,
        fields=fields,
        fixed_properties=fixed_properties,
        require_complete=require_complete,
    )


def validate_annotations_geojson(
    payload: Mapping[str, Any],
    *,
    fields: Sequence[AnnotationField | Mapping[str, Any]] | None = None,
    fixed_properties: Mapping[str, Any] | None = None,
    require_complete: bool = True,
) -> tuple[PolygonAnnotation, ...]:
    """Validate and normalize a tool-neutral polygon FeatureCollection."""

    if not isinstance(payload, Mapping) or payload.get("type") != "FeatureCollection":
        raise ValueError("Annotation GeoJSON must be a FeatureCollection")
    features = payload.get("features")
    if not isinstance(features, list):
        raise ValueError("GeoJSON FeatureCollection must contain a feature list")
    schema = _normalize_fields(fields or ())
    fixed = _normalize_fixed_properties(fixed_properties)
    annotations = []
    seen_ids: set[str] = set()
    for index, feature in enumerate(features):
        if not isinstance(feature, Mapping) or feature.get("type") != "Feature":
            raise ValueError(f"GeoJSON feature {index} is not a Feature")
        raw_properties = feature.get("properties", {})
        if not isinstance(raw_properties, Mapping):
            raise ValueError(f"GeoJSON feature {index} properties must be an object")
        properties = _flatten_compatible_properties(raw_properties)
        instance_id = properties.pop("instance_id", feature.get("id", None))
        if not isinstance(instance_id, str) or not instance_id.strip():
            raise ValueError(f"GeoJSON feature {index} has no non-empty instance_id")
        if instance_id in seen_ids:
            raise ValueError(f"Duplicate annotation instance_id: {instance_id}")
        seen_ids.add(instance_id)

        geometry_payload = feature.get("geometry")
        if not isinstance(geometry_payload, Mapping):
            raise ValueError(f"GeoJSON feature {index} has no geometry object")
        geometry = shape(geometry_payload)
        _validate_geometry(geometry, f"GeoJSON feature {index}")
        _validate_properties(
            properties,
            schema,
            fixed,
            require_complete=require_complete,
            context=f"GeoJSON feature {index}",
        )
        annotations.append(PolygonAnnotation(geometry, instance_id, properties))
    return tuple(annotations)


def annotations_to_geojson(
    annotations: Iterable[PolygonAnnotation],
    *,
    fields: Sequence[AnnotationField | Mapping[str, Any]] | None = None,
    fixed_properties: Mapping[str, Any] | None = None,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Return a deterministic GeoJSON mapping sorted by annotation ID."""

    schema = _normalize_fields(fields or ())
    fixed = _normalize_fixed_properties(fixed_properties)
    normalized = tuple(annotations)
    ids = [annotation.instance_id for annotation in normalized]
    if len(ids) != len(set(ids)):
        duplicate = next(identifier for identifier in ids if ids.count(identifier) > 1)
        raise ValueError(f"Duplicate annotation instance_id: {duplicate}")
    features = []
    for annotation in sorted(normalized, key=lambda item: item.instance_id):
        if not isinstance(annotation, PolygonAnnotation):
            raise TypeError("annotations must contain PolygonAnnotation objects")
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
    annotations: Iterable[PolygonAnnotation],
    path: str | Path,
    *,
    fields: Sequence[AnnotationField | Mapping[str, Any]] | None = None,
    fixed_properties: Mapping[str, Any] | None = None,
    require_complete: bool = True,
) -> Path:
    """Validate and atomically write deterministic annotation GeoJSON."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = annotations_to_geojson(
        annotations,
        fields=fields,
        fixed_properties=fixed_properties,
        require_complete=require_complete,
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


def napari_yx_to_geometry(
    exterior_yx: np.ndarray | Sequence[Sequence[float]],
    *,
    holes_yx: Sequence[np.ndarray | Sequence[Sequence[float]]] = (),
) -> Polygon:
    """Convert one napari polygon from (y, x) arrays to an (x, y) geometry."""

    exterior = _napari_ring_to_xy(exterior_yx, "exterior")
    holes = [_napari_ring_to_xy(ring, f"hole {index}") for index, ring in enumerate(holes_yx)]
    polygon = Polygon(exterior, holes)
    _validate_geometry(polygon, "napari polygon")
    return polygon


def geometry_to_napari_yx(
    geometry: Polygon | MultiPolygon,
) -> tuple[tuple[np.ndarray, tuple[np.ndarray, ...]], ...]:
    """Convert a geometry to napari (y, x) exteriors and associated hole rings."""

    _validate_geometry(geometry, "annotation")
    polygons = (geometry,) if isinstance(geometry, Polygon) else tuple(geometry.geoms)
    return tuple(
        (
            np.asarray(polygon.exterior.coords, dtype=np.float64)[:, ::-1],
            tuple(
                np.asarray(interior.coords, dtype=np.float64)[:, ::-1]
                for interior in polygon.interiors
            ),
        )
        for polygon in polygons
    )


class AnnotationSession:
    """Headless annotation state with validated defaults and atomic autosaves."""

    def __init__(
        self,
        path: str | Path,
        *,
        fields: Sequence[AnnotationField | Mapping[str, Any]],
        mode: str,
        source: str,
        annotations: Iterable[PolygonAnnotation] = (),
        autosave: bool = True,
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
        self._annotations: dict[str, PolygonAnnotation] = {}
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
    ) -> AnnotationSession:
        """Load an existing draft, or create empty state when no file exists."""

        path = Path(path)
        schema = _normalize_fields(fields)
        annotations: Iterable[PolygonAnnotation] = ()
        if path.exists():
            loaded = read_annotations_geojson(path, require_complete=False)
            normalized = []
            for annotation in loaded:
                properties = dict(annotation.properties)
                for field in schema:
                    properties.setdefault(field.name, field.default)
                properties.setdefault("mode", mode)
                properties.setdefault("source", source)
                normalized.append(
                    PolygonAnnotation(annotation.geometry, annotation.instance_id, properties)
                )
            annotations = normalized
        return cls(
            path,
            fields=schema,
            mode=mode,
            source=source,
            annotations=annotations,
            autosave=autosave,
        )

    @property
    def annotations(self) -> tuple[PolygonAnnotation, ...]:
        return tuple(self._annotations[key] for key in sorted(self._annotations))

    @property
    def fixed_properties(self) -> dict[str, str]:
        return {"mode": self.mode, "source": self.source}

    def draft_defaults(self) -> dict[str, Any]:
        return {
            **{field.name: field.default for field in self.fields},
            **self.fixed_properties,
        }

    def add(
        self,
        geometry: Polygon | MultiPolygon,
        properties: Mapping[str, Any] | None = None,
        *,
        instance_id: str | None = None,
    ) -> PolygonAnnotation:
        identifier = instance_id or self.new_instance_id()
        if identifier in self._annotations:
            raise ValueError(f"Duplicate annotation instance_id: {identifier}")
        values = self.draft_defaults()
        if properties:
            values.update(properties)
        annotation = PolygonAnnotation(geometry, identifier, values)
        self._validate_annotation(annotation, require_complete=False)
        self._annotations[identifier] = annotation
        self._autosave()
        return annotation

    def update_geometry(
        self, instance_id: str, geometry: Polygon | MultiPolygon
    ) -> PolygonAnnotation:
        current = self._get(instance_id)
        updated = PolygonAnnotation(geometry, instance_id, current.properties)
        self._annotations[instance_id] = updated
        self._autosave()
        return updated

    def update_metadata(
        self, instance_id: str, values: Mapping[str, Any]
    ) -> PolygonAnnotation:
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
        updated = PolygonAnnotation(current.geometry, instance_id, properties)
        self._validate_annotation(updated, require_complete=False)
        self._annotations[instance_id] = updated
        self._autosave()
        return updated

    def delete(self, instance_id: str) -> None:
        self._get(instance_id)
        del self._annotations[instance_id]
        self._autosave()

    def replace_annotations(
        self, annotations: Iterable[PolygonAnnotation], *, save: bool | None = None
    ) -> None:
        replacement: dict[str, PolygonAnnotation] = {}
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
        )

    def _validate_annotation(
        self, annotation: PolygonAnnotation, *, require_complete: bool
    ) -> None:
        if not isinstance(annotation, PolygonAnnotation):
            raise TypeError("annotations must contain PolygonAnnotation objects")
        _validate_properties(
            annotation.properties,
            self.fields,
            self.fixed_properties,
            require_complete=require_complete,
            context=f"Annotation {annotation.instance_id!r}",
        )

    def _get(self, instance_id: str) -> PolygonAnnotation:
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


def _normalize_field_type(value_type: type | str) -> type:
    if isinstance(value_type, str):
        try:
            return _FIELD_TYPES[value_type]
        except KeyError as error:
            raise ValueError(f"Unsupported annotation field type: {value_type!r}") from error
    if value_type not in _FIELD_TYPES.values():
        raise ValueError("Annotation field type must be str, int, float, or bool")
    return value_type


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
        _validate_field_value(field.name, value, field.value_type, field.choices)


def _validate_field_value(
    name: str, value: Any, value_type: type, choices: Sequence[Any]
) -> None:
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


def _validate_geometry(geometry: Any, context: str) -> None:
    if not isinstance(geometry, (Polygon, MultiPolygon)):
        raise ValueError(f"{context} geometry must be a Polygon or MultiPolygon")
    if geometry.is_empty or not geometry.is_valid or geometry.area <= 0:
        raise ValueError(f"{context} has an empty, invalid, or zero-area geometry")
    if not np.isfinite(np.asarray(geometry.bounds)).all():
        raise ValueError(f"{context} has non-finite coordinates")


def _napari_ring_to_xy(values: Any, name: str) -> np.ndarray:
    ring = np.asarray(values, dtype=np.float64)
    if ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 3:
        raise ValueError(f"napari {name} must have shape (n, 2) with at least three points")
    if not np.isfinite(ring).all():
        raise ValueError(f"napari {name} coordinates must be finite")
    return ring[:, ::-1]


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


# Tool-neutral aliases; QuPath-specific compatibility APIs remain in bruegel.qupath.
Annotation = PolygonAnnotation
read_annotation_geojson = read_annotations_geojson
write_annotation_geojson = write_annotations_geojson


__all__ = [
    "Annotation",
    "AnnotationField",
    "AnnotationSession",
    "PolygonAnnotation",
    "annotations_to_geojson",
    "geometry_to_napari_yx",
    "napari_yx_to_geometry",
    "read_annotation_geojson",
    "read_annotations_geojson",
    "validate_annotations_geojson",
    "write_annotation_geojson",
    "write_annotations_geojson",
]
