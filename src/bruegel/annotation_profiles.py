from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon

from .annotations import VectorAnnotation

_MIN_NUCLEUS_CELL_OVERLAP = 0.8


def _nucleus_cell_overlap(cell: VectorAnnotation, nucleus: VectorAnnotation) -> float:
    if nucleus.geometry.area <= 0:
        return 0.0
    return cell.geometry.intersection(nucleus.geometry).area / nucleus.geometry.area


@dataclass(frozen=True)
class CellNucleusDiagnostic:
    code: Literal["multiple_containing_cells"]
    nucleus_id: str
    parent_cell_id: str
    containing_cell_ids: tuple[str, ...]


@dataclass(frozen=True)
class CellNucleusReconciliation:
    annotations: tuple[VectorAnnotation, ...]
    diagnostics: tuple[CellNucleusDiagnostic, ...]


def upgrade_legacy_cell_nucleus_annotations(
    annotations: Iterable[VectorAnnotation],
) -> tuple[VectorAnnotation, ...]:
    """Normalize the previously shipped Lhx2 annotation fields without guessing missing roles."""

    upgraded: list[VectorAnnotation] = []
    for annotation in annotations:
        properties = dict(annotation.properties)
        kind = properties.get("annotation_kind")
        if kind in {"Cell with visible nucleus", "Cell without visible nucleus"}:
            properties["annotation_kind"] = "Cell"
        if properties.get("cell_type") == "Uncertain":
            properties["cell_type"] = None
        properties.setdefault("cell_type_candidates", [])
        properties.setdefault("parent_cell_id", None)
        properties.setdefault("empty_region_type", None)
        properties.pop("review_status", None)
        upgraded.append(VectorAnnotation(annotation.geometry, annotation.instance_id, properties))
    return tuple(upgraded)


def reconcile_cell_nucleus_annotations(
    annotations: Iterable[VectorAnnotation],
) -> CellNucleusReconciliation:
    """Recompute parent links and synchronize paired nucleus classification."""

    items = tuple(annotations)
    _validate_unique_polygon_annotations(items)
    cells = tuple(item for item in items if item.properties.get("annotation_kind") == "Cell")
    # Only cells whose bounding boxes touch a nucleus can overlap it.
    cell_index = STRtree([cell.geometry for cell in cells])
    reconciled: list[VectorAnnotation] = []
    diagnostics: list[CellNucleusDiagnostic] = []

    for annotation in items:
        properties = dict(annotation.properties)
        kind = properties.get("annotation_kind")
        if kind in {"Cell", "Type region"}:
            properties["parent_cell_id"] = None
            properties["empty_region_type"] = None
        elif kind == "Nucleus":
            properties["empty_region_type"] = None
            overlaps = tuple(
                (_nucleus_cell_overlap(cells[index], annotation), cells[index])
                for index in cell_index.query(annotation.geometry)
            )
            containing = sorted(
                (item for item in overlaps if item[0] >= _MIN_NUCLEUS_CELL_OVERLAP),
                key=lambda item: (-item[0], item[1].geometry.area, item[1].instance_id),
            )
            if containing:
                parent = containing[0][1]
                properties["parent_cell_id"] = parent.instance_id
                properties["cell_type"] = parent.properties.get("cell_type")
                parent_candidates = parent.properties.get("cell_type_candidates")
                properties["cell_type_candidates"] = (
                    list(parent_candidates) if isinstance(parent_candidates, list) else []
                )
                if len(containing) > 1:
                    diagnostics.append(
                        CellNucleusDiagnostic(
                            code="multiple_containing_cells",
                            nucleus_id=annotation.instance_id,
                            parent_cell_id=parent.instance_id,
                            containing_cell_ids=tuple(cell.instance_id for _, cell in containing),
                        )
                    )
            else:
                properties["parent_cell_id"] = None
                candidates = properties.get("cell_type_candidates")
                candidate_values = list(candidates) if isinstance(candidates, list) else []
                primary = properties.get("cell_type")
                properties["cell_type_candidates"] = [
                    candidate
                    for candidate in dict.fromkeys(candidate_values)
                    if candidate != primary
                ]
        elif kind is None:
            properties["parent_cell_id"] = None
            properties["empty_region_type"] = None
            candidates = properties.get("cell_type_candidates")
            candidate_values = list(candidates) if isinstance(candidates, list) else []
            primary = properties.get("cell_type")
            properties["cell_type_candidates"] = [
                candidate for candidate in dict.fromkeys(candidate_values) if candidate != primary
            ]
        else:
            properties["parent_cell_id"] = None
            properties["cell_type"] = None
            properties["cell_type_candidates"] = []
        reconciled.append(VectorAnnotation(annotation.geometry, annotation.instance_id, properties))

    return CellNucleusReconciliation(tuple(reconciled), tuple(diagnostics))


def validate_cell_nucleus_annotations(
    annotations: Iterable[VectorAnnotation], *, final: bool = False
) -> None:
    """Validate profile invariants, including final-export cell completeness."""

    items = tuple(annotations)
    _validate_unique_polygon_annotations(items)
    by_id = {item.instance_id: item for item in items}
    for annotation in items:
        properties = annotation.properties
        kind = properties.get("annotation_kind")
        if kind is None and not final:
            continue
        if kind not in {"Cell", "Nucleus", "Empty", "Type region"}:
            raise ValueError(
                f"Annotation {annotation.instance_id!r} must have annotation_kind Cell, Nucleus, Empty, or Type region"
            )
        empty_region_type = properties.get("empty_region_type")
        if kind == "Empty":
            if not isinstance(empty_region_type, str) or not empty_region_type.strip():
                raise ValueError(
                    f"Empty annotation {annotation.instance_id!r} requires empty_region_type"
                )
            if properties.get("parent_cell_id") is not None:
                raise ValueError(
                    f"Empty annotation {annotation.instance_id!r} cannot have parent_cell_id"
                )
            if properties.get("cell_type") is not None or properties.get(
                "cell_type_candidates"
            ) not in (None, []):
                raise ValueError(
                    f"Empty annotation {annotation.instance_id!r} cannot imply cell identity"
                )
            continue
        if empty_region_type is not None:
            raise ValueError(
                f"{kind} annotation {annotation.instance_id!r} cannot have empty_region_type"
            )
        primary = properties.get("cell_type")
        candidates = properties.get("cell_type_candidates")
        candidate_values = [] if candidates is None else candidates
        if not isinstance(candidate_values, list):
            raise TypeError(
                f"Annotation {annotation.instance_id!r} cell_type_candidates must be an array"
            )
        if len(candidate_values) != len(set(candidate_values)):
            raise ValueError(
                f"Annotation {annotation.instance_id!r} cell_type_candidates must be unique"
            )
        if primary is not None and primary in candidate_values:
            raise ValueError(
                f"Annotation {annotation.instance_id!r} primary cell_type cannot also be a candidate"
            )

        parent_id = properties.get("parent_cell_id")
        if kind in {"Cell", "Type region"}:
            if parent_id is not None:
                raise ValueError(f"{kind} {annotation.instance_id!r} cannot have parent_cell_id")
            if final and primary is None and not candidate_values:
                raise ValueError(
                    f"{kind} {annotation.instance_id!r} requires a primary cell_type or candidate"
                )
            continue

        if parent_id is None:
            continue
        parent = by_id.get(parent_id)
        if parent is None or parent.properties.get("annotation_kind") != "Cell":
            raise ValueError(f"Nucleus {annotation.instance_id!r} parent_cell_id must name a Cell")
        if _nucleus_cell_overlap(parent, annotation) < _MIN_NUCLEUS_CELL_OVERLAP:
            raise ValueError(
                f"Nucleus {annotation.instance_id!r} overlaps less than 80% with its parent Cell"
            )
        parent_candidates = parent.properties.get("cell_type_candidates")
        expected_candidates = [] if parent_candidates is None else parent_candidates
        if primary != parent.properties.get("cell_type") or candidate_values != expected_candidates:
            raise ValueError(
                f"Nucleus {annotation.instance_id!r} classification must match its parent Cell"
            )


def _validate_unique_polygon_annotations(annotations: tuple[VectorAnnotation, ...]) -> None:
    identifiers: set[str] = set()
    for annotation in annotations:
        if not isinstance(annotation, VectorAnnotation):
            raise TypeError("annotations must contain VectorAnnotation objects")
        if annotation.instance_id in identifiers:
            raise ValueError(f"Duplicate annotation instance_id: {annotation.instance_id}")
        identifiers.add(annotation.instance_id)
        if not isinstance(annotation.geometry, (Polygon, MultiPolygon)):
            raise TypeError(
                f"Annotation {annotation.instance_id!r} must have polygon geometry for cell_nucleus"
            )


__all__ = [
    "CellNucleusDiagnostic",
    "CellNucleusReconciliation",
    "reconcile_cell_nucleus_annotations",
    "upgrade_legacy_cell_nucleus_annotations",
    "validate_cell_nucleus_annotations",
]
