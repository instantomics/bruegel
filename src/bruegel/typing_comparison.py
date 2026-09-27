from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import STRtree, set_precision
from shapely.geometry import GeometryCollection, mapping, shape
from shapely.ops import unary_union


def _cells(document: dict[str, Any], *, include_regions: bool = False) -> list[dict[str, Any]]:
    cells = []
    ids = set()
    for feature in document["features"]:
        properties = feature.get("properties", {})
        kind = properties.get("annotation_kind")
        if kind not in (
            (None, "Cell", "Type region") if include_regions else (None, "Cell")
        ) or feature["geometry"]["type"] not in (
            "Polygon",
            "MultiPolygon",
        ):
            continue
        identifier = str(feature.get("id", properties.get("instance_id", "")))
        if not identifier or identifier in ids:
            raise ValueError("comparison cells require unique nonempty IDs")
        ids.add(identifier)
        polygon = shape(feature["geometry"])
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError(f"invalid comparison polygon: {identifier}")
        cells.append({"id": identifier, "polygon": polygon, "properties": properties})
    return sorted(cells, key=lambda cell: cell["id"])


def compare_type_areas(
    reference: dict[str, Any], prediction: dict[str, Any], type_mapping: dict[str, list[str]]
) -> dict[str, Any]:
    """Top-type spatial agreement against current annotations, without cell matching."""
    truth = _cells(reference, include_regions=True)
    predicted = _cells(prediction, include_regions=True)

    def regions(cells, manual):
        grouped = {}
        for cell in cells:
            props = cell["properties"]
            if manual:
                labels = filter(
                    None, [props.get("cell_type"), *props.get("cell_type_candidates", [])]
                )
                types = frozenset(t for label in labels for t in type_mapping.get(label, [label]))
            else:
                probabilities = props.get("type_probabilities", {})
                if probabilities:
                    if any(
                        not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1
                        for p in probabilities.values()
                    ) or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-6):
                        raise ValueError(
                            "type probabilities must be finite, in [0, 1], and sum to one"
                        )
                    best = min(probabilities, key=lambda label: (-probabilities[label], label))
                else:
                    best = props.get("cell_type")
                types = frozenset([best]) if best else frozenset()
            # Derived display geometry only: align subpixel roundoff before
            # unions/intersections of nearly coincident imported boundaries.
            grouped.setdefault(types, []).append(set_precision(cell["polygon"], 1e-6))
        return {types: unary_union(polygons) for types, polygons in grouped.items()}

    def conflicts(groups):
        typed = [(types, geom) for types, geom in groups.items() if types]
        return unary_union(
            [
                polygonal(left.intersection(right))
                for i, (a, left) in enumerate(typed)
                for b, right in typed[i + 1 :]
                if a != b
            ]
        )

    def polygonal(geometry):
        if geometry.geom_type in ("Polygon", "MultiPolygon"):
            return geometry
        if geometry.geom_type == "GeometryCollection":
            return unary_union([polygonal(part) for part in geometry.geoms])
        return GeometryCollection()

    manual = regions(truth, True)
    model = regions(predicted, False)
    manual_all = unary_union(list(manual.values()))
    prediction_all = unary_union(list(model.values()))
    manual_unknown = unary_union([manual.get(frozenset(), GeometryCollection()), conflicts(manual)])
    prediction_unknown = unary_union(
        [model.get(frozenset(), GeometryCollection()), conflicts(model)]
    )
    features = []
    areas = {
        status: 0.0
        for status in (
            "agreement",
            "disagreement",
            "untyped",
            "unmatched_prediction",
            "unmatched_reference",
        )
    }

    def emit(geometry, status, label=None, reference_types=()):
        if geometry.is_empty or geometry.area <= 0:
            return
        geometry = polygonal(geometry)
        if geometry.is_empty or geometry.area <= 0:
            return
        areas[status] += geometry.area
        features.append(
            {
                "type": "Feature",
                "id": f"area-{len(features)}",
                "geometry": mapping(geometry),
                "properties": {
                    "status": status,
                    "cell_type": label,
                    "reference_types": sorted(reference_types),
                },
            }
        )

    for types, geometry in model.items():
        if not types:
            continue
        (label,) = types
        geometry = geometry.difference(prediction_unknown)
        accepted = unary_union([g for labels, g in manual.items() if label in labels]).difference(
            manual_unknown
        )
        agree = geometry.intersection(accepted)
        emit(agree, "agreement", label)
        for reference_types, reference_geometry in manual.items():
            if reference_types and label not in reference_types:
                emit(
                    geometry.intersection(reference_geometry.difference(manual_unknown)),
                    "disagreement",
                    label,
                    reference_types,
                )
        emit(geometry.intersection(manual_unknown), "untyped", label)
        emit(geometry.difference(manual_all), "unmatched_prediction", label)
    emit(prediction_unknown.intersection(manual_all), "untyped")
    emit(prediction_unknown.difference(manual_all), "unmatched_prediction")
    emit(manual_all.difference(prediction_all), "unmatched_reference")
    return {
        "geojson": {"type": "FeatureCollection", "features": features},
        "areas": areas,
        "total_area": sum(areas.values()),
        "reference_count": len(truth),
        "prediction_count": len(predicted),
    }


def compare_typings(
    reference: dict[str, Any], prediction: dict[str, Any], type_mapping: dict[str, list[str]]
) -> dict[str, Any]:
    """Compare live manual cells; not a benchmark score or full-field false-positive rate."""
    truth, predicted = _cells(reference), _cells(prediction)
    # Keep this interactive operation bounded. Larger projects should compare a crop.
    if len(truth) * len(predicted) > 10_000_000:
        raise ValueError("comparison exceeds 10 million cell pairs; select a smaller field")
    overlaps = np.zeros((len(truth), len(predicted)))
    tree = STRtree([cell["polygon"] for cell in predicted])
    for i, cell in enumerate(truth):
        for j in tree.query(cell["polygon"], predicate="intersects"):
            other = predicted[j]["polygon"]
            intersection = cell["polygon"].intersection(other).area
            iou = intersection / (cell["polygon"].area + other.area - intersection)
            if iou >= 0.5:
                overlaps[i, j] = iou
    rows, columns = linear_sum_assignment(overlaps, maximize=True)
    matched = {int(i): int(j) for i, j in zip(rows, columns) if overlaps[i, j] >= 0.5}
    used = set(matched.values())
    records = []
    for i, cell in enumerate(truth):
        props = cell["properties"]
        labels = list(
            dict.fromkeys(
                filter(None, [props.get("cell_type"), *props.get("cell_type_candidates", [])])
            )
        )
        accepted = sorted(
            {target for label in labels for target in type_mapping.get(label, [label])}
        )
        row = {
            "reference_id": cell["id"],
            "reference_types": labels,
            "accepted_types": accepted,
            "prediction_id": None,
            "iou": None,
            "predicted_type": None,
            "probabilities": {},
            "accepted_probability": None,
            "status": "unmatched_reference",
        }
        if i in matched:
            j = matched[i]
            candidate = predicted[j]
            probabilities = candidate["properties"].get("type_probabilities", {})
            if probabilities:
                if any(
                    not isinstance(p, (int, float)) or not math.isfinite(p) or p < 0 or p > 1
                    for p in probabilities.values()
                ):
                    raise ValueError("type probabilities must be finite values in [0, 1]")
                if not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-6):
                    raise ValueError("type probabilities must sum to one")
                best = min(probabilities, key=lambda label: (-probabilities[label], label))
            else:
                best = candidate["properties"].get("cell_type")
            row.update(
                prediction_id=candidate["id"],
                iou=float(overlaps[i, j]),
                predicted_type=best,
                probabilities=probabilities,
                accepted_probability=sum(probabilities.get(label, 0) for label in accepted)
                if probabilities and accepted
                else None,
                status=(
                    "untyped"
                    if not best or not accepted
                    else "agreement"
                    if best in accepted
                    else "disagreement"
                ),
            )
        records.append(row)
    for j, cell in enumerate(predicted):
        if j not in used:
            probabilities = cell["properties"].get("type_probabilities", {})
            records.append(
                {
                    "reference_id": None,
                    "reference_types": [],
                    "accepted_types": [],
                    "prediction_id": cell["id"],
                    "iou": None,
                    "predicted_type": min(
                        probabilities, key=lambda label: (-probabilities[label], label)
                    )
                    if probabilities
                    else cell["properties"].get("cell_type"),
                    "probabilities": probabilities,
                    "accepted_probability": None,
                    "status": "unmatched_prediction",
                }
            )
    return {
        "minimum_iou": 0.5,
        "reference_count": len(truth),
        "prediction_count": len(predicted),
        "matched_count": len(matched),
        "counts": dict(Counter(row["status"] for row in records)),
        "rows": records,
    }
