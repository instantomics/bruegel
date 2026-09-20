from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely import STRtree
from shapely.geometry import shape


def _cells(document: dict[str, Any]) -> list[dict[str, Any]]:
    cells = []
    ids = set()
    for feature in document["features"]:
        properties = feature.get("properties", {})
        kind = properties.get("annotation_kind")
        if kind not in (None, "Cell") or feature["geometry"]["type"] not in (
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
