import json

import pytest
from fastapi.testclient import TestClient
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from bruegel.annotation_server import create_annotation_app
from bruegel.typing_comparison import compare_type_areas, compare_typings


def cell(identifier, bounds, **properties):
    return {
        "type": "Feature",
        "id": identifier,
        "geometry": mapping(box(*bounds)),
        "properties": {"annotation_kind": "Cell", **properties},
    }


def collection(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def test_split_cannot_reuse_manual_cell_and_typing_preserves_ambiguity():
    manual = collection(
        cell("a", (0, 0, 2, 1), cell_type="Hepatocytes", cell_type_candidates=["Endothelium"]),
        cell("b", (5, 0, 6, 1), cell_type="Hepatocytes"),
        cell("n", (0, 0, 0.2, 0.2), annotation_kind="Nucleus"),
        cell("type-area", (10, 0, 11, 1), annotation_kind="Type region", cell_type="Hepatocytes"),
    )
    predicted = collection(
        cell("p1", (0, 0, 1, 1), type_probabilities={"EC": 0.6, "Hep": 0.3, "Other": 0.1}),
        cell("p2", (1, 0, 2, 1), type_probabilities={"Hep": 1.0}),
        cell("p3", (10, 0, 11, 1), type_probabilities={"Hep": 1.0}),
    )
    result = compare_typings(manual, predicted, {"Hepatocytes": ["Hep"], "Endothelium": ["EC"]})
    assert result["reference_count"] == 2
    assert result["matched_count"] == 1
    assert result["counts"] == {"agreement": 1, "unmatched_reference": 1, "unmatched_prediction": 2}
    assert result["rows"][0]["accepted_probability"] == 0.8999999999999999
    assert result["rows"][0]["iou"] == 0.5
    assert result["rows"][0]["probabilities"]["Other"] == 0.1


def test_area_agreement_ignores_cell_splits_and_partitions_disagreements():
    manual = collection(
        cell("a", (0, 0, 4, 1), cell_type="Hepatocytes"),
        cell("b", (4, 0, 5, 1), cell_type="EC"),
        cell("region", (8, 0, 9, 1), annotation_kind="Type region", cell_type="Hepatocytes"),
    )
    predictions = collection(
        *(cell(f"p{i}", (i, 0, i + 1, 1), type_probabilities={"Hep": 1.0}) for i in range(6))
    )
    result = compare_type_areas(manual, predictions, {"Hepatocytes": ["Hep"]})
    assert compare_typings(manual, predictions, {"Hepatocytes": ["Hep"]})["matched_count"] == 1
    assert result["areas"] == {
        "agreement": 4.0,
        "disagreement": 1.0,
        "untyped": 0.0,
        "unmatched_prediction": 1.0,
        "unmatched_reference": 1.0,
    }
    shapes = [shape(f["geometry"]) for f in result["geojson"]["features"]]
    assert sum(g.area for g in shapes) == unary_union(shapes).area == 7


def test_area_agreement_accepts_ambiguous_types_but_shades_conflicts_and_absent_types():
    manual = collection(
        cell("a", (0, 0, 2, 1), cell_type="A", cell_type_candidates=["B"]),
        cell("b", (1, 0, 3, 1), cell_type="C"),
        cell("u", (3, 0, 4, 1)),
    )
    prediction = collection(cell("p", (0, 0, 4, 1), type_probabilities={"B": 0.7, "C": 0.3}))
    result = compare_type_areas(manual, prediction, {})
    assert result["areas"]["agreement"] == 1
    assert result["areas"]["disagreement"] == 1
    assert result["areas"]["untyped"] == 2
    assert result["total_area"] == 4
    unknown = compare_type_areas(manual, collection(cell("p", (0, 0, 4, 1))), {})
    assert unknown["areas"]["untyped"] == 4
    invalid = collection(cell("p", (0, 0, 4, 1), type_probabilities={"B": float("nan")}))
    with pytest.raises(ValueError, match="probabilities"):
        compare_type_areas(manual, invalid, {})


def test_touching_boundaries_and_subpixel_slivers_do_not_become_uncertain_regions():
    manual = collection(
        cell("a", (0, 0, 2, 2), cell_type="A"),
        cell("b", (2 - 1e-12, 0, 4, 2), cell_type="B"),
        cell("c", (1, 1, 3, 2), cell_type="C"),
    )
    prediction = collection(cell("p", (0, 0, 4, 2), type_probabilities={"A": 1.0}))
    result = compare_type_areas(manual, prediction, {})
    assert result["areas"]["agreement"] == 3
    assert result["areas"]["disagreement"] == 3
    assert result["areas"]["untyped"] == 2
    assert all(
        shape(f["geometry"]).geom_type in ("Polygon", "MultiPolygon")
        for f in result["geojson"]["features"]
    )


def test_disagreement_regions_retain_both_types_and_do_not_choose_an_ambiguous_label():
    manual = collection(
        cell("a", (0, 0, 1, 1), cell_type="Hepatocytes"),
        cell("b", (1, 0, 2, 1), cell_type="Endothelium"),
        cell(
            "ambiguous", (2, 0, 3, 1), cell_type="Hepatocytes", cell_type_candidates=["Endothelium"]
        ),
    )
    prediction = collection(cell("p", (0, 0, 4, 1), type_probabilities={"MF": 1.0}))
    result = compare_type_areas(manual, prediction, {"Hepatocytes": ["Hep"], "Endothelium": ["EC"]})
    disagreements = [
        f for f in result["geojson"]["features"] if f["properties"]["status"] == "disagreement"
    ]
    assert {tuple(f["properties"]["reference_types"]) for f in disagreements} == {
        ("Hep",),
        ("EC",),
        ("EC", "Hep"),
    }
    assert all(f["properties"]["cell_type"] == "MF" for f in disagreements)
    assert all(shape(f["geometry"]).area == 1 for f in disagreements)
    unannotated = next(
        f
        for f in result["geojson"]["features"]
        if f["properties"]["status"] == "unmatched_prediction"
    )
    assert unannotated["properties"]["reference_types"] == []
    assert result["areas"]["disagreement"] == 3
    assert result["areas"]["unmatched_prediction"] == 1


def test_import_is_discovered_live_readonly_and_compares_latest_manual(tmp_path):
    (tmp_path / "bruegel.toml").write_text("""schema_version = 1
[[projects]]
project_id = "sample"
title = "Sample"
dataset_id = "field"
output_path = "output"
coordinate_extent = [0.0, 0.0, 20.0, 20.0]
rasters = [{raster_id = "image", path = "output/image.zarr"}]
[[projects.groups]]
group_id = "manual"
geometry_types = ["polygon"]
editable = true
draft_path = "output/manual.geojson"
export_path = "output/reviewed.geojson"
""")
    output = tmp_path / "output"
    output.mkdir()
    manual = collection(cell("a", (0, 0, 2, 2), cell_type="Hepatocytes"))
    (output / "manual.geojson").write_text(json.dumps(manual))
    app = create_annotation_app([tmp_path])
    client = TestClient(app)
    # Publish after server construction: imports must appear without restart.
    imported = output / "imports/candidate"
    imported.mkdir(parents=True)
    (imported / "cells.geojson").write_text(
        json.dumps(
            collection(
                cell(
                    "p",
                    (0, 0, 2, 2),
                    cell_type="Hepatocytes",
                    type_probabilities={"Hep": 0.8, "EC": 0.2},
                )
            )
        )
    )
    (imported / "layer.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "project_id": "sample",
                "group": {
                    "group_id": "candidate",
                    "geometry_types": ["polygon"],
                    "editable": False,
                    "reviewed_path": "cells.geojson",
                    "comparison": {
                        "reference_group_id": "manual",
                        "type_mapping": {"Hepatocytes": ["Hep"]},
                    },
                },
            }
        )
    )
    descriptor = client.get("/api/v1/annotations/sample").json()
    group = next(group for group in descriptor["groups"] if group["group_id"] == "candidate")
    assert group["editable"] is False and group["export_url"] is None
    payload = client.get(group["url"]).json()
    assert payload["geojson"]["features"][0]["properties"]["type_probabilities"] == {
        "Hep": 0.8,
        "EC": 0.2,
    }
    result = client.get(group["comparison_url"]).json()
    assert result["counts"] == {"agreement": 1}
    before = (output / "manual.geojson").read_bytes()
    assert before == json.dumps(manual).encode()
    manual["features"][0]["properties"]["cell_type"] = "EC"
    (output / "manual.geojson").write_text(json.dumps(manual))
    changed = client.get(group["comparison_url"]).json()
    assert changed["counts"] == {"disagreement": 1}
    assert result["reference_revision"] != changed["reference_revision"]
    area = client.get(group["comparison_url"] + "?view=areas").json()
    assert area["areas"]["disagreement"] == 4
    assert area["reference_revision"] == changed["reference_revision"]
    assert area["prediction_revision"] == changed["prediction_revision"]
