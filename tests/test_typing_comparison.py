import json

from fastapi.testclient import TestClient
from shapely.geometry import box, mapping

from bruegel.annotation_server import create_annotation_app
from bruegel.typing_comparison import compare_typings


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
