from __future__ import annotations

import copy
import io
import json
import re
import shutil
import subprocess
import zipfile

import numpy as np
import pandas as pd
import pytest
import tifffile
from bruegel.tissuumaps import RETURN_SCHEMA
from shapely.geometry import Point, Polygon, box, mapping
from tissuumaps_schema.v01 import Project

from bruegel import (
    derive_cell_compartments,
    export_tissuumaps_bundle,
    read_tissuumaps_return,
)


@pytest.fixture
def crop():
    pixels = np.arange(64 * 48, dtype=np.uint16).reshape(48, 64)
    return {
        "project_id": "crop-01",
        "title": "Test crop",
        "images": {"DAPI": pixels, "polyT": pixels + 2},
        "transcripts": pd.DataFrame(
            {
                "transcript_id": ["t1", "t2", "t3"],
                "gene": ["Gene A", "Gene B", "Gene A"],
                "x": [102.0, 105.0, 120.0],
                "y": [203.0, 207.5, 215.0],
                "z": [0.0, 1.0, 2.0],
            }
        ),
        "pixel_to_world": [[0.5, 0, 100], [0, 0.75, 200], [0, 0, 1]],
        "coordinate_unit": "micrometer",
        "provenance": {"source": "synthetic", "z_policy": "xy"},
        "gene_colors": {"Gene A": "#00ff00", "Gene B": "#ff00ff"},
    }


def feature(name, label, geometry, **props):
    # Actual TissUUmaps regions2GeoJSON shape: no feature ID; class.name and name.
    return {
        "type": "Feature",
        "geometry": mapping(geometry),
        "properties": {
            "name": name,
            "classification": {"name": label, "color": [255, 0, 0]},
            "collectionIndex": 0,
            **props,
        },
    }


def regions():
    return {
        "type": "FeatureCollection",
        "features": [
            feature("C1", "cell", box(1, 1, 20, 20)),
            feature("N1", "nucleus", box(3, 3, 7, 7)),
            feature("N2", "nucleus", box(10, 10, 14, 14)),
            feature("C2", "cell_no_visible_nucleus", box(25, 1, 45, 20)),
            feature("C3", "cell", box(1, 25, 20, 40)),
            feature("N3", "nucleus", box(30, 25, 35, 30)),
            feature("U1", "uncertain", box(45, 25, 50, 30)),
        ],
    }


def returned(tmp_path, bundle, geojson=None):
    manifest = json.loads(bundle.manifest.read_text())
    result = {
        "schema": RETURN_SCHEMA,
        "bundle_id": bundle.bundle_id,
        "project_id": manifest["project_id"],
        "annotator": "Test annotator",
        "annotations": geojson or regions(),
    }
    path = tmp_path / "returned.annotations.json"
    path.write_text(json.dumps(result))
    return path


def test_portable_project_preserves_pixels_molecules_and_tissuumaps_schema(tmp_path, crop):
    bundle = export_tissuumaps_bundle(tmp_path / "export", **crop)
    with zipfile.ZipFile(bundle.archive) as archive:
        assert set(archive.namelist()) == {
            "project.tmap",
            "image-00.tif",
            "image-01.tif",
            "transcripts.csv",
            "manifest.json",
            "START_HERE.txt",
            "RETURN.html",
        }
        np.testing.assert_array_equal(
            tifffile.imread(io.BytesIO(archive.read("image-00.tif"))), crop["images"]["DAPI"]
        )
        points = pd.read_csv(io.BytesIO(archive.read("transcripts.csv")))
        assert points.transcript_id.tolist() == ["t1", "t2", "t3"]
        np.testing.assert_allclose(points[["x", "y"]], [[4, 4], [10, 10], [40, 20]])
        assert points.z.tolist() == [0, 1, 2]
        project = json.loads(archive.read("project.tmap"))
        Project.model_validate(project)
        assert project["layerVisibilities"] == {"0": True, "1": False}
        assert "mpp" not in project  # anisotropic pixels must not get an incorrect scale bar
        marker = project["markerFiles"][0]
        assert marker["autoLoad"] is True
        assert marker["expectedHeader"]["gb_col"] == "gene"
        assert json.loads(marker["expectedHeader"]["cb_gr_dict"]) == crop["gene_colors"]
        assert marker["expectedRadios"]["cb_gr_dict"] is True
        assert json.loads(archive.read("manifest.json")) == json.loads(bundle.manifest.read_text())
    again = export_tissuumaps_bundle(tmp_path / "same", **crop)
    assert again.bundle_id == bundle.bundle_id
    assert again.archive.read_bytes() == bundle.archive.read_bytes()
    with pytest.raises(FileExistsError):
        export_tissuumaps_bundle(bundle.directory, **crop)


def test_return_round_trip_restores_native_coordinates_and_compartments(tmp_path, crop):
    bundle = export_tissuumaps_bundle(tmp_path / "export", **crop)
    result = read_tissuumaps_return(returned(tmp_path, bundle), manifest=bundle.manifest)
    assert result[0].geometry.bounds == (100.5, 200.75, 110, 215)
    assert all(item.properties["review_status"] == "draft" for item in result)
    parts = derive_cell_compartments(result)
    assert len(parts.cells) == 3 and len(parts.nuclei) == 3
    assert len(parts.cytoplasm) == 2 and len(parts.uncertain) == 1
    by_id = {item.instance_id: item for item in parts.cytoplasm}
    assert len(by_id["cytoplasm:C1"].geometry.interiors) == 2
    assert by_id["cytoplasm:C1"].geometry.area == pytest.approx((19 * 19 - 32) * 0.5 * 0.75)
    assert "cytoplasm:C3" not in by_id  # unannotated nucleus is not evidence of absence
    assert {n.instance_id: n.properties["parent_cell_id"] for n in parts.nuclei} == {
        "N1": "C1",
        "N2": "C1",
        "N3": None,
    }


def test_rotation_reflection_and_holes_survive_the_coordinate_round_trip(tmp_path, crop):
    crop["pixel_to_world"] = [[0, -2, 100], [-3, 0, 200], [0, 0, 1]]
    crop["transcripts"]["x"] = [92, 80, 60]
    crop["transcripts"]["y"] = [188, 170, 80]
    bundle = export_tissuumaps_bundle(tmp_path / "export", **crop)
    polygon = Polygon(
        [(1, 1), (20, 1), (20, 20), (1, 20)], holes=[[(3, 3), (5, 3), (5, 5), (3, 5)]]
    )
    upload = {"type": "FeatureCollection", "features": [feature("C", "cell", polygon)]}
    (annotation,) = read_tissuumaps_return(
        returned(tmp_path, bundle, upload), manifest=bundle.manifest
    )
    assert annotation.geometry.bounds == (60, 140, 98, 197)
    assert len(annotation.geometry.interiors) == 1
    assert annotation.geometry.area == pytest.approx((361 - 4) * 6)


@pytest.mark.parametrize(
    "mutation, match",
    [
        (lambda p: p.update(bundle_id="0" * 64), "different annotation bundle"),
        (lambda p: p.update(project_id="wrong"), "different project"),
        (lambda p: p.update(annotator=""), "annotator"),
        (
            lambda p: p["annotations"]["features"][0].update(geometry=mapping(Point(3, 3))),
            "geometry type",
        ),
        (
            lambda p: p["annotations"]["features"][0].update(
                geometry=mapping(Polygon([(1, 1, 1), (5, 1, 1), (5, 5, 1), (1, 5, 1)]))
            ),
            "2D",
        ),
        (lambda p: p["annotations"]["features"][0]["properties"].update(name="N1"), "Duplicate"),
        (
            lambda p: p["annotations"]["features"][0]["properties"].update(
                classification={"name": "typo"}
            ),
            "unsupported class",
        ),
        (
            lambda p: p["annotations"]["features"][0]["properties"].update(collectionIndex=1),
            "first image",
        ),
        (
            lambda p: p["annotations"]["features"][0].update(geometry=mapping(box(-1, 1, 3, 3))),
            "image bounds",
        ),
        (
            lambda p: p["annotations"]["features"][0].update(
                geometry=mapping(Polygon([(1, 1), (5, 5), (1, 5), (5, 1)]))
            ),
            "invalid geometry",
        ),
    ],
)
def test_bad_returns_fail_before_import(tmp_path, crop, mutation, match):
    bundle = export_tissuumaps_bundle(tmp_path / "export", **crop)
    path = returned(tmp_path, bundle)
    value = json.loads(path.read_text())
    mutation(value)
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match=match):
        read_tissuumaps_return(path, manifest=bundle.manifest)


def test_manifest_tampering_and_declared_field_bounds_are_rejected(tmp_path, crop):
    crop["annotation_bounds_world"] = [101, 201, 125, 230]
    bundle = export_tissuumaps_bundle(tmp_path / "export", **crop)
    path = returned(tmp_path, bundle)
    with pytest.raises(ValueError, match="annotation field"):
        read_tissuumaps_return(path, manifest=bundle.manifest)
    manifest = json.loads(bundle.manifest.read_text())
    manifest["pixel_to_world"][0][2] += 10
    with pytest.raises(ValueError, match="manifest identity"):
        read_tissuumaps_return(path, manifest=manifest)


@pytest.mark.parametrize(
    "features, match",
    [
        (
            [feature("C1", "cell", box(1, 1, 10, 10)), feature("C2", "cell", box(5, 5, 20, 20))],
            "overlapping cell",
        ),
        (
            [
                feature("N1", "nucleus", box(1, 1, 10, 10)),
                feature("N2", "nucleus", box(5, 5, 20, 20)),
            ],
            "overlapping nucleus",
        ),
        (
            [feature("C", "cell", box(1, 1, 10, 10)), feature("N", "nucleus", box(5, 5, 15, 15))],
            "crosses",
        ),
        (
            [
                feature("C", "cell_no_visible_nucleus", box(1, 1, 10, 10)),
                feature("N", "nucleus", box(3, 3, 5, 5)),
            ],
            "no visible nucleus",
        ),
    ],
)
def test_compartment_inconsistencies_are_not_silently_repaired(tmp_path, crop, features, match):
    bundle = export_tissuumaps_bundle(tmp_path / "export", **crop)
    upload = {"type": "FeatureCollection", "features": features}
    values = read_tissuumaps_return(returned(tmp_path, bundle, upload), manifest=bundle.manifest)
    with pytest.raises(ValueError, match=match):
        derive_cell_compartments(values)


def test_export_rejects_bad_registration_or_duplicate_molecules(tmp_path, crop):
    invalid = copy.deepcopy(crop)
    invalid["images"]["polyT"] = np.zeros((2, 2), dtype=np.uint16)
    with pytest.raises(ValueError, match="registered pixel grid"):
        export_tissuumaps_bundle(tmp_path / "bad-grid", **invalid)
    invalid = copy.deepcopy(crop)
    invalid["transcripts"]["transcript_id"] = ["same"] * 3
    with pytest.raises(ValueError, match="unique"):
        export_tissuumaps_bundle(tmp_path / "bad-ids", **invalid)
    invalid = copy.deepcopy(crop)
    invalid["pixel_to_world"] = np.zeros((3, 3))
    with pytest.raises(ValueError, match="affine"):
        export_tissuumaps_bundle(tmp_path / "bad-transform", **invalid)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(
    shutil.which("node") is None, reason="Node is needed for the offline page check"
)
def test_offline_return_page_produces_a_readable_bound_upload(tmp_path, crop):
    crop["title"] = "<script>alert(1)</script>"
    bundle = export_tissuumaps_bundle(tmp_path / "export", **crop)
    with zipfile.ZipFile(bundle.archive) as archive:
        page = archive.read("RETURN.html").decode()
    assert "&lt;script&gt;" in page
    script = re.search(r"<script>(.*?)</script>", page, re.DOTALL)[1]
    harness = "const document={getElementById:()=>({addEventListener:()=>{}})};\n"
    harness += script
    harness += (
        "\nprocess.stdout.write(JSON.stringify(makeReturn("
        + json.dumps(regions())
        + ", 'Tester')));"
    )
    output = subprocess.run(
        ["node", "-e", harness], check=True, capture_output=True, text=True
    ).stdout
    path = tmp_path / "browser-return.json"
    path.write_text(output)
    assert len(read_tissuumaps_return(path, manifest=bundle.manifest)) == 7
