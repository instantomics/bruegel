from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zarr
from fastapi.testclient import TestClient
from PIL import Image
from shapely.geometry import shape

from bruegel import annotation_server
from bruegel.annotation_projects import ManifestError, discover_annotation_projects
from bruegel.annotation_server import _load_overlay, create_annotation_app
from bruegel.annotations import normalize_polygon_annotations
from bruegel.direct_view import DirectSpatialView, encode_direct_view, resolve_direct_view

EMPTY = {"type": "FeatureCollection", "features": []}


def _write_project(root: Path) -> None:
    image_path = root / "input" / "image.ome.zarr"
    image_path.parent.mkdir(exist_ok=True)
    group = zarr.open_group(str(image_path), mode="w", zarr_version=2)
    level_zero = group.create_dataset("0", shape=(3, 515, 517), chunks=(3, 64, 64), dtype="u1")
    for channel, value in enumerate((20, 80, 140)):
        level_zero[channel, :, :] = value
    level_one = group.create_dataset("1", shape=(3, 258, 259), chunks=(3, 64, 64), dtype="u1")
    for channel, value in enumerate((30, 90, 150)):
        level_one[channel, :, :] = value
    group.attrs["multiscales"] = [
        {
            "version": "0.4",
            "axes": [
                {"name": "c", "type": "channel"},
                {"name": "y", "type": "space"},
                {"name": "x", "type": "space"},
            ],
            "datasets": [{"path": "0"}, {"path": "1"}],
        }
    ]
    group.attrs["bruegel"] = {"original_shape_yx": [515, 517]}
    np.savez(
        root / "input" / "points.npz",
        coordinates_yx=np.array([[10.0, 20.0], [514.0, 516.0]]),
        scores=np.array([0.25, 0.9]),
        inverse_scores=np.array([0.9, 0.25]),
    )
    pq.write_table(
        pa.table(
            {
                "y": [10.0, 514.0],
                "x": [20.0, 516.0],
                "value": [0.25, 0.9],
                "gene": pa.array(["EPCAM", "ACTB"], type=pa.binary()),
            }
        ),
        root / "input" / "points.parquet",
    )
    reviewed = root / "annotations" / "reviewed.geojson"
    reviewed.parent.mkdir(exist_ok=True)
    reviewed.write_text(json.dumps(EMPTY), encoding="utf-8")
    (root / "bruegel.toml").write_text(
        """
schema_version = 1

[[projects]]
project_id = "sample"
title = "Synthetic sample"
description = "Backend integration fixture"
dataset_id = "dataset-1"
output_path = "output/annotation_projects/sample"
coordinate_extent = [0.0, 0.0, 517.0, 515.0]
axis_convention = "x_y"
units = "pixels"

[[projects.rasters]]
raster_id = "histology"
path = "input/image.ome.zarr"

[[projects.overlays]]
overlay_id = "score"
path = "input/points.npz"
format = "npz"
coordinates_key = "coordinates_yx"
values_key = "scores"

[[projects.overlays]]
overlay_id = "parquet_score"
path = "input/points.parquet"
format = "parquet"
coordinate_columns_yx = ["y", "x"]
value_column = "value"
category_column = "gene"

[[projects.overlays]]
overlay_id = "inverse_score"
path = "input/points.npz"
format = "npz"
coordinates_key = "coordinates_yx"
values_key = "inverse_scores"

[[projects.groups]]
group_id = "regions"
geometry_types = ["polygon", "point", "path"]
editable = true
reviewed_path = "annotations/reviewed.geojson"
draft_path = "output/annotation_projects/sample/drafts/regions.geojson"
export_path = "annotations/exported.geojson"
generated_initial_path = "output/annotation_projects/sample/initial/regions.geojson"
reviewed_field = "review_status"
reviewed_value = "reviewed"
fixed_properties = { source = "dataset-1" }

[[projects.groups.fields]]
name = "review_status"
value_type = "str"
default = "draft"
choices = ["draft", "reviewed"]
required = true

[[projects.groups.fields]]
name = "confidence"
value_type = "float"
required = true
minimum = 0.0
maximum = 1.0

[[projects.groups]]
group_id = "reference"
geometry_types = ["polygon"]
editable = false
reviewed_path = "annotations/reviewed.geojson"
""".strip()
        + "\n",
        encoding="utf-8",
    )


def _write_category_scaling_project(root: Path, project_id: str, genes: list[str]) -> None:
    _write_project(root)
    manifest = root / "bruegel.toml"
    text = manifest.read_text(encoding="utf-8")
    text = text.replace('project_id = "sample"', f'project_id = "{project_id}"')
    text = text.replace(
        'category_column = "gene"',
        'category_column = "gene"\ncategory_scaling_group = "transcript-panel"',
    )
    manifest.write_text(text, encoding="utf-8")
    pq.write_table(
        pa.table(
            {
                "y": [float(index) for index in range(len(genes))],
                "x": [float(index) for index in range(len(genes))],
                "value": [1.0] * len(genes),
                "gene": genes,
            }
        ),
        root / "input" / "points.parquet",
    )


@pytest.fixture
def project_client(tmp_path: Path) -> tuple[TestClient, Path]:
    root = tmp_path / "nested" / "source"
    root.mkdir(parents=True)
    _write_project(root)
    catalog = discover_annotation_projects([tmp_path])
    return TestClient(create_annotation_app(catalog=catalog)), root


def test_recursive_discovery_descriptor_and_duplicate_rejection(
    project_client: tuple[TestClient, Path], tmp_path: Path
) -> None:
    client, root = project_client
    dashboard = client.get("/api/v1/annotations")
    assert dashboard.status_code == 200
    assert [item["project_id"] for item in dashboard.json()["projects"]] == ["sample"]

    response = client.get("/api/v1/annotations/sample")
    assert response.status_code == 200
    descriptor = response.json()
    assert descriptor["annotation_profile"] is None
    assert descriptor["rasters"][0]["level_shapes_cyx"] == [[3, 515, 517], [3, 258, 259]]
    assert descriptor["groups"][0]["geometry_types"] == ["polygon", "point", "path"]
    assert descriptor["groups"][0]["fields"][1]["minimum"] == 0.0
    assert descriptor["groups"][0]["fields"][1]["multiple"] is False
    assert descriptor["groups"][0]["normalize_polygons_url"].endswith(
        "/groups/regions/draft/normalize-polygons"
    )
    assert descriptor["overlays"][1]["category_column"] == "gene"
    assert descriptor["overlays"][1]["category_search_url"].endswith(
        "/overlays/parquet_score/categories"
    )
    assert descriptor["overlays"][1]["transcript_enrichment_url"] is None
    assert descriptor["overlays"][1]["cell_density_url"] is None
    first_raster_url = descriptor["rasters"][0]["tile_url"]
    assert "?v=" in first_raster_url
    metadata = root / "input" / "image.ome.zarr" / ".zattrs"
    current_mtime = metadata.stat().st_mtime_ns
    os.utime(metadata, ns=(current_mtime + 1, current_mtime + 1))
    second_raster_url = client.get("/api/v1/annotations/sample").json()["rasters"][0]["tile_url"]
    assert second_raster_url != first_raster_url
    assert response.headers["etag"]
    assert response.headers["x-content-type-options"] == "nosniff"

    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    _write_project(duplicate)
    with pytest.raises(ManifestError, match="duplicate project ID"):
        discover_annotation_projects([tmp_path])


def test_output_uri_remains_runtime_confined(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "source"
    root.mkdir()
    _write_project(root)
    output_root = tmp_path / "managed-output"
    monkeypatch.setenv("IOMIX_OUTPUT_ROOT", str(output_root))
    manifest = root / "bruegel.toml"
    text = manifest.read_text(encoding="utf-8")
    text = (
        text.replace(
            'output_path = "output/annotation_projects/sample"',
            'output_path = "output://sources/test-source/annotation_projects/sample"',
        )
        .replace(
            'draft_path = "output/annotation_projects/sample/drafts/regions.geojson"',
            'draft_path = "output://sources/test-source/annotation_projects/sample/drafts/regions.geojson"',
        )
        .replace(
            'generated_initial_path = "output/annotation_projects/sample/initial/regions.geojson"',
            'generated_initial_path = "output://sources/test-source/annotation_projects/sample/initial/regions.geojson"',
        )
    )
    manifest.write_text(text, encoding="utf-8")

    client = TestClient(create_annotation_app(catalog=discover_annotation_projects([root])))
    assert client.get("/api/v1/annotations/sample").status_code == 200


def test_react_frontend_assets_are_served(project_client: tuple[TestClient, Path]) -> None:
    client, _ = project_client
    dashboard = client.get("/annotations/")
    workbench = client.get("/annotations/sample/")
    assert dashboard.status_code == 200
    assert workbench.status_code == 200
    assert "Bruegel annotations" in dashboard.text
    asset_path = dashboard.text.split('src="/assets/', 1)[1].split('"', 1)[0]
    asset = client.get(f"/assets/{asset_path}")
    assert asset.status_code == 200
    assert "javascript" in asset.headers["content-type"]
    shared_styles = client.get("/assets/polyptich-ui.css")
    assert shared_styles.status_code == 200
    assert "text/css" in shared_styles.headers["content-type"]
    assert ".pt-button" in shared_styles.text
    assert client.get("/assets//etc/passwd").status_code == 404
    assert client.get("/assets/%2Fetc/passwd").status_code == 404


def test_proxy_prefix_and_restart_contract(project_client: tuple[TestClient, Path]) -> None:
    original, _ = project_client
    restarted = []
    client = TestClient(
        create_annotation_app(
            catalog=original.app.state.catalog,
            proxy_prefix="/bruegel/",
            restart_callback=lambda: restarted.append(True),
        )
    )

    dashboard = client.get("/api/v1/annotations").json()
    assert dashboard["restart_available"] is True
    assert dashboard["projects"][0]["href"] == "/bruegel/annotations/sample/"

    descriptor = client.get("/api/v1/annotations/sample").json()
    assert descriptor["restart_available"] is True
    assert descriptor["rasters"][0]["tile_url"].startswith("/bruegel/api/")
    assert descriptor["overlays"][0]["tile_url"].startswith("/bruegel/api/")
    assert descriptor["groups"][0]["url"].startswith("/bruegel/api/")

    frontend = client.get("/annotations/sample/")
    assert 'content="/bruegel"' in frontend.text
    assert 'src="/bruegel/assets/' in frontend.text

    response = client.post(
        "/api/v1/restart",
        headers={"X-Bruegel-CSRF": dashboard["csrf_token"]},
    )
    assert response.status_code == 200
    assert restarted == [True]


def test_stateless_direct_view_resolves_confined_resources_and_transforms_points(
    project_client: tuple[TestClient, Path],
) -> None:
    original, root = project_client
    dapi_path = root / "input" / "dapi.ome.zarr"
    dapi = zarr.open_group(str(dapi_path), mode="w", zarr_version=2)
    dapi.create_dataset("0", data=np.full((515, 517), 120, dtype=np.uint16))
    dapi.attrs["multiscales"] = [
        {
            "version": "0.4",
            "axes": [
                {"name": "y", "type": "space"},
                {"name": "x", "type": "space"},
            ],
            "datasets": [{"path": "0"}],
        }
    ]
    view = DirectSpatialView.model_validate(
        {
            "schema_version": 1,
            "title": "Segmentation field",
            "description": "DAPI and candidate-visible transcripts",
            "coordinate_extent": [0.0, 0.0, 517.0, 515.0],
            "units": "image pixels",
            "raster": {"path": "input/dapi.ome.zarr", "channels": [0]},
            "points": {
                "path": "input/points.parquet",
                "coordinate_columns_yx": ["y", "x"],
                "value_column": "value",
                "coordinate_transform_xy": [2.0, 3.0, 1.0, 2.0],
            },
        }
    )
    descriptor = encode_direct_view(view)
    resolved = resolve_direct_view(descriptor, (root,))
    xs, ys, values, _ = _load_overlay(resolved.overlays[0])
    assert xs.tolist() == [41.0, 1033.0]
    assert ys.tolist() == [32.0, 1544.0]
    assert values.tolist() == [0.25, 0.9]

    client = TestClient(
        create_annotation_app(
            catalog=original.app.state.catalog,
            proxy_prefix="/bruegel",
            view_roots=[root],
        )
    )
    response = client.get("/api/v1/view", params={"descriptor": descriptor})
    assert response.status_code == 200
    payload = response.json()
    assert payload["title"] == "Segmentation field"
    assert payload["groups"] == []
    assert payload["rasters"][0]["tile_url"].startswith("/bruegel/api/v1/view/rasters/dapi/")
    assert "descriptor=" in payload["overlays"][0]["tile_url"]
    assert (
        client.get(
            "/api/v1/view/rasters/dapi/0/0/0.jpg", params={"descriptor": descriptor}
        ).status_code
        == 200
    )

    escaped = view.model_copy(
        update={"raster": view.raster.model_copy(update={"path": "../image.ome.zarr"})}
    )
    assert (
        client.get("/api/v1/view", params={"descriptor": encode_direct_view(escaped)}).status_code
        == 422
    )


def test_untrusted_host_is_rejected(project_client: tuple[TestClient, Path]) -> None:
    client, _ = project_client
    response = client.get(
        "/api/v1/annotations/sample",
        headers={"Host": "attacker.invalid"},
    )
    assert response.status_code == 400


def test_save_requires_csrf_origin_and_current_revision_then_exports_reviewed_only(
    project_client: tuple[TestClient, Path],
) -> None:
    client, root = project_client
    group_url = "/api/v1/annotations/sample/groups/regions"
    current = client.get(group_url)
    revision = current.json()["revision"]
    descriptor = client.get("/api/v1/annotations/sample").json()
    csrf = descriptor["csrf_token"]
    payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "reviewed-point",
                "geometry": {"type": "Point", "coordinates": [12.0, 14.0]},
                "properties": {
                    "instance_id": "reviewed-point",
                    "review_status": "reviewed",
                    "confidence": 0.8,
                    "source": "dataset-1",
                },
            },
            {
                "type": "Feature",
                "id": "draft-path",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[1.0, 1.0], [5.0, 8.0]],
                },
                "properties": {
                    "instance_id": "draft-path",
                    "review_status": "draft",
                    "confidence": 0.5,
                    "source": "dataset-1",
                },
            },
        ],
    }
    headers = {"If-Match": f'"{revision}"'}
    assert client.put(group_url, json={"geojson": payload}, headers=headers).status_code == 403
    wrong_origin = {
        **headers,
        "X-Bruegel-CSRF": csrf,
        "Origin": "https://attacker.invalid",
    }
    assert client.put(group_url, json={"geojson": payload}, headers=wrong_origin).status_code == 403

    response = client.put(
        group_url,
        json={"geojson": payload},
        headers={**headers, "X-Bruegel-CSRF": csrf, "Origin": "http://testserver"},
    )
    assert response.status_code == 200
    saved_revision = response.json()["revision"]
    stale = client.put(
        group_url,
        json={"geojson": payload},
        headers={**headers, "X-Bruegel-CSRF": csrf},
    )
    assert stale.status_code == 412
    assert stale.json()["error"]["code"] == "annotation_revision_conflict"

    exported = client.post(
        group_url + "/export",
        headers={"If-Match": f'"{saved_revision}"', "X-Bruegel-CSRF": csrf},
    )
    assert exported.status_code == 200
    assert exported.json()["exported_features"] == 1
    output = json.loads((root / "annotations" / "exported.geojson").read_text())
    assert [feature["id"] for feature in output["features"]] == ["reviewed-point"]


def test_polygon_normalization_clips_resolves_overlap_and_archives_draft(
    project_client: tuple[TestClient, Path],
) -> None:
    client, root = project_client
    group_url = "/api/v1/annotations/sample/groups/regions"
    revision = client.get(group_url).json()["revision"]
    csrf = client.get("/api/v1/annotations/sample").json()["csrf_token"]
    properties = {
        "review_status": "draft",
        "confidence": 0.8,
        "source": "dataset-1",
    }
    payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "large",
                "geometry": {
                    "type": "MultiPolygon",
                    "coordinates": [
                        [[[-2.0, 1.0], [4.0, 1.0], [4.0, 4.0], [-2.0, 4.0], [-2.0, 1.0]]],
                        [[[10.0, 10.0], [11.0, 10.0], [11.0, 11.0], [10.0, 11.0], [10.0, 10.0]]],
                    ],
                },
                "properties": {"instance_id": "large", **properties},
            },
            {
                "type": "Feature",
                "id": "small",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[3.0, 2.0], [6.0, 2.0], [6.0, 3.0], [3.0, 3.0], [3.0, 2.0]]],
                },
                "properties": {"instance_id": "small", **properties},
            },
        ],
    }
    saved = client.put(
        group_url,
        json={"geojson": payload},
        headers={"If-Match": revision, "X-Bruegel-CSRF": csrf},
    )
    saved_revision = saved.json()["revision"]

    normalized = client.post(
        group_url + "/draft/normalize-polygons",
        headers={"If-Match": saved_revision, "X-Bruegel-CSRF": csrf},
    )
    assert normalized.status_code == 200
    body = normalized.json()
    assert body["changed_feature_ids"] == ["large", "small"]
    by_id = {feature["id"]: shape(feature["geometry"]) for feature in body["geojson"]["features"]}
    assert by_id["large"].bounds == (0.0, 1.0, 4.0, 4.0)
    assert by_id["large"].area == 12.0
    assert by_id["small"].bounds == (4.0, 2.0, 6.0, 3.0)
    assert by_id["small"].area == 2.0
    assert not by_id["large"].intersects(by_id["small"].buffer(-1e-6))
    archive = (
        root
        / "output/annotation_projects/sample/drafts/archive"
        / f"regions.{saved_revision}.geojson"
    )
    assert archive.is_file()

    repeated = client.post(
        group_url + "/draft/normalize-polygons",
        headers={"If-Match": body["revision"], "X-Bruegel-CSRF": csrf},
    )
    assert repeated.status_code == 200
    assert repeated.json()["changed_feature_ids"] == []
    assert repeated.json()["revision"] == body["revision"]


def test_polygon_normalization_rejects_malformed_geometry() -> None:
    malformed = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": {"type": "Polygon"}}],
    }
    with pytest.raises(ValueError, match="invalid geometry"):
        normalize_polygon_annotations(malformed, [0.0, 0.0, 10.0, 10.0])


def test_failed_export_preserves_previous_file(project_client: tuple[TestClient, Path]) -> None:
    client, root = project_client
    group_url = "/api/v1/annotations/sample/groups/regions"
    revision = client.get(group_url).json()["revision"]
    csrf = client.get("/api/v1/annotations/sample").json()["csrf_token"]
    incomplete_reviewed = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "incomplete",
                "geometry": {"type": "Point", "coordinates": [1.0, 2.0]},
                "properties": {
                    "instance_id": "incomplete",
                    "review_status": "reviewed",
                    "source": "dataset-1",
                },
            }
        ],
    }
    saved = client.put(
        group_url,
        json={"geojson": incomplete_reviewed},
        headers={"If-Match": f'"{revision}"', "X-Bruegel-CSRF": csrf},
    )
    assert saved.status_code == 200
    destination = root / "annotations" / "exported.geojson"
    destination.write_bytes(b'{"previous":true}\n')
    failed = client.post(
        group_url + "/export",
        headers={
            "If-Match": f'"{saved.json()["revision"]}"',
            "X-Bruegel-CSRF": csrf,
        },
    )
    assert failed.status_code == 422
    assert destination.read_bytes() == b'{"previous":true}\n'


def test_manifest_rejects_parent_and_symlink_escapes(tmp_path: Path) -> None:
    root = tmp_path / "source"
    root.mkdir()
    _write_project(root)
    manifest = root / "bruegel.toml"
    manifest.write_text(
        manifest.read_text().replace('path = "input/points.npz"', 'path = "../points.npz"')
    )
    with pytest.raises(ManifestError, match="root-relative confined"):
        discover_annotation_projects([root])

    _write_project(root)
    external = tmp_path / "external"
    external.mkdir()
    (root / "linked").symlink_to(external, target_is_directory=True)
    manifest.write_text(
        manifest.read_text().replace(
            'path = "input/points.npz"',
            'path = "linked/points.npz"',
        )
    )
    with pytest.raises(ManifestError, match="symlink"):
        discover_annotation_projects([root])


def test_raster_edge_tile_and_overlay_png(project_client: tuple[TestClient, Path]) -> None:
    client, _ = project_client
    raster = client.get("/api/v1/annotations/sample/rasters/histology/1/1/1.jpg")
    assert raster.status_code == 200
    assert raster.headers["content-type"] == "image/jpeg"
    image = np.asarray(Image.open(io.BytesIO(raster.content)))
    assert image.shape == (512, 512, 3)
    assert np.all(image[10:, 10:] >= 245)
    assert client.get("/api/v1/annotations/sample/rasters/histology/1/2/0.jpg").status_code == 404

    overlay = client.get("/api/v1/annotations/sample/overlays/score/1/0/0.png")
    assert overlay.status_code == 200
    assert overlay.headers["content-type"] == "image/png"
    pixels = np.asarray(Image.open(io.BytesIO(overlay.content)))
    assert pixels.shape == (512, 512, 4)
    assert pixels[..., 3].max() > 0
    parquet = client.get("/api/v1/annotations/sample/overlays/parquet_score/1/0/0.png")
    assert parquet.status_code == 200
    assert np.asarray(Image.open(io.BytesIO(parquet.content)))[..., 3].max() > 0


def test_categorical_overlay_search_and_tile(project_client: tuple[TestClient, Path]) -> None:
    client, _ = project_client
    search = client.get(
        "/api/v1/annotations/sample/overlays/parquet_score/categories", params={"q": "act"}
    )
    assert search.status_code == 200
    assert search.json()["categories"] == [{"name": "ACTB", "count": 1}]

    tile = client.get(
        "/api/v1/annotations/sample/overlays/parquet_score/categories/1/0/0.png",
        params={"gene": "EPCAM", "color": "#12ab34", "size": "4"},
    )
    assert tile.status_code == 200
    pixels = np.asarray(Image.open(io.BytesIO(tile.content)))
    assert pixels[10, 20].tolist() == [18, 171, 52, 210]
    small_tile = client.get(
        "/api/v1/annotations/sample/overlays/parquet_score/categories/1/0/0.png",
        params={"gene": "EPCAM", "color": "#12ab34", "size": "1"},
    )
    small_pixels = np.asarray(Image.open(io.BytesIO(small_tile.content)))
    assert np.count_nonzero(small_pixels[..., 3]) < np.count_nonzero(pixels[..., 3])
    ring_tile = client.get(
        "/api/v1/annotations/sample/overlays/parquet_score/categories/1/0/0.png",
        params={
            "gene": "EPCAM",
            "color": "#12ab34",
            "size": "4",
            "effect": "ring",
            "ring_radius": "9",
        },
    )
    ring_pixels = np.asarray(Image.open(io.BytesIO(ring_tile.content)))
    assert ring_tile.status_code == 200
    assert ring_pixels[10, 20, 3] == 0
    assert ring_pixels[..., 3].max() > 0
    assert ring_tile.headers["etag"] != tile.headers["etag"]

    boundary_params = {"gene": "ACTB", "color": "#12ab34", "size": "10"}
    boundary_left = client.get(
        "/api/v1/annotations/sample/overlays/parquet_score/categories/1/0/1.png",
        params=boundary_params,
    )
    boundary_right = client.get(
        "/api/v1/annotations/sample/overlays/parquet_score/categories/1/1/1.png",
        params=boundary_params,
    )
    assert boundary_left.status_code == 200
    assert boundary_right.status_code == 200
    assert np.asarray(Image.open(io.BytesIO(boundary_left.content)))[..., 3].max() > 0
    assert np.asarray(Image.open(io.BytesIO(boundary_right.content)))[..., 3].max() > 0

    overzoom = client.get(
        "/api/v1/annotations/sample/overlays/parquet_score/categories/2/2/2.png",
        params=boundary_params,
    )
    assert overzoom.status_code == 200
    assert np.asarray(Image.open(io.BytesIO(overzoom.content)))[..., 3].max() > 0
    assert client.get("/api/v1/annotations/sample/overlays/score/2/2/2.png").status_code == 200
    assert client.get("/api/v1/annotations/sample/overlays/score/2/3/2.png").status_code == 404
    assert (
        client.get(
            "/api/v1/annotations/sample/overlays/parquet_score/categories/1/0/0.png",
            params={"gene": "EPCAM"},
        ).status_code
        == 422
    )

    many_genes = client.get(
        "/api/v1/annotations/sample/overlays/parquet_score/categories/1/0/0.png",
        params=[
            *(("gene", f"GENE{index}") for index in range(9)),
            *(("color", "#12ab34") for _ in range(9)),
            *(("size", "4") for _ in range(9)),
        ],
    )
    assert many_genes.status_code == 200


def test_point_tile_rendering_is_cached(
    project_client: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = project_client
    render_counts = {"numeric": 0, "categorical": 0}
    render_numeric = annotation_server._render_overlay_tile
    render_categorical = annotation_server._render_categorical_overlay_tile

    def counted_numeric(*args: Any, **kwargs: Any) -> bytes | None:
        render_counts["numeric"] += 1
        return render_numeric(*args, **kwargs)

    def counted_categorical(*args: Any, **kwargs: Any) -> bytes | None:
        render_counts["categorical"] += 1
        return render_categorical(*args, **kwargs)

    monkeypatch.setattr(annotation_server, "_render_overlay_tile", counted_numeric)
    monkeypatch.setattr(
        annotation_server, "_render_categorical_overlay_tile", counted_categorical
    )

    numeric_url = "/api/v1/annotations/sample/overlays/score/1/0/0.png"
    categorical_url = "/api/v1/annotations/sample/overlays/parquet_score/categories/1/0/0.png"
    categorical_params = {"gene": "EPCAM", "color": "#12ab34", "size": "4"}
    numeric_responses = [client.get(numeric_url), client.get(numeric_url)]
    categorical_responses = [
        client.get(categorical_url, params=categorical_params),
        client.get(categorical_url, params=categorical_params),
    ]

    assert all(response.status_code == 200 for response in numeric_responses)
    assert all(response.status_code == 200 for response in categorical_responses)
    assert numeric_responses[0].content == numeric_responses[1].content
    assert categorical_responses[0].content == categorical_responses[1].content
    assert render_counts == {"numeric": 1, "categorical": 1}


def test_cached_category_tiles_skip_evicted_point_data(
    project_client: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, root = project_client
    monkeypatch.setattr(annotation_server, "_CATEGORY_SELECTION_CACHE_SIZE", 0)
    url = "/api/v1/annotations/sample/overlays/parquet_score/categories/1/0/0.png"
    params = {"gene": "EPCAM", "color": "#12ab34", "size": "4"}
    first = client.get(url, params=params)
    assert first.status_code == 200

    def unexpected_load(*args, **kwargs):
        raise AssertionError("cached tiles must not reload the point dataset")

    with monkeypatch.context() as patch:
        patch.setattr(annotation_server, "_load_categorical_overlay", unexpected_load)
        assert client.get(url, params=params).content == first.content
        assert client.get(
            url, params=params, headers={"If-None-Match": first.headers["etag"]}
        ).status_code == 304

    changed_style = client.get(url, params={**params, "color": "#ff0000"})
    assert changed_style.content != first.content
    # The on-disk asset identity must invalidate the encoded tile as well as the points.
    pq.write_table(
        pa.table({"x": [200.0], "y": [100.0], "gene": ["EPCAM"], "value": [1.0]}),
        root / "input" / "points.parquet",
    )
    changed_data = client.get(url, params=params)
    assert changed_data.status_code == 200
    assert changed_data.headers["etag"] != first.headers["etag"]
    assert changed_data.content != first.content


def test_raster_tiles_cache_encoded_images(
    project_client: tuple[TestClient, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    client, root = project_client
    reader = Mock(wraps=annotation_server._read_raster_tile)
    monkeypatch.setattr(annotation_server, "_read_raster_tile", reader)
    url = "/api/v1/annotations/sample/rasters/histology/1/0/0.jpg"
    first = client.get(url)
    assert first.status_code == 200
    assert client.get(url).content == first.content
    assert reader.call_count == 1
    assert client.get(url, headers={"If-None-Match": first.headers["etag"]}).status_code == 304
    assert reader.call_count == 1
    raster = zarr.open_group(str(root / "input" / "image.ome.zarr"), mode="a")
    raster["0"][:] = 240
    raster.attrs["render_revision"] = 2
    changed = client.get(url)
    assert reader.call_count == 2
    assert changed.headers["etag"] != first.headers["etag"]
    assert changed.content != first.content


def test_transcript_enrichment_compares_polygon_with_annotation_or_field(
    project_client: tuple[TestClient, Path],
) -> None:
    _client, root = project_client
    manifest = root / "bruegel.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace(
            'category_column = "gene"',
            'category_column = "gene"\nsemantic_type = "transcripts"',
        ),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table(
            {
                "y": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 50.0],
                "x": [1.0, 2.0, 3.0, 11.0, 12.0, 13.0, 50.0],
                "value": [1.0] * 7,
                "gene": ["A", "A", "B", "B", "B", "B", "C"],
            }
        ),
        root / "input" / "points.parquet",
    )
    client = TestClient(create_annotation_app(catalog=discover_annotation_projects([root])))
    descriptor = client.get("/api/v1/annotations/sample").json()
    overlay = next(item for item in descriptor["overlays"] if item["overlay_id"] == "parquet_score")
    assert overlay["transcript_enrichment_url"].endswith(
        "/overlays/parquet_score/transcript-enrichment"
    )
    assert overlay["cell_density_url"].endswith("/overlays/parquet_score/cell-density")
    headers = {"X-Bruegel-CSRF": descriptor["csrf_token"]}
    target = {
        "annotation_id": "target",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0, 0], [5, 0], [5, 5], [0, 5], [0, 0]]],
        },
    }
    reference = {
        "annotation_id": "reference",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[10, 0], [15, 0], [15, 5], [10, 5], [10, 0]]],
        },
    }
    response = client.post(
        overlay["transcript_enrichment_url"],
        headers=headers,
        json={"target": target, "reference_mode": "annotation", "references": [reference]},
    )
    assert response.status_code == 200
    result = response.json()
    assert (result["target_total"], result["reference_total"]) == (3, 3)
    assert result["tested_feature_count"] == 2
    by_feature = {item["feature"]: item for item in result["features"]}
    assert by_feature["A"]["target_count"] == 2
    assert by_feature["A"]["reference_count"] == 0
    assert by_feature["A"]["log2_enrichment"] > 0
    assert by_feature["A"]["p_value"] == pytest.approx(0.4)
    assert by_feature["A"]["adjusted_p_value"] == pytest.approx(0.4)

    pooled = client.post(
        overlay["transcript_enrichment_url"],
        headers=headers,
        json={
            "target": target,
            "reference_mode": "annotated_cells",
            "references": [target, reference],
        },
    )
    assert pooled.status_code == 200
    assert (pooled.json()["target_total"], pooled.json()["reference_total"]) == (3, 3)

    field = client.post(
        overlay["transcript_enrichment_url"],
        headers=headers,
        json={"target": target, "reference_mode": "field", "references": []},
    )
    assert field.status_code == 200
    assert field.json()["reference_total"] == 4

    malformed = client.post(
        overlay["transcript_enrichment_url"],
        headers=headers,
        json={
            "target": {"annotation_id": "bad", "geometry": {"coordinates": []}},
            "reference_mode": "field",
        },
    )
    assert malformed.status_code == 422

    density = client.post(
        overlay["cell_density_url"],
        headers=headers,
        json={"feature": "A", "cells": [target, reference]},
    )
    assert density.status_code == 200
    assert density.json()["area_scale"] == 1_000
    assert density.json()["area_unit"] == "pixels"
    assert density.json()["cells"] == [
        {"annotation_id": "target", "count": 2, "area": 25.0, "density": 80.0},
        {"annotation_id": "reference", "count": 0, "area": 25.0, "density": 0.0},
    ]


def test_category_scaling_group_aggregates_distinct_overlay_counts(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _write_category_scaling_project(first, "panel-a", ["ACTB", "ACTB", "EPCAM"])
    _write_category_scaling_project(second, "panel-b", ["ACTB", "COL1A1", "COL1A1"])
    client = TestClient(create_annotation_app(catalog=discover_annotation_projects([tmp_path])))
    descriptor = client.get("/api/v1/annotations/panel-a").json()

    first_result = client.get(
        "/api/v1/annotations/panel-a/overlays/parquet_score/categories", params={"q": "ACTB"}
    )
    second_result = client.get(
        "/api/v1/annotations/panel-b/overlays/parquet_score/categories", params={"q": "ACTB"}
    )

    assert first_result.json()["categories"] == [{"name": "ACTB", "count": 2, "scaling_count": 3}]
    assert second_result.json()["categories"] == [{"name": "ACTB", "count": 1, "scaling_count": 3}]
    assert descriptor["overlays"][1]["category_scaling_required"] is True


def test_same_file_overlay_selectors_have_distinct_cache_and_etag(
    project_client: tuple[TestClient, Path],
) -> None:
    client, _ = project_client
    first = client.get("/api/v1/annotations/sample/overlays/score/1/0/0.png")
    inverse = client.get("/api/v1/annotations/sample/overlays/inverse_score/1/0/0.png")
    assert first.status_code == inverse.status_code == 200
    assert first.headers["etag"] != inverse.headers["etag"]
    assert first.content != inverse.content


def test_missing_generated_assets_remain_discoverable(tmp_path: Path) -> None:
    root = tmp_path / "source"
    root.mkdir()
    _write_project(root)
    manifest = root / "bruegel.toml"
    text = manifest.read_text()
    text = text.replace(
        'path = "input/image.ome.zarr"',
        'path = "output/annotation_projects/sample/generated/image.ome.zarr"',
    )
    text = text.replace(
        'path = "input/points.npz"',
        'path = "output/annotation_projects/sample/generated/points.npz"',
    )
    text += """

[[projects.expressions]]
expression_id = "counts"
label = "Counts"
cache_path = "output/annotation_projects/sample/cache/expression"
visible = false
opacity = 0.7
"""
    manifest.write_text(text)

    client = TestClient(create_annotation_app(catalog=discover_annotation_projects([root])))
    dashboard = client.get("/api/v1/annotations")
    assert dashboard.status_code == 200
    descriptor = client.get("/api/v1/annotations/sample").json()
    assert descriptor["rasters"][0]["available"] is False
    assert descriptor["overlays"][0]["available"] is False
    assert descriptor["expressions"][0]["available"] is False
    assert descriptor["expressions"][0]["diagnostics"]
    assert client.get("/api/v1/annotations/sample/rasters/histology/0/0/0.jpg").status_code == 404
    assert client.get("/api/v1/annotations/sample/overlays/score/0/0/0.png").status_code == 404


def test_initial_draft_import_is_explicit_validated_and_create_only(
    project_client: tuple[TestClient, Path],
) -> None:
    client, root = project_client
    initial = root / "output/annotation_projects/sample/initial/regions.geojson"
    initial.parent.mkdir(parents=True)
    feature = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "seed",
                "geometry": {"type": "Point", "coordinates": [4.0, 5.0]},
                "properties": {
                    "instance_id": "seed",
                    "review_status": "draft",
                    "confidence": 0.75,
                    "source": "dataset-1",
                },
            }
        ],
    }
    initial.write_text(json.dumps(feature))
    group_url = "/api/v1/annotations/sample/groups/regions"
    before = client.get(group_url).json()
    assert before["origin"] == "reviewed"
    assert before["initial_available"] is True
    assert before["draft_exists"] is False
    assert not (root / "output/annotation_projects/sample/drafts/regions.geojson").exists()
    csrf = client.get("/api/v1/annotations/sample").json()["csrf_token"]
    import_url = group_url + "/draft/import-initial"

    stale = client.post(
        import_url,
        headers={"If-Match": f'"{"0" * 64}"', "X-Bruegel-CSRF": csrf},
    )
    assert stale.status_code == 412
    imported = client.post(
        import_url,
        headers={"If-Match": f'"{before["initial_revision"]}"', "X-Bruegel-CSRF": csrf},
    )
    assert imported.status_code == 200
    assert imported.json()["geojson"]["features"][0]["id"] == "seed"
    current = client.get(group_url).json()
    assert current["origin"] == "draft"
    assert current["draft_exists"] is True

    repeated = client.post(
        import_url,
        headers={"If-Match": f'"{before["initial_revision"]}"', "X-Bruegel-CSRF": csrf},
    )
    assert repeated.status_code == 412

    feature["features"][0]["properties"]["confidence"] = 0.9
    initial.write_text(json.dumps(feature))
    reset = client.post(
        import_url,
        headers={"If-Match": f'"{current["revision"]}"', "X-Bruegel-CSRF": csrf},
    )
    assert reset.status_code == 200
    assert reset.json()["geojson"]["features"][0]["properties"]["confidence"] == 0.9
    archive = root / "output/annotation_projects/sample/drafts/archive"
    assert [path.name for path in archive.iterdir()] == [f"regions.{current['revision']}.geojson"]


def test_generated_initial_is_directly_editable_when_no_reviewed_copy_exists(
    project_client: tuple[TestClient, Path],
) -> None:
    client, root = project_client
    (root / "annotations" / "reviewed.geojson").unlink()
    initial = root / "output/annotation_projects/sample/initial/regions.geojson"
    initial.parent.mkdir(parents=True)
    initial.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "id": "generated-region",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[1, 1], [5, 1], [5, 5], [1, 1]]],
                        },
                        "properties": {
                            "instance_id": "generated-region",
                            "review_status": "draft",
                            "confidence": 0.8,
                            "source": "dataset-1",
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    group_url = "/api/v1/annotations/sample/groups/regions"
    current = client.get(group_url).json()

    assert current["origin"] == "generated_initial"
    assert current["draft_exists"] is False
    csrf = client.get("/api/v1/annotations/sample").json()["csrf_token"]
    saved = client.put(
        group_url,
        json={"geojson": current["geojson"]},
        headers={"If-Match": f'"{current["revision"]}"', "X-Bruegel-CSRF": csrf},
    )
    assert saved.status_code == 200
    assert client.get(group_url).json()["origin"] == "draft"


def test_empty_reviewed_export_is_rejected_by_default(
    project_client: tuple[TestClient, Path],
) -> None:
    client, root = project_client
    group_url = "/api/v1/annotations/sample/groups/regions"
    current = client.get(group_url).json()
    csrf = client.get("/api/v1/annotations/sample").json()["csrf_token"]
    response = client.post(
        group_url + "/export",
        headers={"If-Match": f'"{current["revision"]}"', "X-Bruegel-CSRF": csrf},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "annotation_export_invalid"
    assert not (root / "annotations" / "exported.geojson").exists()


def test_project_lock_is_nonblocking(project_client: tuple[TestClient, Path]) -> None:
    client, root = project_client
    output = root / "output" / "annotation_projects" / "sample"
    output.mkdir(parents=True)
    descriptor = os.open(output / ".bruegel.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = client.get("/api/v1/annotations/sample/groups/regions").json()
        csrf = client.get("/api/v1/annotations/sample").json()["csrf_token"]
        response = client.put(
            "/api/v1/annotations/sample/groups/regions",
            json={"geojson": EMPTY},
            headers={"If-Match": f'"{current["revision"]}"', "X-Bruegel-CSRF": csrf},
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "annotation_project_busy"
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def test_request_size_bound_returns_typed_secure_error(
    project_client: tuple[TestClient, Path],
) -> None:
    original, _ = project_client
    client = TestClient(
        create_annotation_app(catalog=original.app.state.catalog, max_request_bytes=64)
    )
    response = client.put(
        "/api/v1/annotations/sample/groups/regions",
        content=b"x" * 65,
        headers={"X-Bruegel-CSRF": client.app.state.csrf_token},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in response.headers["content-security-policy"]
