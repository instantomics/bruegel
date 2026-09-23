from __future__ import annotations

import io
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zarr
from fastapi.testclient import TestClient
from PIL import Image
from test_annotation_assistance import _collection, _feature, _polygon, _route_catalog

from bruegel.annotation_projects import ProjectCatalog, ResolvedOverlay
from bruegel.annotation_server import BackendError, _read_raster_tile, create_annotation_app
from bruegel.depth import DepthAxis, DepthRange


def test_mean_projection_precedes_common_contrast_and_never_normalizes_per_tile(tmp_path):
    path = tmp_path / "image.zarr"
    root = zarr.open_group(str(path), mode="w")
    volume = np.stack([np.full((512, 512), value, dtype=np.float32) for value in (0, 100, 300)])[
        None
    ]
    root.create_dataset("0", data=volume, chunks=(1, 1, 256, 256))
    root.attrs["multiscales"] = [{"axes": ["c", "z", "y", "x"], "datasets": [{"path": "0"}]}]
    root.attrs["bruegel"] = {"display_range": [0, 200]}

    def center(start, end):
        tile = _read_raster_tile(path, None, z=0, x=0, y=0, depth=DepthRange(start=start, end=end))
        return np.asarray(Image.open(io.BytesIO(tile)))[256, 256, 0]

    assert abs(int(center(0, 2)) - 170) <= 1  # mean raw intensity, then contrast/clipping
    assert center(2, 2) == 255
    assert abs(int(center(0, 1)) - 64) <= 1
    with pytest.raises(BackendError, match="does not cover"):
        center(0, 3)


def test_depth_filtering_is_shared_by_tiles_counts_enrichment_and_marker_checks(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("BRUEGEL_MARKER_PANELS_PATH", str(tmp_path / "panels.json"))
    monkeypatch.setenv("BRUEGEL_PROJECT_METADATA_PATH", str(tmp_path / "projects.json"))
    original = next(iter(_route_catalog(tmp_path)))
    axis = DepthAxis(positions=[0.0, 1.0, 2.0], transcript_edges=[-0.5, 0.5, 1.5, 2.5])
    overlay = original.overlays[0]
    config = overlay.config.model_copy(update={"depth_column": "depth"})
    # A at both outer boundaries; B on internal boundaries. Each molecule belongs once.
    pq.write_table(
        pa.table(
            {
                "x": [1.0, 1.0, 1.0, 1.0, 11.0, 11.0],
                "y": [1.0] * 6,
                "gene": ["A", "A", "B", "B", "A", "B"],
                "depth": [-0.5, 2.5, 0.5, 1.5, 0.0, 1.0],
                "score": [1.0] * 6,
            }
        ),
        overlay.path,
    )
    project = replace(
        original,
        config=original.config.model_copy(update={"depth_axis": axis, "overlays": [config]}),
        overlays=(ResolvedOverlay(config, overlay.path),),
    )
    client = TestClient(create_annotation_app(catalog=ProjectCatalog([project])))
    headers = {"X-Bruegel-CSRF": client.get("/api/v1/annotations").json()["csrf_token"]}
    base = "/api/v1/annotations/sample/overlays/transcripts"
    cell = {"annotation_id": "cell", "geometry": _polygon(0, 0, 5, 5)}
    counts = []
    for start, end in ((0, 0), (1, 1), (2, 2), (0, 2)):
        scope = f"?depth_start={start}&depth_end={end}"
        response = client.post(
            base + "/cell-density" + scope, headers=headers, json={"feature": "A", "cells": [cell]}
        )
        assert response.status_code == 200, response.text
        counts.append(response.json()["cells"][0]["count"])
        assert response.json()["depth"] == {"start": start, "end": end}
    assert counts == [1, 0, 1, 2]
    tile0 = client.get(
        base + "/categories/0/0/0.png?gene=B&color=%23ff0000&size=3&depth_start=0&depth_end=0"
    )
    tile1 = client.get(
        base + "/categories/0/0/0.png?gene=B&color=%23ff0000&size=3&depth_start=1&depth_end=1"
    )
    assert tile0.status_code == tile1.status_code == 200
    assert tile0.headers["etag"] != tile1.headers["etag"]
    assert not np.asarray(Image.open(io.BytesIO(tile0.content)))[:, :, 3].any()
    assert np.asarray(Image.open(io.BytesIO(tile1.content)))[:, :, 3].any()
    enrichment = client.post(
        base + "/transcript-enrichment?depth_start=0&depth_end=0",
        headers=headers,
        json={"target": cell, "reference_mode": "field", "references": []},
    )
    assert enrichment.status_code == 200, enrichment.text
    assert enrichment.json()["target_total"] == enrichment.json()["reference_total"] == 1
    assert enrichment.json()["depth"] == {"start": 0, "end": 0}
    request = {
        "group_id": "annotations",
        "geojson": _collection(_feature("cell", "Cell", cell["geometry"])),
        "current_view_panel": {
            "id": "view",
            "name": "View",
            "minimum_cell_transcripts": 1,
            "entries": [{"cell_type": "Alpha", "positive_genes": ["A", "B"]}],
        },
        "depth": {"start": 0, "end": 0},
    }
    checked = client.post("/api/v1/annotations/sample/assistance", json=request, headers=headers)
    assert checked.status_code == 200, checked.text
    result = checked.json()
    assert result["provenance"]["depth"] == request["depth"]
    assert result["results"][0]["transcript_count"] == 1
    evidence = result["results"][0]["marker_evidence"][0]["positive"]
    assert evidence["not_detected_in_cell"] == ["B"]
    assert (
        evidence["not_observed_in_dataset"] == []
    )  # full-depth availability, selected-depth counts
    assert (
        client.get(
            base + "/categories/0/0/0.png?gene=A&color=%23ff0000&size=3&depth_start=0&depth_end=8"
        ).status_code
        == 422
    )
    assert not (tmp_path / "output/draft.geojson").exists()
    table = pq.read_table(overlay.path)
    pq.write_table(
        table.set_column(
            table.schema.get_field_index("depth"), "depth", pa.array([0.0] * len(table))
        ),
        overlay.path,
    )
    request["depth"] = {"start": 1, "end": 1}
    empty = client.post("/api/v1/annotations/sample/assistance", json=request, headers=headers)
    assert empty.status_code == 200, empty.text
    assert empty.json()["counts"]["transcript_count"] == 0
    assert empty.json()["results"][0]["suggestion_state"] == "insufficient_evidence"
    empty_counts = client.post(
        base + "/cell-density?depth_start=1&depth_end=1",
        headers=headers,
        json={"feature": "A", "cells": [cell]},
    )
    assert empty_counts.status_code == 200
    assert empty_counts.json()["cells"][0]["count"] == 0
