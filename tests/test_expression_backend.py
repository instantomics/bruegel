from __future__ import annotations

import io
import json
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import zarr
from fastapi.testclient import TestClient
from PIL import Image
from scipy import sparse

from bruegel.annotation_projects import discover_annotation_projects
from bruegel.annotation_server import create_annotation_app
from bruegel.expression_cache import build_expression_cache
from bruegel._zarr import create_array, open_group_v2


def _write_h5ad(path: Path) -> np.ndarray:
    counts = np.array(
        [
            [0.0, 10.0, 0.0],
            [5.0, 5.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    adata = anndata.AnnData(
        X=sparse.csr_matrix(counts),
        obs=pd.DataFrame(index=["spot-3", "spot-1", "spot-4", "spot-2"]),
        var=pd.DataFrame(
            {
                "gene_id": ["ENSG2", "ENSG1", "ZERO"],
                "symbol": ["Beta", "Alpha", "Nothing"],
            },
            index=["var-b", "var-a", "var-zero"],
        ),
    )
    adata.layers["counts"] = sparse.csr_matrix(counts)
    adata.obsm["spatial"] = np.array(
        [[10.0, 10.0], [25.0, 20.0], [40.0, 30.0], [55.0, 40.0]], dtype=np.float32
    )
    adata.write_h5ad(path)
    return counts


def _write_project(root: Path, cache: Path) -> None:
    raster_path = root / "input" / "image.ome.zarr"
    raster_path.parent.mkdir(parents=True)
    raster = open_group_v2(str(raster_path))
    create_array(raster,
        "0", data=np.zeros((3, 64, 64), dtype=np.uint8), chunks=(3, 32, 32)
    )
    raster.attrs["multiscales"] = [
        {
            "version": "0.4",
            "axes": [
                {"name": "c", "type": "channel"},
                {"name": "y", "type": "space"},
                {"name": "x", "type": "space"},
            ],
            "datasets": [{"path": "0"}],
        }
    ]
    reviewed = root / "annotations" / "reviewed.geojson"
    reviewed.parent.mkdir()
    reviewed.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
    relative_cache = cache.relative_to(root)
    (root / "bruegel.toml").write_text(
        f"""
schema_version = 1

[[projects]]
project_id = "expression-sample"
title = "Expression sample"
dataset_id = "expression-dataset"
output_path = "output/annotation_projects/expression-sample"
coordinate_extent = [0.0, 0.0, 64.0, 64.0]

[[projects.rasters]]
raster_id = "image"
path = "input/image.ome.zarr"

[[projects.expressions]]
expression_id = "normalized"
label = "Normalized expression"
cache_path = "{relative_cache.as_posix()}"
visible = true
opacity = 0.65

[[projects.groups]]
group_id = "regions"
geometry_types = ["polygon"]
editable = false
reviewed_path = "annotations/reviewed.geojson"
""".strip()
        + "\n"
    )


def test_build_expression_cache_normalizes_csc_and_is_identity_guarded(tmp_path: Path) -> None:
    source = tmp_path / "source.h5ad"
    counts = _write_h5ad(source)
    destination = tmp_path / "cache"
    result = build_expression_cache(
        source,
        destination,
        coordinates_obsm="spatial",
        feature_id_column="gene_id",
        feature_symbol_column="symbol",
    )
    assert result == destination
    root = zarr.open_group(str(destination), mode="r")
    matrix = sparse.csc_matrix(
        (
            np.asarray(root["data"]),
            np.asarray(root["indices"]),
            np.asarray(root["indptr"]),
        ),
        shape=counts.shape,
    )
    expected = np.zeros_like(counts)
    libraries = counts.sum(axis=1)
    nonzero = libraries > 0
    expected[nonzero] = np.log1p(counts[nonzero] / libraries[nonzero, None] * 10_000)
    np.testing.assert_allclose(matrix.toarray(), expected, rtol=1e-6)
    np.testing.assert_array_equal(
        np.asarray(root["coordinates_yx"]),
        np.array([[10, 10], [20, 25], [30, 40], [40, 55]], dtype=np.float32),
    )
    features = pq.read_table(destination / "features.parquet").to_pydict()
    assert features == {
        "feature_index": [0, 1, 2],
        "feature_id": ["ENSG2", "ENSG1", "ZERO"],
        "feature_symbol": ["Beta", "Alpha", "Nothing"],
        "nonzero_count": [2, 2, 0],
        "positive_q99": pytest.approx([
            np.quantile(expected[expected[:, 0] > 0, 0], 0.99),
            np.quantile(expected[expected[:, 1] > 0, 1], 0.99),
            1.0,
        ]),
        "maximum": pytest.approx([expected[:, 0].max(), expected[:, 1].max(), 0.0]),
    }
    completion = json.loads((destination / ".complete.json").read_text())
    assert completion["schema_version"] == 2
    assert completion["source_sha256"]
    assert completion["ordered_observation_hash"]
    assert completion["ordered_feature_hash"]
    assert completion["dimensions"] == {"features": 3, "nonzero": 4, "observations": 4}
    completion_mtime = (destination / ".complete.json").stat().st_mtime_ns
    assert build_expression_cache(
        source,
        destination,
        coordinates_obsm="spatial",
        feature_id_column="gene_id",
        feature_symbol_column="symbol",
    ) == destination
    assert (destination / ".complete.json").stat().st_mtime_ns == completion_mtime
    with pytest.raises(ValueError, match="different identity"):
        build_expression_cache(
            source,
            destination,
            coordinates_obsm="spatial",
            feature_id_column="gene_id",
            feature_symbol_column="symbol",
            target_sum=20_000,
        )
    build_expression_cache(
        source,
        destination,
        coordinates_obsm="spatial",
        feature_id_column="gene_id",
        feature_symbol_column="symbol",
        target_sum=20_000,
        force=True,
    )
    forced = json.loads((destination / ".complete.json").read_text())
    assert forced["parameters"]["target_sum"] == 20_000.0


def test_expression_runtime_search_tiles_and_never_reads_h5ad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "source-project"
    root.mkdir()
    source = tmp_path / "immutable.h5ad"
    _write_h5ad(source)
    cache = root / "output/annotation_projects/expression-sample/cache/expression"
    build_expression_cache(
        source,
        cache,
        coordinates_obsm="spatial",
        feature_id_column="gene_id",
        feature_symbol_column="symbol",
    )
    _write_project(root, cache)

    def fail_h5ad_access(*_args, **_kwargs):
        raise AssertionError("runtime must not open H5AD")

    monkeypatch.setattr(anndata, "read_h5ad", fail_h5ad_access)
    client = TestClient(create_annotation_app(catalog=discover_annotation_projects([root])))
    descriptor = client.get("/api/v1/annotations/expression-sample")
    assert descriptor.status_code == 200
    expression = descriptor.json()["expressions"][0]
    assert expression["available"] is True
    assert expression["diagnostics"] == []
    assert expression["normalization"] == {
        "method": "log1p_library_size",
        "layer": "counts",
        "target_sum": 10_000.0,
    }

    search_url = expression["search_url"]
    assert [row["feature_index"] for row in client.get(search_url, params={"q": "a"}).json()["features"]] == [1, 0]
    exact = client.get(search_url, params={"q": "ensg2", "limit": 1})
    assert exact.json()["features"][0]["feature_symbol"] == "Beta"
    assert exact.json()["features"][0]["nonzero_count"] == 2
    assert exact.json()["features"][0]["default_vmin"] == 0.0
    assert exact.json()["features"][0]["default_vmax"] > 0
    invalid_limit = client.get(search_url, params={"q": "a", "limit": 101})
    assert invalid_limit.status_code == 422
    assert invalid_limit.json()["error"]["code"] == "request_invalid"

    expressed_url = expression["tile_url"].format(feature_index=1, z=0, x=0, y=0)
    expressed = client.get(expressed_url)
    assert expressed.status_code == 200
    assert np.asarray(Image.open(io.BytesIO(expressed.content)))[..., 3].max() > 0
    assert client.get(expressed_url, headers={"If-None-Match": expressed.headers["etag"]}).status_code == 304
    fixed_range = client.get(expressed_url, params={"vmin": 0.0, "vmax": 20.0})
    assert fixed_range.status_code == 200
    assert fixed_range.headers["etag"] != expressed.headers["etag"]
    assert client.get(expressed_url, params={"vmin": 1.0}).status_code == 422
    assert client.get(expressed_url, params={"vmin": 2.0, "vmax": 1.0}).status_code == 422

    zero_url = expression["tile_url"].format(feature_index=2, z=0, x=0, y=0)
    zero = client.get(zero_url)
    assert zero.status_code == 200
    assert np.asarray(Image.open(io.BytesIO(zero.content)))[..., 3].max() == 0
