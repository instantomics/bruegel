"""Gene expression of binned data (Visium HD) on the map: bins as squares of the bin's size,
turned as the grid is, and several genes at once, each in its colour."""

from __future__ import annotations

import io
import math
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image
from scipy import sparse

from bruegel._zarr import create_array, open_group_v2
from bruegel.annotation_projects import project_from_config
from bruegel.annotation_server import _lattice, create_annotation_app
from bruegel.expression_cache import build_expression_cache

SPACING = 6.0
TURN = math.radians(10)


def _grid(n: int = 10) -> np.ndarray:
    """Bin centres of an n x n grid, SPACING apart, turned by TURN, inside a 64 px image."""
    jj, ii = np.meshgrid(np.arange(n), np.arange(n))
    u, v = jj.ravel() * SPACING, ii.ravel() * SPACING
    x = 8 + u * math.cos(TURN) - v * math.sin(TURN) + 6
    y = 4 + u * math.sin(TURN) + v * math.cos(TURN)
    return np.column_stack([x, y])


def test_a_grid_is_found_with_its_bin_size_and_turn() -> None:
    xy = _grid(20)
    order = np.argsort(xy[:, 0])
    side, angle = _lattice(xy[order, 0], xy[order, 1])
    assert abs(side - SPACING) < 0.05
    assert abs(angle - TURN) < 0.01
    scattered = np.random.default_rng(1).uniform(0, 500, size=(400, 2))
    order = np.argsort(scattered[:, 0])
    assert _lattice(scattered[order, 0], scattered[order, 1]) is None  # transcripts: dots


def _project(tmp_path: Path):
    root = tmp_path / "section"
    root.mkdir()
    raster = open_group_v2(str(root / "image.zarr"))
    create_array(raster, "0", data=np.full((3, 64, 64), 255, dtype=np.uint8), chunks=(3, 64, 64))
    raster.attrs["multiscales"] = [{"version": "0.4", "axes": [
        {"name": "c", "type": "channel"}, {"name": "y", "type": "space"},
        {"name": "x", "type": "space"}], "datasets": [{"path": "0"}]}]
    xy = _grid()
    left = xy[:, 0] < np.median(xy[:, 0])  # Alpha in the left half
    top = xy[:, 1] < np.median(xy[:, 1])  # Beta in the top half
    counts = np.column_stack([left * 20.0, top * 20.0, np.full(len(xy), 1.0)]).astype(np.float32)
    adata = anndata.AnnData(
        X=sparse.csr_matrix(counts),
        obs=pd.DataFrame(index=[f"bin-{i}" for i in range(len(xy))]),
        var=pd.DataFrame({"symbol": ["Alpha", "Beta", "Rest"]}, index=["a", "b", "r"]),
    )
    adata.layers["counts"] = sparse.csr_matrix(counts)
    adata.obsm["spatial"] = xy.astype(np.float32)
    adata.write_h5ad(tmp_path / "bins.h5ad")
    build_expression_cache(tmp_path / "bins.h5ad", root / "expression", layer="counts",
                           coordinates_obsm="spatial", coordinate_order="x_y",
                           feature_symbol_column="symbol")
    project = project_from_config({
        "project_id": "bins", "title": "Bins", "dataset_id": "bins", "output_path": ".",
        "coordinate_extent": [0.0, 0.0, 64.0, 64.0],
        "rasters": [{"raster_id": "image", "path": "image.zarr"}],
        "expressions": [{"expression_id": "genes", "label": "Genes",
                         "cache_path": "expression"}],
    }, root)

    class Catalog:
        def get(self, project_id):
            return project

        def refresh(self):
            pass

        def __iter__(self):
            return iter([project])

    return TestClient(create_annotation_app(catalog=Catalog()))


def _pixels(response) -> np.ndarray:
    assert response.status_code == 200, response.text
    return np.asarray(Image.open(io.BytesIO(response.content)).convert("RGBA"))


def test_bins_fill_their_squares_and_several_genes_have_their_colours(tmp_path: Path) -> None:
    client = _project(tmp_path)
    expression = client.get("/api/v1/annotations/bins").json()["expressions"][0]
    assert expression["genes_tile_url"].endswith("/expressions/genes/genes/{z}/{x}/{y}.png")
    features = {f["feature_symbol"]: f for f in client.get(
        "/api/v1/annotations/bins/expressions/genes/features", params={"q": "a"}).json()["features"]}
    alpha, beta = features["Alpha"], features["Beta"]

    # one gene: its bins are squares that touch, not dots with gaps between them
    one = _pixels(client.get(
        f"/api/v1/annotations/bins/expressions/genes/features/{alpha['feature_index']}/0/0/0.png"))
    covered = (one[:64, :64, 3] > 0).sum()
    assert covered > 0.8 * 50 * SPACING**2  # 50 bins of 6 x 6 pixels, nearly all covered

    # two genes: left red, top blue, both where they meet; nothing where neither is counted
    tile = _pixels(client.get(
        "/api/v1/annotations/bins/expressions/genes/genes/0/0/0.png",
        params=[("gene", f"{alpha['feature_index']}:ff0000:0:{alpha['default_vmax']}"),
                ("gene", f"{beta['feature_index']}:0000ff:0:{beta['default_vmax']}")]))
    xy = _grid()
    def at(i):
        x, y = xy[i]
        return tile[int(round(y)), int(round(x))]
    left = xy[:, 0] < np.median(xy[:, 0])
    top = xy[:, 1] < np.median(xy[:, 1])
    only_left = next(i for i in range(len(xy)) if left[i] and not top[i])
    only_top = next(i for i in range(len(xy)) if top[i] and not left[i])
    both = next(i for i in range(len(xy)) if top[i] and left[i])
    neither = next(i for i in range(len(xy)) if not top[i] and not left[i])
    r, g, b, a = at(only_left)
    assert r > 200 and b < 40 and a > 0
    r, g, b, a = at(only_top)
    assert b > 200 and r < 40 and a > 0
    r, g, b, a = at(both)
    assert r > 90 and b > 90  # the two colours mixed
    assert at(neither)[3] == 0

    bad = client.get("/api/v1/annotations/bins/expressions/genes/genes/0/0/0.png",
                     params={"gene": f"{alpha['feature_index']}:red:0:1"})
    assert bad.status_code == 422
