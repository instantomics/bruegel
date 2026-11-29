"""Cells as outlines (cell_index.py): a segmentation's outlines indexed by tile, repaired where
invalid, each cell sent once (by its centre), outlines zoomed in and dots zoomed out; tables of
cell types matched by id; the server's tiles, types and the cell under a point."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from fastapi.testclient import TestClient

from bruegel import cell_index as ci
from bruegel._zarr import create_array, open_group_v2
from bruegel.annotation_projects import project_from_config
from bruegel.annotation_server import create_annotation_app

SIDE = 2048  # project pixels: 4 x 4 tiles at level 0; 0.5 µm a pixel


def _segmentation(path: Path) -> list[str]:
    """Cells of 20 µm on a 40 µm grid over the section (25 x 25), as Vizgen writes them: WKB
    MultiPolygons in µm, an outline a plane (ZIndex 0 and 1), ids in EntityID. Cell c-0-0 has
    a self-crossing outline (a bow tie); cell c-1-0 has two parts."""
    rows = []
    ids = []
    for gy in range(25):
        for gx in range(25):
            x, y = gx * 40 + 5, gy * 40 + 5
            cid = f"c-{gx}-{gy}"
            if (gx, gy) == (0, 0):
                g = shapely.MultiPolygon([shapely.Polygon(
                    [(x, y), (x + 20, y + 20), (x + 20, y), (x, y + 20)])])
            elif (gx, gy) == (1, 0):
                g = shapely.MultiPolygon([shapely.box(x, y, x + 8, y + 20),
                                          shapely.box(x + 12, y, x + 20, y + 20)])
            else:
                g = shapely.MultiPolygon([shapely.box(x, y, x + 20, y + 20)])
            ids.append(cid)
            for z in (0, 1):
                rows.append({"EntityID": cid, "ZIndex": z, "Geometry": shapely.to_wkb(g)})
    pq.write_table(pa.Table.from_pylist(rows), str(path))
    return ids


@pytest.fixture
def index(tmp_path):
    ids = _segmentation(tmp_path / "cells.parquet")
    about = ci.build_cell_index(tmp_path / "cells.parquet", tmp_path / "index",
                                transform_xy=(2, 2, 0, 0), extent_xy=(SIDE, SIDE))
    return ids, about, ci.CellIndex(tmp_path / "index")


def test_every_cell_is_kept_repaired_and_sent_once(index):
    ids, about, ix = index
    assert about["cells"] == 625 and about["repaired"] == 1 and about["dropped"] == 0
    assert about["multipart"] >= 1 and about["plane"] == 1 and about["planes"] == [0, 1]
    assert about["columns"] == {"geometry": "Geometry", "cell": "EntityID", "plane": "ZIndex"}
    assert sorted(ix.ids.tolist()) == sorted(ids)
    # every cell in exactly one tile at full resolution, as outlines
    seen = []
    for ty in range(4):
        for tx in range(4):
            t = ix.tile(0, tx, ty)
            assert t.mode == "outlines"
            seen += np.unique(t.cells).tolist()
            # the rings' points: each ring closed, inside the section
            for r in range(len(t.cells)):
                a, b = t.ring_start[r], t.ring_start[r + 1]
                assert (t.x[a], t.y[a]) == (t.x[b - 1], t.y[b - 1])
    assert sorted(seen) == list(range(625))
    # the bow tie, repaired, is two triangles; the cell of two parts keeps both
    bow = ix.number()["c-0-0"]
    two = ix.number()["c-1-0"]
    t = ix.tile(0, 0, 0)
    assert (t.cells == bow).sum() == 2 and (t.cells == two).sum() == 2
    assert t.ring_outer[t.cells == two].all()
    # in pixels: cell c-2-0 is the box 85..105 µm, 170..210 px
    box = t.cells == ix.number()["c-2-0"]
    xs = t.x[np.repeat(box, np.diff(t.ring_start).astype(int))]
    assert xs.min() == pytest.approx(170) and xs.max() == pytest.approx(210)


def test_zoomed_out_each_cell_is_a_dot(index, monkeypatch):
    _, _, ix = index
    monkeypatch.setattr(ci, "OUTLINE_CAP", 100)
    assert ix.outlines_at(0) and not ix.outlines_at(2)
    top = ix.tile(2, 0, 0)
    assert top.mode == "dots" and len(top.cells) == 625
    assert top.x.min() == pytest.approx(30) and top.y.max() == pytest.approx(24 * 80 + 30)


def test_the_cell_under_a_point(index):
    _, _, ix = index
    assert ix.ids[ix.at(190, 30)] == "c-2-0"
    assert ix.at(150, 30) is None  # between cells
    # the cell of two parts (90-106 and 114-130 px): both, not the gap between
    assert ix.ids[ix.at(98, 30)] == ix.ids[ix.at(120, 30)] == "c-1-0"
    assert ix.at(110, 30) is None


def test_a_plane_and_columns_can_be_named(tmp_path):
    _segmentation(tmp_path / "cells.parquet")
    about = ci.build_cell_index(tmp_path / "cells.parquet", tmp_path / "i", plane=0)
    assert about["plane"] == 0
    with pytest.raises(ValueError, match="no plane 5"):
        ci.build_cell_index(tmp_path / "cells.parquet", tmp_path / "j", plane=5)
    with pytest.raises(ValueError, match="no column 'nope'"):
        ci.build_cell_index(tmp_path / "cells.parquet", tmp_path / "k", cell="nope")
    # instantomics' whole-section runs: WKB in geometry_wkb, ids in cell_id, no planes
    pq.write_table(pa.table({"cell_id": ["a", "b"], "geometry_wkb": [
        shapely.to_wkb(shapely.box(0, 0, 10, 10)), shapely.to_wkb(shapely.box(20, 0, 30, 10))]}),
        str(tmp_path / "run.parquet"))
    run = ci.build_cell_index(tmp_path / "run.parquet", tmp_path / "run")
    assert run["cells"] == 2 and run["plane"] is None and run["columns"]["cell"] == "cell_id"


def test_a_cell_whose_centre_is_just_outside_the_section(tmp_path):
    """A part of a run cut out keeps a cell whose outline crosses the edge; its centre may lie
    just outside (x < 0): it counts in the edge's tile at every level, as the build files it."""
    pq.write_table(pa.table({"cell_id": ["edge", "inside"], "geometry_wkb": [
        shapely.to_wkb(shapely.box(-1.4, 10, 1.0, 14)),
        shapely.to_wkb(shapely.box(900, 900, 910, 910))]}), str(tmp_path / "cut.parquet"))
    ci.build_cell_index(tmp_path / "cut.parquet", tmp_path / "i", transform_xy=(2, 2, 0, 0),
                        extent_xy=(SIDE, SIDE))
    index = ci.CellIndex(tmp_path / "i")
    assert index.cx.min() < 0
    assert [index.densest(level) for level in range(index.levels)][-1] == 2


def test_types_from_a_table_of_their_own(index, tmp_path):
    _, _, ix = index
    lines = ["EntityID,leiden"] + [f"c-{gx}-{gy},{(gx + gy) % 3}" for gy in range(25)
                                    for gx in range(25) if (gx, gy) != (3, 3)]
    lines.append("not-a-cell,1")
    (tmp_path / "types.csv").write_text("\n".join(lines) + "\n")
    t = ci.read_cell_types(tmp_path / "types.csv", ix, column="leiden")
    assert t.categories == ["0", "1", "2"] and sum(t.counts) == 624 and t.unmatched == 1
    assert t.codes[ix.number()["c-3-3"]] == ci.NO_TYPE
    assert t.categories[t.codes[ix.number()["c-1-0"]]] == "1"
    with pytest.raises(ValueError, match="no column 'type'"):
        ci.read_cell_types(tmp_path / "types.csv", ix, column="type")
    # numbers in their order: 2 before 10
    (tmp_path / "n.csv").write_text("cell_id,k\nc-0-0,10\nc-1-0,2\n")
    assert ci.read_cell_types(tmp_path / "n.csv", ix, column="k").categories == ["2", "10"]


def _project(tmp_path: Path):
    root = tmp_path / "section"
    _segmentation(tmp_path / "cells.parquet")
    ci.build_cell_index(tmp_path / "cells.parquet", root / "cells", transform_xy=(2, 2, 0, 0),
                        extent_xy=(SIDE, SIDE))
    (root / "types.csv").write_text("EntityID,leiden\nc-2-0,B\nc-1-0,A\n")
    # a zoom of two cells, and a row of a cell the segmentation lacks
    (root / "umap.csv").write_text("cell_id,x,y\nc-2-0,1.5,-2\nc-1-0,3,4\nnope,0,0\n")
    raster = open_group_v2(str(root / "image.zarr"))
    create_array(raster, "0", data=np.zeros((3, 64, 64), dtype=np.uint8), chunks=(3, 64, 64))
    raster.attrs["multiscales"] = [{"version": "0.4", "axes": [
        {"name": "c", "type": "channel"}, {"name": "y", "type": "space"},
        {"name": "x", "type": "space"}], "datasets": [{"path": "0"}]}]
    return project_from_config({
        "project_id": "p", "title": "P", "dataset_id": "p", "output_path": ".",
        "coordinate_extent": [0.0, 0.0, float(SIDE), float(SIDE)],
        "rasters": [{"raster_id": "image", "path": "image.zarr"}],
        "cells": [{"layer_id": "vizgen", "label": "Vizgen's cells", "index_path": "cells",
                   "color": "#ff00ff", "color_by": "leiden",
                   "types": [{"types_id": "leiden", "label": "Leiden", "path": "types.csv",
                              "column": "leiden", "colors": {"A": "#00ff00"}}],
                   "embeddings": [{"embedding_id": "umap", "label": "UMAP", "path": "umap.csv"}]}],
        "layer_order": ["cells:vizgen", "raster:image"],
    }, root)


def _client(project) -> TestClient:
    class Catalog:
        def get(self, project_id):
            return project

        def refresh(self):
            pass

        def __iter__(self):
            return iter([project])

    return TestClient(create_annotation_app(catalog=Catalog()))


def _read(body: bytes) -> tuple[dict, int]:
    n = int.from_bytes(body[:4], "little")
    return json.loads(body[4:4 + n]), 4 + n


def test_the_server_describes_and_sends_cells(tmp_path):
    client = _client(_project(tmp_path))
    layer = client.get("/api/v1/annotations/p").json()["cells"][0]
    assert layer["available"] and layer["cells"] == 625 and layer["repaired"] == 1
    assert layer["outline_levels"] == 3 and layer["color_by"] == "leiden"
    assert layer["types"][0]["colors"] == {"A": "#00ff00"}
    url = layer["tile_url"].replace("{level}", "0").replace("{x}", "0").replace("{y}", "0")
    head, at = _read(client.get(url).content)
    assert head["mode"] == "outlines" and head["rings"] == head["n"] > 0
    assert client.get(layer["tile_url"].replace("{level}", "9").replace("{x}", "0")
                      .replace("{y}", "0")).status_code == 404
    head, at = _read(client.get(layer["types"][0]["url"]).content)
    codes = np.frombuffer(client.get(layer["types"][0]["url"]).content, "<u2", head["cells"], at)
    assert head["categories"] == ["A", "B"] and head["counts"] == [1, 1]
    assert (codes != head["none"]).sum() == 2
    got = client.get(layer["at_url"], params={"x": 190, "y": 30}).json()
    assert got["cell"] == "c-2-0" and got["types"] == {"leiden": "B"}
    assert client.get(layer["at_url"], params={"x": 150, "y": 30}).json() == {"cell": None}
    assert client.get("/api/v1/annotations/p/cells/vizgen/types/nope.bin").status_code == 404


def test_an_embedding_and_the_centres_by_the_cells_number(tmp_path):
    client = _client(_project(tmp_path))
    layer = client.get("/api/v1/annotations/p").json()["cells"][0]
    assert [(e["embedding_id"], e["label"]) for e in layer["embeddings"]] == [("umap", "UMAP")]
    body = client.get(layer["embeddings"][0]["url"]).content
    head, at = _read(body)
    assert (head["cells"], head["placed"], head["unmatched"]) == (625, 2, 1)
    assert head["extent"] == [1.5, -2.0, 3.0, 4.0]
    xy = np.frombuffer(body, "<f4", 2 * head["cells"], at).reshape(2, -1)
    index = ci.open_cell_index(tmp_path / "section" / "cells")
    n = index.number()["c-1-0"]
    assert xy[:, n].tolist() == [3.0, 4.0] and int(np.isnan(xy[0]).sum()) == 623
    body = client.get(layer["centres_url"]).content
    head, at = _read(body)
    centres = np.frombuffer(body, "<f4", 2 * head["cells"], at).reshape(2, -1)
    assert centres[:, n].tolist() == index.centres[n].tolist()
    assert client.get("/api/v1/annotations/p/cells/vizgen/embeddings/nope.bin").status_code == 404


def _matrix(path: Path) -> None:
    """Counts by gene (CSC) of three cells, two of them the segmentation's: Alpha 5 in c-2-0
    and 1 in c-1-0, Beta 7 in a cell it lacks; a control codeword left out of the genes."""
    import zarr
    from zarr.storage import ZipStore

    store = ZipStore(str(path), mode="w")
    root = zarr.open_group(store, mode="w", zarr_format=2)
    obs = root.create_group("obs")
    barcode = obs.create_array("barcode", shape=(3,), dtype=str)
    barcode[:] = np.array(["c-2-0", "c-1-0", "elsewhere"])
    var = root.create_group("var")
    names = var.create_array("feature_name", shape=(3,), dtype=str)
    names[:] = np.array(["Alpha", "Beta", "NegControlCodeword_0001"])
    kind = var.create_group("feature_type")
    kind.create_array("codes", data=np.array([0, 0, 1], dtype=np.int8))
    categories = kind.create_array("categories", shape=(2,), dtype=str)
    categories[:] = np.array(["Gene Expression", "Negative Control Codeword"])
    x = root.create_group("X")
    x.attrs.update({"encoding-type": "csc_matrix", "shape": [3, 3]})
    x.create_array("indptr", data=np.array([0, 2, 3, 3], dtype=np.int64))
    x.create_array("indices", data=np.array([0, 1, 2], dtype=np.int64))
    x.create_array("data", data=np.array([5, 1, 7], dtype=np.int32))
    store.close()


def test_a_genes_count_in_each_cell(tmp_path):
    project = _project(tmp_path)
    _matrix(tmp_path / "section" / "matrix.zarr.zip")
    layer = dict(project.config.cells[0].model_dump())
    layer["matrix_path"] = "matrix.zarr.zip"
    config = {**project.config.model_dump(), "cells": [layer]}
    client = _client(project_from_config(config, tmp_path / "section"))
    spec = client.get("/api/v1/annotations/p").json()["cells"][0]
    assert client.get(spec["gene_search_url"], params={"q": "a"}).json() == {
        "genes": ["Alpha", "Beta"], "count": 2}
    body = client.get(spec["gene_url"], params={"name": "alpha"}).content
    head, at = _read(body)
    values = np.frombuffer(body, "<f4", head["cells"], at)
    index = ci.open_cell_index(tmp_path / "section" / "cells")
    n = index.number()
    assert head["gene"] == "Alpha" and head["nonzero"] == 2 and head["max"] == 5.0
    assert values[n["c-2-0"]] == 5.0 and values[n["c-1-0"]] == 1.0 and values.sum() == 6.0
    assert client.get(spec["gene_url"], params={"name": "NegControlCodeword_0001"}).status_code == 404
