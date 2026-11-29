"""10x's in situ outputs (tenx_insitu.py): ids as 10x writes them, outlines, tables of types
and embeddings, and transcripts as batches for the transcript index; on small stores made the
way Atera's are (zarr v2 in zips)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import pyarrow.parquet as pq
import shapely
import zarr
from zarr.storage import ZipStore

from bruegel import tenx_insitu as tx
from bruegel import transcript_index as ti

GENES = ["ACTB", "UMOD", "NegControlCodeword_0001", "UnassignedCodeword_0001"]
CATEGORY_COLUMNS = ["is_gene", "is_negative_control_codeword", "is_negative_control_probe",
                    "is_unassigned_codeword"]


def _zip(path: Path):
    store = ZipStore(str(path), mode="w")
    return store, zarr.open_group(store, mode="w", zarr_format=2)


def _cells(path: Path) -> None:
    store, root = _zip(path)
    root.create_array("cell_id", data=np.array([[25465, 1], [35945, 1]], dtype=np.uint32))
    cell = root.create_group("polygon_sets").create_group("1")
    rows = np.zeros((2, 50), dtype=np.float32)
    rows[0, :8] = [0, 0, 10, 0, 10, 10, 0, 10]  # a square, four points
    rows[1, :6] = [20, 20, 30, 20, 25, 30]  # a triangle
    cell.create_array("vertices", data=rows)
    cell.create_array("num_vertices", data=np.array([4, 3], dtype=np.int32))
    cell.create_array("cell_index", data=np.array([0, 1], dtype=np.uint32))
    store.close()


def _strings(group, name: str, values: list[str]) -> None:
    """Strings as 10x's AnnData has them: variable-length UTF-8."""
    array = group.create_array(name, shape=(len(values),), dtype=str)
    array[:] = np.array(values)


def _matrix(path: Path) -> None:
    store, root = _zip(path)
    obs = root.create_group("obs")
    _strings(obs, "barcode", ["aaaagdhj-1", "aaaaimgj-1"])
    obs.create_array("cell_area", data=np.array([100.0, 50.0]))
    leiden = obs.create_group("leiden_res_1.0")
    leiden.create_array("codes", data=np.array([1, -1], dtype=np.int8))
    _strings(leiden, "categories", ["0", "1"])
    obsm = root.create_group("obsm")
    obsm.create_array("X_umap", data=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    obsm.create_array("X_pca", data=np.zeros((2, 5), dtype=np.float32))
    store.close()


def _transcripts(path: Path) -> None:
    store, root = _zip(path)
    root.attrs.update({"gene_names": GENES, "codeword_gene_mapping": [0, 1, 2, 3, 1]})
    flags = np.zeros((4, 4), dtype=bool)
    flags[[0, 1], 0] = True
    flags[2, 1] = True
    flags[3, 3] = True
    category = root.create_array("gene_category", data=flags)
    category.attrs["column_names"] = CATEGORY_COLUMNS
    square = root.create_group("grid").create_group("0,0")
    # x, y in µm, z: 2.4 and 3.6 µm; codewords 0..4 (4 is UMOD's second)
    square.create_array("location", data=np.array(
        [[1, 1, 2.4], [2, 2, 3.6], [3, 3, 2.4], [4, 4, 3.6], [5, 5, 2.4]], dtype=np.float32))
    square.create_array("codeword_identity", data=np.array([[0], [1], [2], [3], [4]],
                                                           dtype=np.uint32))
    square.create_array("quality_score", data=np.array([[30], [20], [10], [40], [60]],
                                                       dtype=np.float16))
    store.close()


def test_ids_as_ten_x_writes_them():
    assert tx.cell_ids(np.array([[25465, 1], [35945, 1], [0, 2]])).tolist() == [
        "aaaagdhj-1", "aaaaimgj-1", "aaaaaaaa-2"]


def test_outlines_as_a_table_of_cells(tmp_path):
    _cells(tmp_path / "cells.zarr.zip")
    assert tx.write_cells(tmp_path / "cells.zarr.zip", tmp_path / "cells.parquet") == 2
    table = pq.read_table(tmp_path / "cells.parquet")
    assert table["cell_id"].to_pylist() == ["aaaagdhj-1", "aaaaimgj-1"]
    geoms = shapely.from_wkb(table["geometry"].to_numpy(zero_copy_only=False))
    assert shapely.area(geoms).tolist() == [100.0, 50.0]
    # the cell index reads it as any segmentation
    from bruegel.cell_index import build_cell_index

    about = build_cell_index(tmp_path / "cells.parquet", tmp_path / "index",
                             transform_xy=(2, 2, 0, 0))
    assert about["cells"] == 2 and about["columns"]["cell"] == "cell_id"


def test_clusters_and_labels_as_tables_of_types_and_umap_as_positions(tmp_path):
    _matrix(tmp_path / "matrix.zarr.zip")
    about = tx.write_cell_tables(tmp_path / "matrix.zarr.zip", tmp_path / "tables")
    assert list(about["types"]) == ["leiden_res_1.0"]  # numbers per cell are no types
    assert list(about["embeddings"]) == ["umap"]  # PCA is no picture
    types = pq.read_table(tmp_path / "tables" / "types" / "leiden_res_1.0.parquet").to_pydict()
    assert types == {"cell_id": ["aaaagdhj-1", "aaaaimgj-1"], "leiden_res_1.0": ["1", ""]}
    umap = pq.read_table(tmp_path / "tables" / "embeddings" / "umap.parquet").to_pydict()
    assert umap == {"cell_id": ["aaaagdhj-1", "aaaaimgj-1"], "x": [1.0, 3.0], "y": [2.0, 4.0]}


def test_transcripts_genes_and_negative_controls_with_their_quality(tmp_path):
    _transcripts(tmp_path / "t.zarr.zip")
    batches, blanks = tx.transcript_batches(tmp_path / "t.zarr.zip")
    assert blanks == {"NegControlCodeword_0001"}
    about = ti.build_transcript_index_from(
        batches, tmp_path / "index", transform_xy=(10, 10, 0, 0), extent_xy=(100, 100),
        has_z=True, has_score=True, blank=lambda n: n in blanks, quality=tx.QUALITY)
    ix = ti.TranscriptIndex(tmp_path / "index")
    # the unassigned codeword is left out; UMOD has two codewords
    assert dict(zip(ix.names, ix.totals.tolist())) == {"ACTB": 1, "NegControlCodeword_0001": 1,
                                                        "UMOD": 2}
    assert about["planes"] == [2.0, 4.0]  # µm, rounded to whole µm
    assert about["certainty"]["blanks"] == 1 and about["certainty"]["genes"] == 2
    tile = ix.tile(0, 0, 0, None)
    assert sorted(tile.x.tolist()) == [10.0, 20.0, 30.0, 50.0]
    # quality 20 and more: the control (10) and none of the genes' go
    strict = ix.tile(0, 0, 0, None, score=20 / tx.QUALITY_SCALE)
    assert sorted(strict.x.tolist()) == [10.0, 20.0, 50.0]
    # the certainties offered: the quality's steps, each with what it keeps of the genes'
    choices = ti.certainty_choices(about)
    assert [c.get("label") for c in choices] == [None, "Q ≥ 20", "Q ≥ 30"]
    assert [c["kept"] for c in choices] == [1.0, 1.0, pytest.approx(2 / 3, abs=1e-4)]
    q30 = ix.tile(0, 0, 0, None, score=choices[2]["score"])
    assert sorted(q30.x.tolist()) == [10.0, 50.0]
