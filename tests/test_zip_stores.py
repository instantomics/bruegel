"""A pyramid and an expression cache packed into one zip each (``_stores.pack``) are read
in place, as their folders are: the same tiles, the same genes, the same picture."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from test_view import _project

from bruegel import _stores as stores
from bruegel import view
from bruegel.annotation_projects import project_from_config
from bruegel.annotation_server import TILE_SIZE, _load_expression_cache, _read_raster_tile
from bruegel.expression_cache import read_expression_cache
from bruegel.pyramid import convert_regions_to_ome_ngff


def _packed(tmp_path: Path):
    """The test project's image and expression cache as zips, beside the folders."""
    folders = _project(tmp_path)
    root = folders.root
    stores.pack(root / "image.zarr", root / "image.zarr.zip")
    stores.pack(root / "expression", root / "expression.zip")
    config = folders.config.model_dump(mode="json", exclude_none=True)
    config["rasters"] = [{**r, "path": "image.zarr.zip"} for r in config["rasters"]]
    config["expressions"] = [{**e, "cache_path": "expression.zip"}
                             for e in config["expressions"]]
    return folders, project_from_config(config, root), root


def test_pack_stores_the_chunks_as_they_are(tmp_path: Path) -> None:
    _, _, root = _packed(tmp_path)
    with zipfile.ZipFile(root / "expression.zip") as z:
        assert {i.compress_type for i in z.infolist()} == {zipfile.ZIP_STORED}
        assert ".complete.json" in z.namelist() and "features.parquet" in z.namelist()
    assert stores.available(root / "expression.zip")
    assert not stores.available(root / "nothing.zip")
    assert stores.member(root / "expression.zip", "nope") is None


def test_a_zipped_cache_reads_as_its_folder(tmp_path: Path) -> None:
    _, _, root = _packed(tmp_path)
    a = read_expression_cache(root / "expression")
    b = read_expression_cache(root / "expression.zip")
    assert a.feature_symbols == b.feature_symbols and a.completion == b.completion
    for gene in range(len(a.feature_ids)):
        for x, y in zip(a.column(gene), b.column(gene), strict=True):
            assert np.array_equal(x, y)
    assert np.array_equal(np.asarray(a.coordinates_yx[:]), np.asarray(b.coordinates_yx[:]))


def test_the_server_and_a_view_draw_the_same_from_zips(tmp_path: Path) -> None:
    folders, zips, root = _packed(tmp_path)
    assert _read_raster_tile(root / "image.zarr", None, z=0, x=0, y=0) == \
        _read_raster_tile(root / "image.zarr.zip", None, z=0, x=0, y=0)
    cache = _load_expression_cache(zips, zips.expression("genes"))
    assert [f.feature_symbol for f in cache.features] == ["Alpha", "Beta", "Rest"]
    show = ["expression:alpha", "raster:image"]
    a = np.asarray(view.render(folders, size=256, show=show).image)
    b = np.asarray(view.render(zips, size=256, show=show).image)
    assert a.shape == b.shape and np.array_equal(a, b)


def test_a_large_pyramid_packed_gives_its_regions_and_tiles(tmp_path: Path) -> None:
    """A 4096 x 4096 picture in chunks of 256, packed: its pixels and a tile at full
    resolution, from the zip."""
    side = 4096
    rng = np.random.default_rng(0)
    yy, xx = np.indices((side, side))
    pixels = (np.stack([xx % 256, yy % 256, (xx + yy) % 256], axis=2)
              + rng.integers(0, 16, (side, side, 3))).clip(0, 255).astype(np.uint8)

    def read(x, y, w, h):
        return pixels[y:y + h, x:x + w]

    convert_regions_to_ome_ngff(read, (side, side), tmp_path / "big.zarr", name="big",
                                chunk_shape=(256, 256), min_level_size=256)
    packed = stores.pack(tmp_path / "big.zarr", tmp_path / "big.zarr.zip")
    with zipfile.ZipFile(packed) as z:
        assert len(z.namelist()) > 300  # the chunks of every level, one file
    root = stores.open_read(packed)
    level0 = root[root.attrs["multiscales"][0]["datasets"][0]["path"]]
    assert np.array_equal(np.asarray(level0[:, 1000:1100, 2000:2100]),
                          np.moveaxis(pixels[1000:1100, 2000:2100], -1, 0))
    tile = _read_raster_tile(packed, None, z=4, x=3, y=5)
    assert Image.open(io.BytesIO(tile)).size == (TILE_SIZE, TILE_SIZE)
