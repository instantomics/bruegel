"""Gene expression of binned data (Visium HD) on the map: bins as squares of the bin's size,
turned as the grid is, and several genes at once, each in its colour, in order and size."""

from __future__ import annotations

import io
import math
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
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


def _project(tmp_path: Path, expressions: list[dict] | None = None):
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
        "expressions": expressions or [{"expression_id": "genes", "label": "Genes",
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
    assert r > 200 and b < 40  # the first asked for is on top
    assert at(neither)[3] == 0

    # the other way round: the top gene's colour where both are
    swapped = _pixels(client.get(
        "/api/v1/annotations/bins/expressions/genes/genes/0/0/0.png",
        params=[("gene", f"{beta['feature_index']}:0000ff:0:{beta['default_vmax']}"),
                ("gene", f"{alpha['feature_index']}:ff0000:0:{alpha['default_vmax']}")]))
    x0, y0 = xy[both]
    r, g, b, a = swapped[int(round(y0)), int(round(x0))]
    assert b > 200 and r < 40

    # a size: the squares half as wide cover about a quarter of the area
    half = _pixels(client.get(
        "/api/v1/annotations/bins/expressions/genes/genes/0/0/0.png",
        params={"gene": f"{alpha['feature_index']}:ff0000:0:{alpha['default_vmax']}:0.5"}))
    full = _pixels(client.get(
        "/api/v1/annotations/bins/expressions/genes/genes/0/0/0.png",
        params={"gene": f"{alpha['feature_index']}:ff0000:0:{alpha['default_vmax']}"}))
    ratio = (half[..., 3] > 0).sum() / (full[..., 3] > 0).sum()
    assert 0.15 < ratio < 0.5, ratio  # 3 px squares: their edges round up
    for size in ("0", "9", "x"):
        response = client.get("/api/v1/annotations/bins/expressions/genes/genes/0/0/0.png",
                               params={"gene": f"{alpha['feature_index']}:ff0000:0:1:{size}"})
        assert response.status_code == 422

    bad = client.get("/api/v1/annotations/bins/expressions/genes/genes/0/0/0.png",
                     params={"gene": f"{alpha['feature_index']}:red:0:1"})
    assert bad.status_code == 422


def test_the_reader_knows_the_capture_area_from_every_listed_bin() -> None:
    from bruegel.visium_hd import capture_area_xy

    rows, cols = np.indices((4, 5))  # the whole grid; only some bins are tissue
    positions = pd.DataFrame({
        "array_row": rows.ravel(), "array_col": cols.ravel(),
        "pxl_row_in_fullres": 100 + rows.ravel() * 10.0,
        "pxl_col_in_fullres": 200 + cols.ravel() * 10.0,
    })
    corners = capture_area_xy(positions)
    np.testing.assert_allclose(corners, [[195, 95], [245, 95], [245, 135], [195, 135]])


def _big_project(tmp_path: Path, with_area: bool, spacing: float = SPACING,
                 jitter: float = 0.0, voronoi: bool = False):
    """A grid in a 4096 px image of eight levels: far zoomed out, a bin is under a pixel."""
    root = tmp_path / "big"
    root.mkdir()
    raster = open_group_v2(str(root / "image.zarr"))
    size = 4096
    datasets = []
    for level in range(8):
        n = size // 2**level
        create_array(raster, str(level), shape=(3, n, n), chunks=(3, 512, 512), dtype="u1",
                     fill_value=255)
        datasets.append({"path": str(level)})
    raster.attrs["multiscales"] = [{"version": "0.4", "axes": [
        {"name": "c", "type": "channel"}, {"name": "y", "type": "space"},
        {"name": "x", "type": "space"}], "datasets": datasets}]
    jj, ii = np.meshgrid(np.arange(60), np.arange(60))
    xy = np.column_stack([1000 + jj.ravel() * spacing, 1000 + ii.ravel() * spacing])
    # sites on no grid (StrataMap's): each moved off its place by up to ``jitter`` bins
    xy += np.random.default_rng(3).uniform(-jitter, jitter, xy.shape) * spacing
    counts = np.column_stack([np.full(len(xy), 5.0), np.full(len(xy), 1.0)]).astype(np.float32)
    adata = anndata.AnnData(
        X=sparse.csr_matrix(counts), obs=pd.DataFrame(index=[f"b{i}" for i in range(len(xy))]),
        var=pd.DataFrame({"symbol": ["Alpha", "Rest"]}, index=["a", "r"]))
    adata.layers["counts"] = sparse.csr_matrix(counts)
    adata.obsm["spatial"] = xy.astype(np.float32)
    if with_area:
        adata.uns["capture_area_xy"] = np.array(
            [[900.0, 900.0], [1500.0, 900.0], [1500.0, 1500.0], [900.0, 1500.0]])
    adata.write_h5ad(tmp_path / "big.h5ad")
    build_expression_cache(tmp_path / "big.h5ad", root / "expression", layer="counts",
                           coordinates_obsm="spatial", coordinate_order="x_y",
                           feature_symbol_column="symbol")
    project = project_from_config({
        "project_id": "big", "title": "Big", "dataset_id": "big", "output_path": ".",
        "coordinate_extent": [0.0, 0.0, float(size), float(size)],
        "rasters": [{"raster_id": "image", "path": "image.zarr"}],
        "expressions": [{"expression_id": "genes", "label": "Genes",
                         "cache_path": "expression", "voronoi": voronoi}],
    }, root)

    class Catalog:
        def get(self, project_id):
            return project

        def refresh(self):
            pass

        def __iter__(self):
            return iter([project])

    return TestClient(create_annotation_app(catalog=Catalog()))


def test_sites_on_no_grid_are_their_voronoi_cells_and_squares_far_out(tmp_path: Path) -> None:
    """StrataMap's native sites: about one a µm², on no grid. Close up each is the area nearer
    to it than to any other, so they tile the tissue without gaps or overlaps and stop at its
    edge; far zoomed out they still colour their pixels."""
    client = _big_project(tmp_path, with_area=False, jitter=0.35, voronoi=True)
    alpha = client.get("/api/v1/annotations/big/expressions/genes/features",
                       params={"q": "Alpha"}).json()["features"][0]
    url = "/api/v1/annotations/big/expressions/genes/genes/{}/{}/{}.png"
    gene = {"gene": f"{alpha['feature_index']}:ff0000:0:{alpha['default_vmax']}"}
    # full resolution (level 7, tiles of 512): the sites' tile, well inside them, filled
    close = _pixels(client.get(url.format(7, 2, 2), params=gene))[..., 3]
    assert (close[40:300, 40:300] > 0).mean() > 0.99
    # beyond the last site by more than a site's side: nothing
    edge = 1000 + 59 * SPACING + 0.35 * SPACING - 1024 + 2 * SPACING
    assert not close[:300, int(edge):].any()
    # a size: below 1 the cells are inset, gaps between them
    half = {"gene": gene["gene"] + ":0.5"}
    inset = _pixels(client.get(url.format(7, 2, 2), params=half))[40:300, 40:300, 3]
    assert 0.1 < (inset > 0).mean() < 0.6
    # level 0 of eight: a site under a twentieth of a pixel, still there (dots were not)
    far = np.argwhere(_pixels(client.get(url.format(0, 0, 0), params=gene))[..., 3] > 0)
    assert len(far) > 0 and far.min() >= 7 and far.max() <= 11


def test_a_few_coloured_sites_grow_into_round_patches() -> None:
    """Above 1, a site a gene was counted in also takes a disc as wide as the size says
    over its neighbours the gene was not counted in (Clec4f's few sites among Alb's)."""
    from bruegel import drawing

    rng = np.random.default_rng(1)
    jj, ii = np.meshgrid(np.arange(40), np.arange(40))
    xy = np.column_stack([jj.ravel(), ii.ravel()]) * 10.0 + rng.uniform(-3, 3, (1600, 2))
    order = np.argsort(xy[:, 0])
    xs, ys = xy[order, 0], xy[order, 1]
    sites = drawing.Sites(xs.astype(np.float32), ys.astype(np.float32), 10.0)
    one = np.flatnonzero((np.abs(xs - 200) < 6) & (np.abs(ys - 200) < 6))[:1]
    rgba = np.array([[255, 0, 0, 255]], np.uint8)

    def area(size: float) -> int:
        picture = drawing.draw_points(xs[one], ys[one], rgba, region=(150, 150, 250, 250),
                                      size=(100, 100), grid=(10.0 * size, 0.0), sites=sites)
        return int((np.asarray(picture)[..., 3] > 0).sum())

    assert 60 < area(1) < 160  # its own cell, about 10 by 10
    assert 0.8 < area(3) / (np.pi * 15 ** 2) < 1.2  # a disc 30 wide


def test_far_zoomed_out_bins_still_colour_their_pixels(tmp_path: Path) -> None:
    client = _big_project(tmp_path, with_area=True)
    alpha = client.get("/api/v1/annotations/big/expressions/genes/features",
                       params={"q": "Alpha"}).json()["features"][0]
    # level 0 of eight: 128 image pixels to a tile pixel, a bin under a twentieth of one
    tile = _pixels(client.get(
        "/api/v1/annotations/big/expressions/genes/genes/0/0/0.png",
        params={"gene": f"{alpha['feature_index']}:ff0000:0:{alpha['default_vmax']}"}))
    painted = np.argwhere(tile[..., 3] > 0)
    assert len(painted) > 0
    # where the grid is: 1000..1354 image pixels, so 7..10 tile pixels
    assert painted.min() >= 7 and painted.max() <= 11


def test_the_outline_of_the_slide_and_a_genes_histogram(tmp_path: Path) -> None:
    client = _big_project(tmp_path, with_area=True)
    expression = client.get("/api/v1/annotations/big").json()["expressions"][0]
    assert expression["outline"] == [[900, 900], [1500, 900], [1500, 1500], [900, 1500]]
    alpha = client.get("/api/v1/annotations/big/expressions/genes/features",
                       params={"q": "Alpha"}).json()["features"][0]
    hist = client.get(expression["histogram_url"].replace(
        "{feature_index}", str(alpha["feature_index"]))).json()
    assert hist["nonzero"] == 3600 and sum(hist["counts"]) == 3600
    assert len(hist["counts"]) == 96 and hist["max"] > 0


def test_without_its_capture_area_the_outline_is_around_the_bins(tmp_path: Path) -> None:
    client = _big_project(tmp_path, with_area=False)
    outline = np.asarray(client.get("/api/v1/annotations/big").json()["expressions"][0]["outline"])
    half = SPACING / 2
    np.testing.assert_allclose(outline.min(axis=0), [1000 - half, 1000 - half], atol=0.5)
    np.testing.assert_allclose(outline.max(axis=0), [1000 + 59 * SPACING + half] * 2, atol=0.5)


def test_bins_a_pixel_or_two_wide_leave_no_gaps_between_them(tmp_path: Path) -> None:
    client = _big_project(tmp_path, with_area=True, spacing=5.6)
    alpha = client.get("/api/v1/annotations/big/expressions/genes/features",
                       params={"q": "Alpha"}).json()["features"][0]
    # level 5 of eight: 4 image pixels to a tile pixel, a bin of 5.6 is 1.4 pixels wide
    tile = _pixels(client.get(
        "/api/v1/annotations/big/expressions/genes/genes/5/0/0.png",
        params={"gene": f"{alpha['feature_index']}:ff0000:0:{alpha['default_vmax']}"}))
    inside = tile[252:330, 252:330, 3]  # well within the grid (1000..1330 image pixels)
    assert (inside > 0).all(), f"{(inside == 0).sum()} empty pixels between bins"


def test_a_marker_set_is_one_colour_its_genes_mean(tmp_path: Path) -> None:
    client = _project(tmp_path)
    expression = client.get("/api/v1/annotations/bins").json()["expressions"][0]

    # a list typed or pasted: names in any case, separators of any kind; unknown ones said
    resolved = client.get(expression["resolve_url"],
                          params={"names": "alpha, BETA\nNope;Alpha"}).json()
    assert [f["feature_symbol"] for f in resolved["features"]] == ["Alpha", "Beta"]
    assert resolved["missing"] == ["Nope"]
    alpha, beta = (f["feature_index"] for f in resolved["features"])
    members = f"{alpha}+{beta}"

    # its histogram: the mean per bin, where any of its genes was counted
    hist = client.get(expression["set_histogram_url"].replace("{features}", members)).json()
    assert hist["nonzero"] == 75  # 50 left + 50 top - 25 both
    assert hist["max"] > 0 and 0 < hist["default_vmax"] <= hist["max"]

    # one colour; where both genes are, stronger than where one is
    tile = _pixels(client.get(
        "/api/v1/annotations/bins/expressions/genes/genes/0/0/0.png",
        params={"gene": f"{members}:00ff00:0:{hist['max']}"}))
    xy = _grid()
    left = xy[:, 0] < np.median(xy[:, 0])
    top = xy[:, 1] < np.median(xy[:, 1])
    def at(i):
        x, y = xy[i]
        return tile[int(round(y)), int(round(x))]
    both = next(i for i in range(len(xy)) if top[i] and left[i])
    one = next(i for i in range(len(xy)) if left[i] and not top[i])
    neither = next(i for i in range(len(xy)) if not top[i] and not left[i])
    assert at(both)[1] > 200 and at(both)[0] < 40
    assert at(both)[3] > at(one)[3] > 0
    assert at(neither)[3] == 0

    for bad in (f"{alpha}+{alpha}", f"{alpha}+x", "999"):
        response = client.get("/api/v1/annotations/bins/expressions/genes/genes/0/0/0.png",
                              params={"gene": f"{bad}:00ff00:0:1"})
        assert response.status_code in (404, 422), bad


def test_an_expression_cache_is_read_once_also_from_many_threads(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from bruegel import annotation_server

    client = _project(tmp_path)
    annotation_server._EXPRESSION_CACHES.clear()
    url = "/api/v1/annotations/bins/expressions/genes/features"
    with ThreadPoolExecutor(8) as pool:
        replies = list(pool.map(lambda _: client.get(url, params={"q": "a"}).status_code, range(24)))
    assert replies == [200] * 24
    assert len(annotation_server._EXPRESSION_CACHES) == 1


def test_a_layer_starts_with_the_genes_its_config_names(tmp_path: Path) -> None:
    client = _project(tmp_path, [
        {"expression_id": "genes", "label": "Genes", "cache_path": "expression"},
        {"expression_id": "kc", "label": "Kupffer-cell genes", "cache_path": "expression",
         "genes": [{"name": "beta", "color": "#17BECF", "maximum": 2.0},
                   {"name": "Alpha", "color": "#e4572e"},
                   {"name": "Gamma", "color": "#000000"},
                   {"name": "KC set", "genes": ["alpha", "Beta", "Delta"], "color": "#00ff00",
                    "visible": False}]},
    ])
    plain, kc = client.get("/api/v1/annotations/bins").json()["expressions"]
    assert plain["genes"] == [] and plain["diagnostics"] == []
    assert [g["feature"]["feature_symbol"] for g in kc["genes"]] == ["Beta", "Alpha", "Alpha"]
    beta, alpha, both = kc["genes"]
    assert beta["color"] == "#17becf" and beta["vmin"] == 0 and beta["vmax"] == 2.0
    assert alpha["vmax"] == alpha["feature"]["default_vmax"] and alpha["set"] is None
    # a marker set: its genes found, its range the set's own (as its histogram says)
    assert both["set"]["name"] == "KC set" and both["visible"] is False and beta["visible"]
    assert [f["feature_symbol"] for f in both["set"]["features"]] == ["Alpha", "Beta"]
    members = "+".join(str(f["feature_index"]) for f in both["set"]["features"])
    hist = client.get(kc["set_histogram_url"].replace("{features}", members)).json()
    assert both["vmin"] == 0 and both["vmax"] == hist["default_vmax"]
    assert kc["diagnostics"] == ["'Gamma' is no gene of this layer",
                                 "'Delta' is no gene of this layer"]
    # the same counts, drawn the same way
    tile = client.get(kc["genes_tile_url"].format(z=0, x=0, y=0),
                      params={"gene": f"{alpha['feature']['feature_index']}:e4572e:0:3"})
    assert tile.status_code == 200


def test_bins_of_a_few_counts_keep_their_counts(tmp_path: Path) -> None:
    """2 um bins hold a few counts: per library size, one count in a bin of one would look
    like a peak. normalization="none" keeps log1p(count), and says so."""
    from bruegel.expression_cache import read_expression_cache

    xy = _grid(4)
    counts = np.zeros((len(xy), 2), np.float32)
    counts[0] = (1, 0)  # a bin of one count, of Alpha
    counts[1] = (3, 9)
    adata = anndata.AnnData(
        X=sparse.csr_matrix(counts), obs=pd.DataFrame(index=[f"b{i}" for i in range(len(xy))]),
        var=pd.DataFrame({"symbol": ["Alpha", "Beta"]}, index=["a", "b"]))
    adata.layers["counts"] = sparse.csr_matrix(counts)
    adata.obsm["spatial"] = xy.astype(np.float32)
    adata.write_h5ad(tmp_path / "two.h5ad")
    for how in ("none", "library_size"):
        build_expression_cache(tmp_path / "two.h5ad", tmp_path / how, layer="counts",
                               coordinates_obsm="spatial", feature_symbol_column="symbol",
                               normalization=how)
    raw = read_expression_cache(tmp_path / "none")
    rows, values = raw.column(raw.find("Alpha"))
    assert dict(zip(rows.tolist(), np.round(values, 4).tolist())) == {
        0: round(float(np.log1p(1)), 4), 1: round(float(np.log1p(3)), 4)}
    per = read_expression_cache(tmp_path / "library_size")
    assert per.column(per.find("Alpha"))[1][0] > 9  # log1p(1 / 1 * 10000)
    with pytest.raises(ValueError, match="normalization"):
        build_expression_cache(tmp_path / "two.h5ad", tmp_path / "x", layer="counts",
                               coordinates_obsm="spatial", normalization="per_area")

    root = tmp_path / "section"
    root.mkdir()
    raster = open_group_v2(str(root / "image.zarr"))
    create_array(raster, "0", data=np.full((3, 64, 64), 255, dtype=np.uint8), chunks=(3, 64, 64))
    raster.attrs["multiscales"] = [{"version": "0.4", "axes": [
        {"name": "c", "type": "channel"}, {"name": "y", "type": "space"},
        {"name": "x", "type": "space"}], "datasets": [{"path": "0"}]}]
    import shutil
    shutil.copytree(tmp_path / "none", root / "two")
    project = project_from_config({
        "project_id": "two", "title": "Two", "dataset_id": "two", "output_path": ".",
        "coordinate_extent": [0.0, 0.0, 64.0, 64.0],
        "rasters": [{"raster_id": "image", "path": "image.zarr"}],
        "expressions": [{"expression_id": "two", "label": "2 um", "cache_path": "two"}]}, root)

    class Catalog:
        def get(self, project_id):
            return project

        def refresh(self):
            pass

        def __iter__(self):
            return iter([project])

    described = TestClient(create_annotation_app(catalog=Catalog())).get(
        "/api/v1/annotations/two").json()["expressions"][0]["normalization"]
    assert described == {"method": "log1p_count", "layer": "counts", "target_sum": None}
