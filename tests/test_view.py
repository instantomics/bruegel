"""A picture of a region (bruegel.view): the layers in the config's order, each drawn as the
viewer draws it, in a picture or in matplotlib."""

from __future__ import annotations

import json
from pathlib import Path

import anndata
import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from bruegel import view
from bruegel._zarr import create_array, open_group_v2
from bruegel.annotation_projects import project_from_config
from bruegel.expression_cache import build_expression_cache

matplotlib.use("Agg")

SIDE = 64


def _project(tmp_path: Path, **extra):
    """A 64 x 64 grey image; bins every 4 px; Alpha counted in the left half, Beta in the
    top half; a score table; a group with one square."""
    root = tmp_path / "section"
    root.mkdir(parents=True)
    raster = open_group_v2(str(root / "image.zarr"))
    create_array(raster, "0", data=np.full((3, SIDE, SIDE), 100, dtype=np.uint8),
                 chunks=(3, SIDE, SIDE))
    raster.attrs["multiscales"] = [{"version": "0.4", "axes": [
        {"name": "c", "type": "channel"}, {"name": "y", "type": "space"},
        {"name": "x", "type": "space"}], "datasets": [{"path": "0"}]}]
    jj, ii = np.meshgrid(np.arange(16), np.arange(16))
    xy = np.column_stack([jj.ravel() * 4 + 2, ii.ravel() * 4 + 2]).astype(np.float32)
    left, top = xy[:, 0] < SIDE / 2, xy[:, 1] < SIDE / 2
    counts = np.column_stack([left * 20.0, top * 20.0, np.full(len(xy), 1.0)]).astype(np.float32)
    adata = anndata.AnnData(
        X=sparse.csr_matrix(counts),
        obs=pd.DataFrame(index=[f"bin-{i}" for i in range(len(xy))]),
        var=pd.DataFrame({"symbol": ["Alpha", "Beta", "Rest"]}, index=["a", "b", "r"]),
    )
    adata.layers["counts"] = sparse.csr_matrix(counts)
    adata.obsm["spatial"] = xy
    adata.write_h5ad(tmp_path / "bins.h5ad")
    build_expression_cache(tmp_path / "bins.h5ad", root / "expression", layer="counts",
                           coordinates_obsm="spatial", coordinate_order="x_y",
                           feature_symbol_column="symbol")
    pd.DataFrame({"y": xy[:, 1], "x": xy[:, 0],
                  "score": np.where(xy[:, 1] >= SIDE / 2, 1.0, 0.0)}).to_parquet(
        root / "score.parquet")
    (root / "islands.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {},
         "geometry": {"type": "Polygon", "coordinates": [[[40, 40], [60, 40], [60, 60],
                                                          [40, 60], [40, 40]]]}}]}))
    config = {
        "project_id": "bins", "title": "Bins", "dataset_id": "bins", "output_path": ".",
        "coordinate_extent": [0.0, 0.0, float(SIDE), float(SIDE)],
        "rasters": [{"raster_id": "image", "path": "image.zarr"}],
        "expressions": [
            {"expression_id": "genes", "label": "Genes", "cache_path": "expression"},
            {"expression_id": "alpha", "label": "Alpha", "cache_path": "expression",
             "visible": True, "opacity": 1.0,
             "genes": [{"name": "alpha", "color": "#ff0000"}]},
        ],
        "overlays": [{"overlay_id": "score", "path": "score.parquet", "format": "parquet",
                      "coordinate_columns_yx": ["y", "x"], "value_column": "score",
                      "minimum": 0.0, "maximum": 1.0}],
        "groups": [{"group_id": "islands", "geometry_types": ["polygon"], "editable": False,
                    "reviewed_path": "islands.geojson", "color": "#0000ff"}],
        **extra,
    }
    return project_from_config(config, root)


def _pixel(picture, x: float, y: float) -> np.ndarray:
    image = np.asarray(picture.image).astype(int)
    x0, y0, x1, _ = picture.region
    scale = image.shape[1] / (x1 - x0)
    return image[int((y - y0) * scale), int((x - x0) * scale)]


def test_the_layers_in_the_configs_order_and_only_the_shown_ones(tmp_path: Path) -> None:
    project = _project(tmp_path, layer_order=["group:islands", "expression:alpha",
                                              "raster:image"])
    assert view.layer_order(project) == ["group:islands", "expression:alpha", "raster:image",
                                         "overlay:score", "expression:genes"]
    # visible: the group, the gene layer said visible, the image; overlays and gene layers
    # are hidden unless their config says otherwise
    assert view.shown(project) == ["group:islands", "expression:alpha", "raster:image"]
    assert view.shown(project, ["raster:image", "overlay:score"]) == ["raster:image",
                                                                      "overlay:score"]
    with pytest.raises(KeyError):
        view.shown(project, ["overlay:nope"])
    with pytest.raises(ValueError, match="layer_order"):
        _project(tmp_path / "other", layer_order=["raster:nope"])


def test_genes_where_counted_on_the_image_at_its_opacity(tmp_path: Path) -> None:
    project = _project(tmp_path)
    picture = view.render(project, size=256, show=["expression:alpha", "raster:image"])
    left, right = _pixel(picture, 10, 10), _pixel(picture, 50, 50)
    assert left[0] > 200 and left[1] < 80  # Alpha: red where it was counted
    assert np.abs(right - 100).max() <= 2  # not counted: the image, as it is
    assert picture.genes["expression:alpha"][0]["gene"] == "Alpha"

    # a marker set is drawn as one gene, in its colour, where any of its genes was counted
    sets = _project(tmp_path / "sets", expressions=[
        {"expression_id": "genes", "label": "Genes", "cache_path": "expression"},
        {"expression_id": "alpha", "label": "Alpha", "cache_path": "expression",
         "visible": True, "opacity": 1.0,
         "genes": [{"name": "Set", "genes": ["alpha", "nope"], "color": "#00ff00"}]}])
    drawn = view.render(sets, size=256, show=["expression:alpha", "raster:image"])
    assert drawn.genes["expression:alpha"][0]["genes"] == ["Alpha"]
    assert drawn.skipped["expression:alpha"] == "no such gene: nope"
    assert _pixel(drawn, 10, 10)[1] > 200 and _pixel(drawn, 10, 10)[0] < 80

    # a set switched off is not drawn, unless a picture asks for it by name
    off = _project(tmp_path / "off", expressions=[
        {"expression_id": "genes", "label": "Genes", "cache_path": "expression"},
        {"expression_id": "alpha", "label": "Alpha", "cache_path": "expression",
         "visible": True, "opacity": 1.0,
         "genes": [{"name": "Set", "genes": ["alpha"], "color": "#00ff00", "visible": False}]}])
    plain = view.render(off, size=256, show=["expression:alpha", "raster:image"])
    assert plain.genes["expression:alpha"] == []
    assert np.abs(_pixel(plain, 10, 10) - 100).max() <= 2
    asked = view.render(off, size=256, show=["expression:alpha", "raster:image"],
                        genes={"expression:alpha": ["set"]})
    assert _pixel(asked, 10, 10)[1] > 200
    with pytest.raises(KeyError):
        view.render(off, size=256, show=["expression:alpha"], genes={"expression:alpha": ["x"]})

    half = _project(tmp_path / "half", rasters=[{"raster_id": "image", "path": "image.zarr",
                                                 "opacity": 0.5}])
    faded = view.render(half, size=256, show=["raster:image"])
    assert abs(int(_pixel(faded, 50, 50)[0]) - 178) <= 2  # grey 100 half over white


def test_a_tables_bins_at_its_minimum_are_left_out_and_a_groups_shapes_drawn(
        tmp_path: Path) -> None:
    project = _project(tmp_path)
    picture = view.render(project, size=256, show=["overlay:score", "raster:image"])
    assert np.abs(_pixel(picture, 20, 10) - 100).max() <= 2  # score 0 = the minimum: left out
    assert np.abs(_pixel(picture, 20, 50) - 100).max() > 30  # score 1: drawn
    shapes = view.render(project, size=256, show=["group:islands", "raster:image"])
    assert _pixel(shapes, 40.1, 50)[2] > 150  # the outline, in blue
    moved = view.render(project, size=256, show=["group:islands", "raster:image"],
                        shapes={"islands": []})
    assert np.abs(_pixel(moved, 40.1, 50) - 100).max() <= 2  # the host's shapes win


def test_plot_draws_the_same_in_matplotlib_with_a_legend_of_the_genes(tmp_path: Path) -> None:
    project = _project(tmp_path)
    ax = view.plot(project, region=(0, 0, 32, 32), size=200)
    assert ax.get_xlim() == (0, 32) and ax.get_ylim() == (32, 0)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Alpha"]


def _cells_project(tmp_path: Path, **cells):
    """The 64 x 64 project with a segmentation: a 4 x 4 grid of 10 px square cells (every
    16 px, from 3), the left half of type A, the right of B."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import shapely

    from bruegel import cell_index as ci

    rows, types = [], []
    for gy in range(4):
        for gx in range(4):
            x, y = gx * 16 + 3, gy * 16 + 3
            rows.append({"cell_id": f"c{gx}{gy}",
                         "geometry": shapely.to_wkb(shapely.box(x, y, x + 10, y + 10))})
            types.append({"cell_id": f"c{gx}{gy}", "kind": "A" if gx < 2 else "B"})
    root = tmp_path / "section"
    project = _project(tmp_path)  # makes the folder
    pq.write_table(pa.Table.from_pylist(rows), str(tmp_path / "cells.parquet"))
    ci.build_cell_index(tmp_path / "cells.parquet", root / "cells", extent_xy=(SIDE, SIDE))
    pd.DataFrame(types).to_csv(root / "types.csv", index=False)
    layer = {"layer_id": "seg", "label": "Cells", "index_path": "cells", "color": "#00ff00",
             "types": [{"types_id": "kind", "path": "types.csv", "column": "kind",
                        "colors": {"A": "#ff0000"}}], **cells}
    config = json.loads(json.dumps(project.config.model_dump(mode="json")))
    config["cells"] = [layer]
    return project_from_config(config, root)


def test_cells_outlined_where_they_have_room_else_a_dot_each(tmp_path: Path) -> None:
    project = _cells_project(tmp_path)
    assert "cells:seg" in view.layer_order(project)
    near = view.render(project, region=(0, 0, 32, 32), size=320, show=["cells:seg"])
    assert tuple(_pixel(near, 3.05, 8)[:3]) == (0, 255, 0)  # its outline, in its colour
    assert tuple(_pixel(near, 8, 8)[:3]) == (255, 255, 255)  # not filled: no types colour it
    assert tuple(_pixel(near, 1, 1)[:3]) == (255, 255, 255)  # between cells: nothing
    far = view.render(project, size=24, show=["cells:seg"])  # 16 cells, 576 pixels: dots
    assert tuple(_pixel(far, 8, 8)[:3]) == (0, 255, 0)  # a dot on the centre
    assert tuple(_pixel(far, 1, 1)[:3]) == (255, 255, 255)


def test_cells_coloured_and_filled_by_the_types_the_layer_opens_with(tmp_path: Path) -> None:
    project = _cells_project(tmp_path, color_by="kind", fill_opacity=0.5)
    picture = view.render(project, size=640, show=["cells:seg"])
    a, b = _pixel(picture, 8, 8), _pixel(picture, 56, 8)
    assert a[0] > 240 and 100 < a[1] < 160  # A: its own colour (red), half filled over white
    assert tuple(_pixel(picture, 3.05, 8)[:3]) == (255, 0, 0)  # and outlined in it
    assert b[0] > 240 and 120 < b[2] < 150  # B: the palette's second colour (orange), half


def test_small_dots_are_painted_as_pixels_strongest_on_top() -> None:
    """Points of no grid (StrataMap's sites) zoomed out: a pixel block each, not an ellipse."""
    from bruegel.drawing import draw_points

    xs = np.array([10.0, 10.2, 40.0])
    ys = np.array([10.0, 10.1, 30.0])
    rgba = np.array([[255, 0, 0, 40], [0, 0, 255, 250], [0, 255, 0, 200]], np.uint8)
    picture = np.asarray(draw_points(xs, ys, rgba, region=(0, 0, 64, 64), size=(16, 16),
                                     grid=None, dot_radius=1.0))
    assert tuple(picture[2, 2]) == (0, 0, 255, 250)  # the stronger of the two on top
    assert tuple(picture[7, 10]) == (0, 255, 0, 200)
    assert int((picture[..., 3] > 0).sum()) == 8  # two blocks of 2 x 2
