"""A picture of a region of a project, its layers drawn as the viewer draws them
(``bruegel.drawing``): for a host's pictures of a section in a text (ALN), and in matplotlib
for a script (``plot``), so a figure, a view and the viewer show the same thing.

Layers are named by key, as the viewer's layer list has them: ``raster:<id>``,
``expression:<id>``, ``overlay:<id>``, ``group:<id>``, ``transcripts:<id>``, ``cells:<id>``. Their order is the project's
``layer_order`` (top first), else the viewer's default (overlays, groups, gene expression,
images); those drawn are the visible ones unless ``show`` names others. Each is drawn with
its config's opacity over a white backdrop:

- an image: the coarsest pyramid level that still has the picture's pixels;
- gene expression: the genes its config starts it with, each in its colour, faint at its
  low end and solid at its high end, the first gene on top; a bin without the gene is not
  drawn;
- a table's values (a numeric overlay) in magma over its range (``minimum``/``maximum``,
  else its 2nd to 98th percentile); when the config says its ``minimum``, a bin at or below
  it is not drawn (as in the viewer). Categorical
  and transcript overlays are not drawn here yet (``Picture.skipped``);
- a group's shapes (``shapes`` given, else its reviewed file, else its first file):
  outlined in its colour, filled lightly;
- a segmentation's cells: their outlines where the picture gives a cell room for one
  (``CELL_ROOM`` pixels), else a dot each, as the viewer zoomed out; in the layer's colour,
  or by the types it opens coloured by (``color_by``), filled as the viewer fills them.

numpy, PIL, zarr and pyarrow only; matplotlib for ``plot``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import drawing
from .annotation_projects import AnnotationProject, ResolvedExpression, ResolvedOverlay
from .expression_cache import ExpressionCache, read_expression_cache

GROUP_COLOR = "#f2c744"
WHITE = (255, 255, 255, 255)
#: cell types' colours in turn, and a cell of no type: the viewer's (CellsControl.tsx)
TYPE_COLORS = (
    "#4e79ff", "#ff7f0e", "#2ca02c", "#e5484d", "#a970ff", "#8c564b", "#ff6ad5", "#9ca3af",
    "#d8d824", "#17becf", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2",
    "#dbdb8d", "#9edae5", "#1f9e89", "#b5651d",
)
NO_TYPE_COLOR = "#6b7280"
#: the picture's pixels a cell needs (on average, in the region) for its outline to be
#: drawn; with less, a dot each
CELL_ROOM = 150


@dataclass
class Picture:
    """What ``render`` drew: the image (RGB), the region (image pixels) and the layers drawn,
    top first, with the genes of each gene layer (for a legend)."""

    image: Any
    region: tuple[float, float, float, float]
    drawn: list[str]
    genes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)


def layer_order(project: AnnotationProject) -> list[str]:
    """Every layer of the project, top first: its config's ``layer_order``, the rest where
    the viewer puts them by default."""
    groups = sorted(project.groups, key=lambda g: 0 if g.config.editable else 1)
    default = [
        *(f"overlay:{o.config.overlay_id}" for o in project.overlays),
        *(f"group:{g.config.group_id}" for g in groups),
        *(f"transcripts:{t.config.layer_id}" for t in getattr(project, "transcripts", ())),
        *(f"cells:{c.config.layer_id}" for c in getattr(project, "cells", ())),
        *(f"expression:{e.config.expression_id}" for e in project.expressions),
        *(f"raster:{r.config.raster_id}" for r in project.rasters),
    ]
    given = list(getattr(project.config, "layer_order", None) or [])
    return [*given, *(k for k in default if k not in given)]


def _config(project: AnnotationProject, key: str) -> Any:
    kind, _, ident = key.partition(":")
    found = {"raster": project.raster, "overlay": project.overlay,
             "expression": project.expression, "group": project.group,
             "transcripts": project.transcript_layer, "cells": project.cell_layer}.get(kind)
    if found is None:
        raise KeyError(key)
    return found(ident)


def shown(project: AnnotationProject, show: list[str] | None = None) -> list[str]:
    """The layers drawn, top first: ``show`` (keys) in the project's order, else the visible
    ones. A key the project does not have is a ``KeyError``."""
    order = layer_order(project)
    if show is None:
        return [k for k in order if _config(project, k).config.visible]
    unknown = [k for k in show if k not in order]
    if unknown:
        raise KeyError(", ".join(unknown))
    return [k for k in order if k in show]


_CACHES: dict[tuple[str, str], ExpressionCache] = {}


def expression_cache(expression: ResolvedExpression) -> ExpressionCache:
    """An expression layer's cache, read once while it stays the same."""
    import hashlib

    from . import _stores as stores

    data = stores.member(expression.cache_path, ".complete.json")
    if data is None:
        raise FileNotFoundError(expression.cache_path / ".complete.json")

    key = (str(expression.cache_path), hashlib.sha256(data).hexdigest())
    if key not in _CACHES:
        if len(_CACHES) > 8:
            _CACHES.pop(next(iter(_CACHES)))
        _CACHES[key] = read_expression_cache(expression.cache_path, data)
    return _CACHES[key]


def start_genes(expression: ResolvedExpression) -> tuple[list[dict[str, Any]], list[str]]:
    """The genes a gene layer's config starts it with, as drawn: name, index (``indices``: a
    marker set's genes, drawn as their mean), colour, range (by default 0 to the gene's or
    set's 99th percentile where counted); and the names not found."""
    cache = expression_cache(expression)
    found, missing = [], []
    for gene in expression.config.genes:
        if gene.genes:
            indices = []
            for name in gene.genes:
                index = cache.find(name)
                if index is None:
                    missing.append(name)
                elif index not in indices:
                    indices.append(index)
            if not indices:
                continue
            low = 0.0 if gene.minimum is None else gene.minimum
            high = _set_top(cache, tuple(indices)) if gene.maximum is None else gene.maximum
            found.append({"gene": gene.name, "index": indices[0], "indices": tuple(indices),
                          "genes": [cache.name(i) for i in indices],
                          "color": gene.color.lower(), "minimum": low,
                          "maximum": max(high, low + 1e-6), "size": gene.size or 1.0,
                          "visible": gene.visible})
            continue
        index = cache.find(gene.name)
        if index is None:
            missing.append(gene.name)
            continue
        low = 0.0 if gene.minimum is None else gene.minimum
        high = float(cache.positive_q99[index]) if gene.maximum is None else gene.maximum
        found.append({"gene": cache.name(index), "index": index, "indices": (index,),
                      "color": gene.color.lower(), "minimum": low,
                      "maximum": max(high, low + 1e-6), "size": gene.size or 1.0,
                      "visible": gene.visible})
    return found, missing


def _set_top(cache: ExpressionCache, indices: tuple[int, ...]) -> float:
    """A marker set's default top: the 99th percentile of its values where counted."""
    _, values = drawing.channel_values(cache, indices)
    positive = values[np.isfinite(values) & (values > 0)]
    top = float(np.percentile(positive, 99)) if len(positive) else 1.0
    return top if top > 0 else 1.0


def overlay_values(overlay: ResolvedOverlay, filters: tuple = ()
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """A numeric overlay's points (sorted by x), values and range: its ``minimum`` and
    ``maximum``, else the 2nd and 98th percentile. ``ValueError`` when it cannot be read."""
    config = overlay.config
    if config.format == "parquet":
        import pyarrow.parquet as pq

        assert config.coordinate_columns_yx is not None and config.value_column is not None
        y_column, x_column = config.coordinate_columns_yx
        table = pq.read_table(overlay.path, columns=[y_column, x_column, config.value_column],
                              filters=list(filters) or None)
        ys = table[y_column].to_numpy(zero_copy_only=False)
        xs = table[x_column].to_numpy(zero_copy_only=False)
        values = table[config.value_column].to_numpy(zero_copy_only=False)
    else:
        assert config.coordinates_key is not None and config.values_key is not None
        with np.load(overlay.path, allow_pickle=False) as cache:
            coordinates = np.asarray(cache[config.coordinates_key], dtype=np.float64)
            if coordinates.ndim != 2 or coordinates.shape[1] != 2:
                raise ValueError("NPZ overlay coordinates must have shape (n, 2) in y, x order.")
            ys, xs = coordinates[:, 0], coordinates[:, 1]
            values = np.asarray(cache[config.values_key])
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if config.coordinate_transform_xy is not None:
        x_scale, y_scale, x_offset, y_offset = config.coordinate_transform_xy
        xs = xs * x_scale + x_offset
        ys = ys * y_scale + y_offset
    values = np.asarray(values, dtype=np.float64)
    if xs.shape != ys.shape or xs.shape != values.shape or xs.ndim != 1:
        raise ValueError("Overlay coordinate and value lengths differ.")
    finite = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(values)
    xs, ys, values = xs[finite], ys[finite], values[finite]
    order = np.argsort(xs, kind="stable")
    xs, ys, values = xs[order], ys[order], values[order]
    if len(values):
        low, high = (float(v) for v in np.quantile(values, [0.02, 0.98]))
    else:
        low, high = 0.0, 1.0
    low = config.minimum if config.minimum is not None else low
    high = config.maximum if config.maximum is not None else high
    if high <= low:
        if config.maximum is not None and config.minimum is None:
            low = high - 1.0
        else:
            high = low + 1.0
    return xs, ys, values, (low, high)


def _with_opacity(layer: Any, opacity: float) -> Any:
    if opacity >= 1:
        return layer
    from PIL import Image

    rgba = np.asarray(layer).copy()
    rgba[..., 3] = (rgba[..., 3].astype(np.float64) * opacity).round().astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def _raster(project: AnnotationProject, raster_id: str, region, size,
            channels: list[dict[str, Any]] | None = None) -> Any:
    """The image of a region. A fluorescence raster (its config's ``channel_display``): its
    channels added up in their colours over their ranges, ``channels`` (``index``, ``color``,
    ``vmin``, ``vmax``, ``visible``) instead of its config's when given."""
    from PIL import Image

    from . import _stores as stores
    from . import raster_channels

    raster = project.raster(raster_id)
    root = stores.open_read(raster.path)
    ms = root.attrs.get("multiscales") or (root.attrs.get("ome") or {}).get("multiscales")
    paths = [d["path"] for d in ms[0]["datasets"]]
    full = root[paths[0]].shape
    x0, y0, x1, y1 = region
    width, height = size
    chosen, factor = paths[0], 1.0
    for path in paths:
        f = full[-1] / root[path].shape[-1]
        if (x1 - x0) / f >= width and (y1 - y0) / f >= height:
            chosen, factor = path, f
    arr = root[chosen]
    sl = np.asarray(arr[..., max(0, int(y0 // factor)):int(np.ceil(y1 / factor)),
                        max(0, int(x0 // factor)):int(np.ceil(x1 / factor))])
    if sl.ndim == 2:
        sl = sl[None]
    if raster.config.channel_display:  # its channels in their colours, added up on black
        display = raster_channels.shown(
            channels if channels is not None
            else raster_channels.defaults(raster.path, raster.config.channel_display))
        rgb = (raster_channels.composite(sl[[d[0] for d in display]], display) if display
               else np.zeros((*sl.shape[1:], 3), dtype=np.uint8))
        image = Image.fromarray(rgb, "RGB")
    else:
        channels = raster.config.channels or list(range(min(3, sl.shape[0])))
        sl = sl[channels]
        if sl.dtype != np.uint8:  # a measured image: each channel up to its 99.5th percentile
            top = np.percentile(sl, 99.5, axis=(1, 2), keepdims=True)
            sl = np.clip(sl / np.maximum(top, 1e-9) * 255, 0, 255).astype(np.uint8)
        rgb = np.repeat(sl, 3, axis=0) if sl.shape[0] == 1 else sl
        if rgb.shape[0] == 2:
            rgb = np.concatenate([rgb, np.zeros_like(rgb[:1])])
        image = Image.fromarray(np.moveaxis(rgb[:3], 0, -1), "RGB")
    # the slice may stop at the image's edge: placed where it belongs in the region
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    scale = width / (x1 - x0)
    left = (max(0, int(x0 // factor)) * factor - x0) * scale
    top = (max(0, int(y0 // factor)) * factor - y0) * scale
    w = max(1, round(image.width * factor * scale))
    h = max(1, round(image.height * factor * scale))
    canvas.paste(image.resize((w, h), Image.LANCZOS).convert("RGBA"), (round(left), round(top)))
    return canvas


def _genes(project: AnnotationProject, expression_id: str, region, size,
           genes: list[dict[str, Any]]) -> Any:
    from PIL import Image

    expression = project.expression(expression_id)
    cache = expression_cache(expression)
    grid = drawing.expression_grid(cache, expression.config.voronoi)
    sites = drawing.expression_sites(cache, expression.config.voronoi)
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    for g in reversed(genes):  # the last at the bottom, the first on top
        xs, ys, _strength, rgba = drawing.genes_layer(
            cache, [(tuple(g.get("indices") or (g["index"],)), drawing.hex_rgb(g["color"]),
                     g["minimum"], g["maximum"])])
        scale = float(g.get("size") or 1.0)  # its squares, times a bin's (as the tiles)
        layer = drawing.draw_points(xs, ys, rgba, region=region, size=size,
                                    grid=(grid[0] * scale, grid[1]) if grid else None,
                                    sites=sites)
        canvas = Image.alpha_composite(canvas, layer)
    return canvas


def _values(project: AnnotationProject, overlay_id: str, region, size) -> Any:
    overlay = project.overlay(overlay_id)
    xs, ys, values, (low, high) = overlay_values(overlay)
    floor = overlay.config.minimum
    keep = values > floor if floor is not None else np.ones(len(values), bool)
    rgba = drawing.values_rgba(values[keep], (low, high))
    grid = drawing.lattice(xs, ys)
    return drawing.draw_points(xs[keep], ys[keep], rgba, region=region, size=size, grid=grid,
                               dot_radius=3.0)


def _features(project: AnnotationProject, group_id: str) -> list[dict[str, Any]]:
    group = project.group(group_id)
    for path in (group.reviewed_path, group.generated_initial_path, group.export_path):
        if path is not None and Path(path).is_file():
            return json.loads(Path(path).read_text()).get("features") or []
    return []


def _rings(geometry: dict[str, Any]) -> list[list[list[float]]]:
    kind, coordinates = geometry.get("type"), geometry.get("coordinates")
    if kind == "Polygon":
        return list(coordinates or [])[:1]
    if kind == "MultiPolygon":
        return [polygon[0] for polygon in coordinates or [] if polygon]
    if kind == "Point":
        return [[coordinates]]
    if kind == "LineString":
        return [coordinates]
    return []


def _shapes(project: AnnotationProject, group_id: str, region, size,
            features: list[dict[str, Any]]) -> Any:
    from PIL import Image, ImageDraw

    config = project.group(group_id).config
    color = drawing.hex_rgb(config.color or GROUP_COLOR)
    fill = round(255 * (config.opacity if config.opacity is not None else 0.16))
    x0, y0, x1, _ = region
    scale = size[0] / (x1 - x0)
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    pen = ImageDraw.Draw(canvas)
    width = max(2, size[0] // 500)
    for feature in features:
        geometry = feature.get("geometry") or {}
        for ring in _rings(geometry):
            pts = [((p[0] - x0) * scale, (p[1] - y0) * scale) for p in ring]
            if geometry.get("type") == "LineString" and len(pts) >= 2:
                pen.line(pts, fill=(*color, 255), width=width)
            elif len(pts) >= 3:
                pen.polygon(pts, fill=(*color, fill), outline=(*color, 255), width=width)
            elif pts:
                px, py = pts[0]
                pen.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(*color, 255))
    return canvas


def render(
    project: AnnotationProject,
    region: tuple[float, float, float, float] | None = None,
    *,
    size: int = 1400,
    show: list[str] | None = None,
    shapes: dict[str, list[dict[str, Any]]] | None = None,
    puncta: dict[str, list[dict[str, Any]]] | None = None,
    genes: dict[str, list[str]] | None = None,
) -> Picture:
    """A region (x0, y0, x1, y1 in image pixels; default: the whole project) with its shown
    layers, ``size`` pixels on its longer side. ``shapes``: a group's features to draw
    instead of its file's (a host's saved version). ``puncta``: a puncta layer's genes
    ({name, color, size}) instead of its config's. ``genes``: of a gene layer (its key), the
    genes or marker sets to draw by name, whether its config starts them on or off (else the
    ones it starts on)."""
    from PIL import Image

    if region is None:
        region = tuple(float(v) for v in project.config.coordinate_extent)
    x0, y0, x1, y1 = region
    if not (x1 > x0 and y1 > y0):
        raise ValueError("a region is x0, y0, x1, y1 with x1 > x0 and y1 > y0")
    scale = size / max(x1 - x0, y1 - y0)
    out = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
    region = (x0, y0, x0 + out[0] / scale, y0 + out[1] / scale)  # whole picture pixels
    keys = shown(project, show)
    picture = Picture(image=None, region=region, drawn=keys)
    canvas = Image.new("RGBA", out, WHITE)
    for key in reversed(keys):  # the bottom first
        kind, _, ident = key.partition(":")
        config = _config(project, key).config
        opacity = config.opacity if config.opacity is not None else 1.0
        if kind == "raster":
            layer = _raster(project, ident, region, out)
        elif kind == "expression":
            started, missing = start_genes(project.expression(ident))
            asked = (genes or {}).get(key)
            if asked is not None:
                names = {n.casefold() for n in asked}
                if unknown := names - {g["gene"].casefold() for g in started}:
                    raise KeyError(f"{key}: no gene or set {', '.join(sorted(unknown))}")
                drawn = [g for g in started if g["gene"].casefold() in names]
            else:
                drawn = [g for g in started if g.get("visible", True)]
            picture.genes[key] = drawn
            if missing:
                picture.skipped[key] = f"no such gene: {', '.join(missing)}"
            if not drawn:
                continue
            layer = _genes(project, ident, region, out, drawn)
        elif kind == "transcripts":
            genes, missing = _puncta_genes(project, ident, (puncta or {}).get(ident))
            picture.genes[key] = [{"gene": g["name"], "color": g["color"]} for g in genes]
            if missing:
                picture.skipped[key] = f"no such gene: {', '.join(missing)}"
            if not genes:
                continue
            layer = _puncta(project, ident, region, out, genes)
        elif kind == "cells":
            layer = _cells(project, ident, region, out)
        elif kind == "overlay":
            if config.category_column is not None or config.semantic_type is not None:
                picture.skipped[key] = "categorical and transcript overlays are not drawn here"
                continue
            layer = _values(project, ident, region, out)
        else:
            features = (shapes or {}).get(ident)
            layer = _shapes(project, ident, region, out,
                            features if features is not None else _features(project, ident))
            opacity = 1.0  # a group's opacity is its fill's
        canvas = Image.alpha_composite(canvas, _with_opacity(layer, opacity))
    picture.image = canvas.convert("RGB")
    return picture


def _puncta_genes(project: AnnotationProject, layer_id: str,
                  given: list[dict[str, Any]] | None) -> tuple[list[dict[str, Any]], list[str]]:
    """The genes a puncta layer draws: ``given`` ({name, color, size}), else its config's;
    and the names it has no gene of."""
    from .transcript_index import open_index

    layer = project.transcript_layer(layer_id)
    index = open_index(layer.index_path)
    wanted = given if given is not None else [
        {"name": g.name, "color": g.color, "size": g.size} for g in layer.config.genes]
    found, missing = [], []
    for g in wanted:
        i = index.find(str(g["name"]))
        if i is None:
            missing.append(str(g["name"]))
        else:
            found.append({"index": i, "name": index.names[i], "color": g["color"],
                          "size": float(g.get("size") or 3.0)})
    return found, missing


def _puncta(project: AnnotationProject, layer_id: str, region, size,
            genes: list[dict[str, Any]]) -> Any:
    """Transcripts as the viewer draws them: each a round dot of its gene's colour and size
    (pixels of the picture), the first gene on top; from the level whose tiles are about as
    fine as the picture (zoomed out, sampled per gene as the viewer's)."""
    import math

    from PIL import Image, ImageDraw

    from .transcript_index import open_index

    index = open_index(project.transcript_layer(layer_id).index_path)
    x0, y0, x1, y1 = region
    width, height = size
    resolution = (x1 - x0) / width
    level = max(0, min(index.levels - 1, int(math.floor(math.log2(max(resolution, 1.0))))))
    tile = index.about["tile"] * 2 ** level
    tiles = [(tx, ty)
             for ty in range(max(0, int(y0 // tile)), int(y1 // tile) + 1)
             for tx in range(max(0, int(x0 // tile)), int(x1 // tile) + 1)]
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    scale = width / (x1 - x0)
    for g in reversed(genes):  # the first on top
        r = max(0.5, g["size"] / 2)
        color = tuple(int(g["color"][i:i + 2], 16) for i in (1, 3, 5)) + (255,)
        for tx, ty in tiles:
            points = index.tile(level, tx, ty, [g["index"]])
            px = (points.x - x0) * scale
            py = (points.y - y0) * scale
            keep = (px >= -r) & (px <= width + r) & (py >= -r) & (py <= height + r)
            for cx, cy in zip(px[keep].tolist(), py[keep].tolist(), strict=True):
                draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)
    return image


def _cell_colors(project: AnnotationProject, layer_id: str, index: Any
                 ) -> tuple[np.ndarray, bool]:
    """Each cell's colour (RGB, by its number) and whether its types give it: by the types
    the layer opens coloured by, else all in the layer's colour."""
    from .cell_index import NO_TYPE, cell_types_of

    layer = project.cell_layer(layer_id)
    config = layer.config
    by = next((t for t in config.types if t.types_id == config.color_by), None)
    if by is None or by.types_id not in layer.types:
        return np.tile(np.array(drawing.hex_rgb(config.color), np.uint8), (index.count, 1)), False
    types = cell_types_of(layer.types[by.types_id], index, column=by.column,
                          id_column=by.id_column)
    table = np.array([drawing.hex_rgb(by.colors.get(name) or TYPE_COLORS[i % len(TYPE_COLORS)])
                      for i, name in enumerate(types.categories)]
                     + [drawing.hex_rgb(NO_TYPE_COLOR)], np.uint8)
    codes = np.where(types.codes == NO_TYPE, len(types.categories), types.codes)
    return table[codes], True


def _cells(project: AnnotationProject, layer_id: str, region, size) -> Any:
    """A segmentation's cells in the region: outlines where a cell has ``CELL_ROOM`` picture
    pixels (outlined in its colour, filled by ``fill_opacity`` when its type colours it),
    else a dot each."""
    import shapely
    from PIL import Image, ImageDraw

    from .cell_index import open_cell_index

    layer = project.cell_layer(layer_id)
    index = open_cell_index(layer.index_path)
    x0, y0, x1, y1 = region
    width, height = size
    scale = width / (x1 - x0)  # picture pixels per image pixel
    reach = float(index.about.get("reach") or 0.0)  # an outline beyond its centre, at most
    numbers = np.flatnonzero((index.cx >= x0 - reach) & (index.cx < x1 + reach)
                             & (index.cy >= y0 - reach) & (index.cy < y1 + reach))
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if not len(numbers):
        return image
    colors, typed = _cell_colors(project, layer_id, index)
    colors = colors[numbers]
    draw = ImageDraw.Draw(image, "RGBA")
    if len(numbers) * CELL_ROOM > width * height:  # too small for outlines: a dot each
        r = max(0.6, min(2.0, (width * height / len(numbers)) ** 0.5 / 4))
        px = (index.cx[numbers] - x0) * scale
        py = (index.cy[numbers] - y0) * scale
        for cx, cy, c in zip(px.tolist(), py.tolist(), colors.tolist(), strict=True):
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*c, 255))
        return image
    fill = round(255 * float(layer.config.fill_opacity)) if typed else 0
    line = max(1, round(width / 900))
    wkb = index._outlines()[numbers]
    polys, of_cell = shapely.get_parts(shapely.from_wkb(wkb), return_index=True)
    for poly, n in zip(polys, of_cell.tolist(), strict=True):
        c = tuple(int(v) for v in colors[n])
        ring = shapely.get_coordinates(shapely.get_exterior_ring(poly))
        pts = [((x - x0) * scale, (y - y0) * scale) for x, y in ring.tolist()]
        if len(pts) >= 3:
            draw.polygon(pts, fill=(*c, fill), outline=(*c, 255), width=line)
    return image


def plot(
    project: AnnotationProject,
    ax: Any = None,
    region: tuple[float, float, float, float] | None = None,
    *,
    size: int = 1400,
    show: list[str] | None = None,
    shapes: dict[str, list[dict[str, Any]]] | None = None,
    legend: bool = True,
    puncta: dict[str, list[dict[str, Any]]] | None = None,
    genes: dict[str, list[str]] | None = None,
) -> Any:
    """``render`` in matplotlib: the picture on ``ax`` (a new figure when None) with its
    axes in image pixels, and a legend of the genes drawn. Returns the axes."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    picture = render(project, region, size=size, show=show, shapes=shapes, puncta=puncta)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7 * picture.image.height / picture.image.width))
    x0, y0, x1, y1 = picture.region
    ax.imshow(np.asarray(picture.image), extent=(x0, x1, y1, y0), interpolation="nearest")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    if legend:
        handles = [Patch(color=g["color"], label=g["gene"])
                   for genes in picture.genes.values() for g in genes]
        if handles:
            ax.legend(handles=handles, loc="upper right", fontsize="small", frameon=True)
    return ax
