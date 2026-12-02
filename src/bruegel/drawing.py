"""Drawing bins and points on a map, the same for the viewer's tiles and for a picture of a
region (``bruegel.view``): bins of a grid (Visium HD) as squares of the bin's size turned as
the grid is, a bin smaller than a pixel giving its pixel its colour, the strongest bin of a
pixel on top; points on no grid (StrataMap's native sites) as the area nearer to each than to
any other (its Voronoi cell); other points as dots. numpy and PIL only (scipy to find a grid
and the nearest site)."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np

LATTICES: OrderedDict[tuple[Any, ...], tuple[float, float] | None] = OrderedDict()
MAGMA_LUT = None
#: the sites of the expression caches drawn as Voronoi cells, by cache identity (the last two)
SITES: OrderedDict[str, Sites] = OrderedDict()
_SITES_LOCK = threading.Lock()


@dataclass(frozen=True)
class Sites:
    """Every observation of a layer on no grid (image pixels), sorted by x, and the side of
    the square of the area each has (``spread_side``): what a Voronoi cell is bounded by. A
    cell reaches at most ``side`` from its site, so a gap in the tissue stays a gap."""

    xs: np.ndarray
    ys: np.ndarray
    side: float

    def near(self, region: tuple[float, float, float, float],
             margin: float) -> tuple[np.ndarray, np.ndarray]:
        x0, y0, x1, y1 = region
        left, right = np.searchsorted(self.xs, [x0 - margin, x1 + margin])
        ys = self.ys[left:right]
        keep = (ys >= y0 - margin) & (ys < y1 + margin)
        return self.xs[left:right][keep], ys[keep]


def lattice(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float] | None:
    """(side, angle) when the points are the bins of a square grid (most have a nearest
    neighbour at one same distance), else None. The angle is the grid's turn against the
    image, in radians (the bins' sides follow it)."""
    n = len(xs)
    if n < 50:
        return None
    key = (n, float(xs[0]), float(xs[-1]), float(ys[n // 2]), float(ys[n // 3]))
    if key in LATTICES:
        LATTICES.move_to_end(key)
        return LATTICES[key]
    from scipy.spatial import cKDTree

    points = np.column_stack([np.asarray(xs, np.float64), np.asarray(ys, np.float64)])
    tree = cKDTree(points)
    sample = points[np.random.default_rng(0).choice(n, min(n, 4000), replace=False)]
    distance, index = tree.query(sample, k=2)
    nearest = distance[:, 1]
    side = float(np.median(nearest))
    result = None
    if side > 0 and float(np.mean(np.abs(nearest - side) < 0.1 * side)) > 0.8:
        vectors = points[index[:, 1]] - sample
        theta = np.arctan2(vectors[:, 1], vectors[:, 0])
        angle = float(np.arctan2(np.mean(np.sin(4 * theta)), np.mean(np.cos(4 * theta))) / 4)
        result = (side, angle)
    LATTICES[key] = result
    if len(LATTICES) > 64:
        LATTICES.popitem(last=False)
    return result


def square_corners(side: float, angle: float) -> list[tuple[float, float]]:
    """The corners of a bin around its centre, turned as the grid is (a hair larger, so
    neighbours leave no seam)."""
    half = side / 2 * 1.04
    cos, sin = math.cos(angle), math.sin(angle)
    return [(cx * cos - cy * sin, cx * sin + cy * cos)
            for cx, cy in ((-half, -half), (half, -half), (half, half), (-half, half))]


def magma_lut() -> np.ndarray:
    global MAGMA_LUT
    if MAGMA_LUT is None:
        MAGMA_LUT = np.array([magma(i / 255) for i in range(256)], dtype=np.uint8)
    return MAGMA_LUT


def magma(value: float) -> tuple[int, int, int]:
    stops = (
        (0, 0, 4),
        (59, 15, 112),
        (140, 41, 129),
        (221, 73, 104),
        (253, 159, 108),
        (252, 253, 191),
    )
    position = value * (len(stops) - 1)
    index = min(math.floor(position), len(stops) - 2)
    fraction = position - index
    return tuple(
        round(stops[index][channel] * (1 - fraction) + stops[index + 1][channel] * fraction)
        for channel in range(3)
    )


def channel_values(
    cache: Any, indices: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """(rows, values) of one gene where it was counted; of a marker set the mean of its genes
    (a gene not counted in a bin counts as 0) where any of them was."""
    rows_all, values_all = [], []
    for index in indices:
        start, end = int(cache.indptr[index]), int(cache.indptr[index + 1])
        rows_all.append(np.asarray(cache.indices[start:end], dtype=np.int64))
        values_all.append(np.asarray(cache.data[start:end], dtype=np.float64))
    if len(indices) == 1:
        return rows_all[0], values_all[0]
    rows = np.concatenate(rows_all)
    values = np.nan_to_num(np.concatenate(values_all), nan=0.0)
    unique, inverse = np.unique(rows, return_inverse=True)
    total = np.zeros(len(unique))
    np.add.at(total, inverse, values)
    return unique, total / len(indices)


def genes_layer(
    cache: Any,
    genes: list[tuple[tuple[int, ...], tuple[int, int, int], float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Several genes (or marker sets) in their colours, per bin: each one's share of the
    colour by how far its value is in its range (``low``..``high``), the bin as strong as
    its strongest; bins where none of them was counted are left out. (xs, ys, strength,
    RGBA), by x."""
    rows_all, strengths, color_all = [], [], []
    for indices, rgb, low, high in genes:
        rows, values = channel_values(cache, indices)
        keep = np.isfinite(values) & (values > low)
        t = np.clip((values[keep] - low) / (high - low), 0.0, 1.0)
        rows_all.append(rows[keep])
        strengths.append(t)
        color_all.append(np.tile(np.asarray(rgb, np.float64), (int(keep.sum()), 1)))
    rows = np.concatenate(rows_all) if rows_all else np.empty(0, np.int64)
    if not len(rows):
        empty = np.empty(0)
        return empty, empty, empty, np.empty((0, 4), np.uint8)
    t = np.concatenate(strengths)
    rgb = np.concatenate(color_all)
    unique, inverse = np.unique(rows, return_inverse=True)
    weight = np.zeros(len(unique))
    mixed = np.zeros((len(unique), 3))
    strongest = np.zeros(len(unique))
    np.add.at(weight, inverse, t)
    np.add.at(mixed, inverse, rgb * t[:, None])
    np.maximum.at(strongest, inverse, t)
    mixed /= np.maximum(weight, 1e-9)[:, None]
    # transparent at a gene's low end, solid at its high end: faint counts stay faint
    alpha = (12 + 238 * strongest).clip(0, 255)
    rgba = np.column_stack([mixed, alpha]).round().astype(np.uint8)
    coordinates = np.asarray(cache.coordinates_yx[unique], dtype=np.float64)
    order = np.argsort(coordinates[:, 1], kind="stable")
    return coordinates[order, 1], coordinates[order, 0], strongest[order], rgba[order]


def expression_lattice(cache: Any) -> tuple[float, float] | None:
    """The grid of all of an expression cache's bins (a gene's own bins may be few and far
    apart)."""
    key = ("expression", cache.identity)
    if key in LATTICES:
        return LATTICES[key]
    coordinates = np.asarray(cache.coordinates_yx[:], dtype=np.float64)
    order = np.argsort(coordinates[:, 1], kind="stable")
    found = lattice(coordinates[order, 1], coordinates[order, 0])
    LATTICES[key] = found
    return found


def spread_side(xs: np.ndarray, ys: np.ndarray) -> float | None:
    """The side of the square each point has where points are spread evenly on no grid (one
    over the square root of their density, image pixels): counted in boxes of about a hundred
    points, the median of the boxes that hold any (most are inside the area, not at its
    edge). None for fewer than 50 points."""
    n = len(xs)
    if n < 50:
        return None
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.float64)
    width = max(float(xs.max() - xs.min()), 1e-9)
    height = max(float(ys.max() - ys.min()), 1e-9)
    density = n / (width * height)  # over the points' box: at most what it is inside
    for _ in range(2):  # boxes of about a hundred points at the density found so far
        box = math.sqrt(100.0 / density)
        cx = np.floor((xs - xs.min()) / box).astype(np.int64)
        cy = np.floor((ys - ys.min()) / box).astype(np.int64)
        counts = np.bincount(cx * (int(cy.max()) + 1) + cy)
        density = float(np.median(counts[counts > 0])) / (box * box)
    return 1.0 / math.sqrt(density)


def expression_grid(cache: Any, voronoi: bool = False) -> tuple[float, float] | None:
    """How an expression cache's bins are drawn: (side, angle) of the grid they are on, else,
    when ``voronoi``, unturned squares of the area each has (``spread_side``), what a site is
    zoomed out (``expression_sites`` close up); None: dots."""
    found = expression_lattice(cache)
    if found or not voronoi:
        return found
    key = ("spread", cache.identity)
    if key not in LATTICES:
        coordinates = np.asarray(cache.coordinates_yx[:], dtype=np.float64)
        side = spread_side(coordinates[:, 1], coordinates[:, 0])
        LATTICES[key] = (side, 0.0) if side else None
    return LATTICES[key]


def expression_sites(cache: Any, voronoi: bool = False) -> Sites | None:
    """All of an expression cache's sites, when they are drawn as Voronoi cells (``voronoi``
    and on no grid): 17 million of a StrataMap sample, some 200 MB, kept for the last two."""
    if not voronoi:
        return None
    grid = expression_grid(cache, voronoi)
    if not grid or expression_lattice(cache):
        return None
    with _SITES_LOCK:
        if cache.identity in SITES:
            SITES.move_to_end(cache.identity)
            return SITES[cache.identity]
        coordinates = np.asarray(cache.coordinates_yx[:], dtype=np.float32)
        order = np.argsort(coordinates[:, 1], kind="stable")
        sites = Sites(np.ascontiguousarray(coordinates[order, 1]),
                      np.ascontiguousarray(coordinates[order, 0]), grid[0])
        del coordinates, order
        SITES[cache.identity] = sites
        while len(SITES) > 2:
            SITES.popitem(last=False)
        return sites


def voronoi_cells(pxs: np.ndarray, pys: np.ndarray, rgba: np.ndarray, sites_x: np.ndarray,
                  sites_y: np.ndarray, side: float, size: tuple[int, int],
                  grow: float = 1.0) -> np.ndarray:
    """A picture (height, width, RGBA) of the coloured points' Voronoi cells among all the
    sites (picture pixels; the coloured points are among them): each pixel takes the colour
    of the site nearest to it, when that one is coloured and at most ``side`` away.

    ``grow`` (a layer's size): below 1 each cell is inset from its edges by ``(1 - grow) *
    side / 2``, leaving even gaps between the cells; above 1 a coloured site also takes a disc around it as
    wide as ``grow * side`` (as wide as its square was), over the sites around it that are
    not coloured and beyond the tissue, the nearer coloured site where discs meet: a gene
    counted in a few sites shows as round patches, one counted everywhere as before. At 1,
    the cells."""
    from scipy.spatial import cKDTree

    width, height = size
    raster = np.zeros((height, width, 4), np.uint8)
    if not len(pxs) or not len(sites_x):
        return raster
    sites = np.column_stack([sites_x, sites_y])
    tree = cKDTree(sites)
    colours = np.zeros((len(sites_x) + 1, 4), np.uint8)  # the last: no site at all
    order = np.argsort(rgba[:, 3], kind="stable")  # the strongest of a site's last
    _, mine = tree.query(np.column_stack([pxs, pys])[order])
    colours[mine] = rgba[order]
    coloured = colours[:, 3] > 0
    gx, gy = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    pixels = np.column_stack([gx.ravel(), gy.ravel()])
    far = side * max(grow / 2, 1.0)
    distance, nearest = tree.query(pixels, distance_upper_bound=far, workers=1)
    at = np.flatnonzero(coloured[nearest] & (distance <= side))
    if grow < 1.0 and len(at):
        # inset by a margin from every edge, as tiles with grout between them (shrunk
        # toward its site, a cell whose site is near its edge became a wedge): the distance
        # to the edge with a neighbour t is (|p - t|² - |p - s|²) / (2 |s - t|)
        margin = (1.0 - grow) * side / 2
        d, i = tree.query(pixels[at], k=min(7, len(sites)), workers=1)
        own = sites[i[:, 0]]
        edge = np.full(len(at), side - d[:, 0])  # the reach, around the tissue
        for j in range(1, d.shape[1]):
            other = np.where(i[:, j, None] < len(sites), sites[np.minimum(i[:, j], len(sites) - 1)],
                             np.inf)
            apart = np.hypot(*(other - own).T)
            with np.errstate(invalid="ignore"):
                edge = np.minimum(edge, (d[:, j] ** 2 - d[:, 0] ** 2) / (2 * apart))
        at = at[edge >= margin]
    flat = np.zeros((len(pixels), 4), np.uint8)
    flat[at] = colours[nearest[at]]
    if grow > 1.0:
        # the pixels of sites not coloured (or beyond the tissue): the nearest coloured
        # site's, within its disc
        ids = np.unique(mine)
        rest = np.flatnonzero(flat[:, 3] == 0)
        if len(rest):
            d_c, i_c = cKDTree(sites[ids]).query(pixels[rest], distance_upper_bound=far,
                                                 workers=1)
            take = d_c <= grow * side / 2
            flat[rest[take]] = colours[ids[i_c[take]]]
    return flat.reshape(height, width, 4)


def hex_rgb(value: str) -> tuple[int, int, int]:
    """'#rrggbb' or 'rrggbb' as (r, g, b); ValueError when it is no colour."""
    value = value.strip().lstrip("#")
    if len(value) != 6 or any(c not in "0123456789abcdefABCDEF" for c in value):
        raise ValueError(f"{value!r} is no colour (rrggbb)")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def values_rgba(values: np.ndarray, value_range: tuple[float, float],
                alpha: int = 185) -> np.ndarray:
    """A table's values in magma, from the low to the high end of the range."""
    low, high = value_range
    fractions = np.clip((values - low) / (high - low if high > low else 1.0), 0.0, 1.0)
    return np.column_stack([
        magma_lut()[np.round(fractions * 255).astype(np.int64)],
        np.full(len(values), alpha, np.uint8),
    ]).astype(np.uint8)


def draw_points(
    xs: np.ndarray,
    ys: np.ndarray,
    rgba: np.ndarray,
    *,
    region: tuple[float, float, float, float],
    size: tuple[int, int],
    grid: tuple[float, float] | None,
    dots: bool = True,
    dot_radius: float = 4.0,
    sites: Sites | None = None,
) -> Any:
    """Points (image pixels) in their colours on a transparent picture of ``size`` (width,
    height) showing ``region`` (x0, y0, x1, y1). ``grid`` (side, angle): the points are bins
    of it, drawn as its squares; else dots of ``dot_radius`` picture pixels, only when
    ``dots``. ``sites``: all the points of a layer on no grid (``grid`` the squares of their
    area): close up, each point is drawn as its Voronoi cell among them, as far as ``grid``'s
    side from it. ``xs`` sorted. Where bins share a pixel, the most opaque is seen."""
    from PIL import Image, ImageDraw

    width, height = size
    x0, y0, x1, y1 = region
    scale = (x1 - x0) / width  # image pixels per picture pixel
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if not (grid or dots) or not len(xs):
        return canvas
    radius = dot_radius
    margin = max(radius * scale, grid[0] if grid else 0.0)
    left, right = np.searchsorted(xs, [x0 - margin, x1 + margin])
    selected = (
        np.flatnonzero((ys[left:right] >= y0 - margin) & (ys[left:right] < y1 + margin))
        + left
    )
    rgba = np.asarray(rgba[selected], dtype=np.uint8)
    pxs = (xs[selected] - x0) / scale
    pys = (ys[selected] - y0) / scale
    side = grid[0] / scale if grid else 0.0
    # dots of a pixel or two (many points zoomed out: StrataMap's native sites, a million in
    # a tile) are painted as pixels, as small bins are: an ellipse each takes seconds
    small_dots = not grid and radius <= 1.5
    if (grid and side < 2.5) or small_dots:
        # smaller than a few pixels: each bin fills its pixel(s), strongest on top. The
        # block is the bin's size rounded up: rounded down or to nearest, bins 1.4 px
        # apart painted 1 px each and left lines of empty pixels between them
        if small_dots:
            side = 2 * radius
        k = max(1, math.ceil(side))
        order = np.argsort(rgba[:, 3], kind="stable")
        ix = np.floor(pxs - side / 2).astype(np.int64)[order]
        iy = np.floor(pys - side / 2).astype(np.int64)[order]
        painted = rgba[order]
        raster = np.zeros((height, width, 4), np.uint8)
        for dy in range(k):
            for dx in range(k):
                cx, cy = ix + dx, iy + dy
                inside = (cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)
                raster[cy[inside], cx[inside]] = painted[inside]
        return Image.fromarray(raster, "RGBA")
    if grid and sites is not None:
        # the cells' edges lie halfway to the neighbours: every site near the tile, coloured
        # or not, bounds them. ``grid``'s side is the sites' times the layer's size: that
        # shrinks or grows the cells (``voronoi_cells``)
        near_x, near_y = sites.near(region, max(grid[0], sites.side) * 1.5)
        raster = voronoi_cells(pxs, pys, rgba, (near_x - x0) / scale, (near_y - y0) / scale,
                               sites.side / scale, size, grow=grid[0] / sites.side)
        return Image.fromarray(raster, "RGBA")
    draw = ImageDraw.Draw(canvas, "RGBA")
    order = np.argsort(rgba[:, 3], kind="stable")  # the strongest drawn last, on top
    fills = [tuple(int(v) for v in color) for color in rgba[order]]
    pxs, pys = pxs[order], pys[order]
    if grid:
        corners = square_corners(side, grid[1])
        for px, py, fill in zip(pxs, pys, fills, strict=True):
            draw.polygon([(px + cx, py + cy) for cx, cy in corners], fill=fill)
    else:
        for px, py, fill in zip(pxs, pys, fills, strict=True):
            draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=fill)
    return canvas
