"""Cells as outlines: a segmentation's cells, read a map tile at a time (as ``transcript_index``
reads transcripts).

A segmentation is a table of cells, each with its outline: GeoParquet (WKB in its primary
column, ``geometry``) or a parquet with WKB in another column (``geometry_wkb``), as MERSCOPE
(``cell_boundaries.parquet``: an outline a plane, ``ZIndex``), SpatialData's shapes and
instantomics' whole-section runs write them. The index keeps every cell as itself:

- its outline in project pixels (the section's transform applied), checked and, where invalid,
  repaired (``make_valid``, its polygons kept); a cell of several parts stays one cell;
- its centre (``centres.npy``) and its id as the file has it (``ids.parquet``); the cells are
  numbered 0..n-1 in the order of the index, sorted by the tile (``TILE`` pixels) of their
  centre, so a tile's cells are near each other in ``cells.parquet`` (small row groups, each
  with the range of its centres: a tile reads only its own);
- a tile sends the cells whose centre is in it, so each cell comes once (the browser asks for
  the tiles around the view too): their outlines where the densest tile of that level holds at
  most ``OUTLINE_CAP`` cells, else each cell as a dot at its centre, the same in every tile of
  a level.

Cell types are tables of their own (``read_cell_types``): a cell's id and its type, matched to
the index's cells by id, so several can colour one segmentation.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = 1
#: a tile at full resolution, in project pixels (as the rasters' and transcripts' tiles)
TILE = 512
#: a level shows outlines when its densest tile holds at most this many cells; else dots
OUTLINE_CAP = 2000
#: rows of cells.parquet a row group: a tile reads few of them
ROW_GROUP = 2048
#: where a table keeps its cells' ids, outlines and planes, when it does not say
ID_COLUMNS = ("cell_id", "EntityID", "cell_ID", "cell", "instance_id", "id")
GEOMETRY_COLUMNS = ("geometry", "geometry_wkb", "Geometry")
PLANE_COLUMNS = ("ZIndex", "z_index")
#: a cell without a type (``CellTypes.codes``)
NO_TYPE = 65535
#: pyarrow from several threads at once crashes the process (pyarrow 25: reading a dataset,
#: even building its filter; zoomed out over 399,120 cells, 2026-11-28): every read of a
#: table here holds this. A tile's read takes milliseconds.
ARROW = threading.RLock()


def build_cell_index(
    source: str | Path,
    destination: str | Path,
    *,
    geometry: str | None = None,
    cell: str | None = None,
    plane: int | None = None,
    transform_xy: tuple[float, float, float, float] | list[float] = (1.0, 1.0, 0.0, 0.0),
    extent_xy: tuple[float, float] | list[float] | None = None,
) -> dict[str, Any]:
    """Build the index of a segmentation (a parquet file of outlines as WKB) at
    ``destination`` (a folder, written beside it and renamed when complete). ``geometry``,
    ``cell``: its columns (else found: the GeoParquet's primary column or one of
    ``GEOMETRY_COLUMNS``; one of ``ID_COLUMNS`` or the row's number); ``plane``: of a table
    with an outline a plane (``ZIndex``), which (else the middle one); ``transform_xy``
    (scale x, scale y, offset x, offset y) takes its coordinates to project pixels. What it
    holds."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import shapely

    started = time.time()
    destination = Path(destination)
    staging = destination.with_name(destination.name + ".part")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)

    pf = pq.ParquetFile(str(source))
    names = pf.schema_arrow.names
    geo = (pf.schema_arrow.metadata or {}).get(b"geo")
    primary = json.loads(geo).get("primary_column") if geo else None
    gcol = geometry or (primary if primary in names else None) or next(
        (c for c in GEOMETRY_COLUMNS if c in names), None)
    if gcol is None or gcol not in names:
        raise ValueError(f"{Path(source).name}: no column of outlines (WKB): it has "
                         f"{', '.join(names)}")
    if cell is not None and cell not in names:
        raise ValueError(f"{Path(source).name}: no column {cell!r}: it has {', '.join(names)}")
    ccol = cell or next((c for c in ID_COLUMNS if c in names), None)
    zcol = next((c for c in PLANE_COLUMNS if c in names), None)
    table = pq.read_table(str(source), columns=[c for c in (gcol, ccol, zcol) if c])
    planes = chosen = None
    if zcol:
        z = table[zcol].to_numpy(zero_copy_only=False)
        planes = sorted(int(v) for v in np.unique(z))
        chosen = int(plane) if plane is not None else planes[len(planes) // 2]
        if chosen not in planes:
            raise ValueError(f"{Path(source).name}: no plane {chosen} (it has {planes})")
        table = table.filter(pa.compute.equal(table[zcol], chosen))
    try:
        geoms = shapely.from_wkb(table[gcol].to_numpy(zero_copy_only=False), on_invalid="ignore")
    except (TypeError, shapely.errors.GEOSException) as error:
        raise ValueError(f"{Path(source).name}: {gcol} holds no outlines as WKB") from error
    ids = (table[ccol].cast(pa.string()).to_numpy(zero_copy_only=False) if ccol
           else np.arange(len(geoms)).astype(str))
    if len(ids) and len(set(ids.tolist())) != len(ids):
        raise ValueError(f"{Path(source).name}: a cell id ({ccol}) occurs twice"
                         + (f" in plane {chosen}" if zcol else ""))

    sx, sy, ox, oy = (float(v) for v in transform_xy)
    readable = ~shapely.is_missing(geoms)
    geoms, ids = geoms[readable], ids[readable]
    geoms = shapely.transform(geoms, lambda c: c * [sx, sy] + [ox, oy])
    invalid = ~shapely.is_valid(geoms)
    if invalid.any():
        geoms[invalid] = _polygonal(shapely.make_valid(geoms[invalid]))
    polygonal = np.isin(shapely.get_type_id(geoms), (3, 6)) & ~shapely.is_empty(geoms)
    dropped = int(len(readable) - polygonal.sum())
    geoms, ids = geoms[polygonal], ids[polygonal]
    if not len(geoms):
        raise ValueError(f"{Path(source).name}: no cells with an outline")
    centre = shapely.get_coordinates(shapely.centroid(geoms))
    bounds = shapely.bounds(geoms)
    width, height = (float(v) for v in extent_xy) if extent_xy else (
        float(max(bounds[:, 2].max(), 1.0)), float(max(bounds[:, 3].max(), 1.0)))
    cols, rows = max(1, math.ceil(width / TILE)), max(1, math.ceil(height / TILE))
    tx = np.clip((centre[:, 0] // TILE).astype(np.int64), 0, cols - 1)
    ty = np.clip((centre[:, 1] // TILE).astype(np.int64), 0, rows - 1)
    order = np.lexsort((tx, ty))
    geoms, ids, centre, bounds = geoms[order], ids[order], centre[order], bounds[order]
    n = len(geoms)
    pq.write_table(pa.table({
        "n": np.arange(n, dtype=np.int32),
        "cx": centre[:, 0].astype(np.float32), "cy": centre[:, 1].astype(np.float32),
        "geometry": shapely.to_wkb(geoms),
    }), str(staging / "cells.parquet"), row_group_size=ROW_GROUP, compression="zstd")
    pq.write_table(pa.table({"cell": ids.astype(str)}), str(staging / "ids.parquet"))
    np.save(staging / "centres.npy", centre.astype(np.float32))
    reach = float(np.max(np.hypot(np.maximum(bounds[:, 2] - centre[:, 0], centre[:, 0] - bounds[:, 0]),
                                  np.maximum(bounds[:, 3] - centre[:, 1], centre[:, 1] - bounds[:, 1]))))
    about = {"format": FORMAT, "tile": TILE, "cols": cols, "rows": rows,
             "levels": 1 + max(0, math.ceil(math.log2(max(cols, rows)))),
             "extent": [width, height], "cells": n, "repaired": int(invalid.sum()),
             "dropped": dropped,
             "multipart": int((shapely.get_num_geometries(geoms) > 1).sum()),
             "plane": chosen, "planes": planes, "reach": reach,
             "columns": {"geometry": gcol, "cell": ccol, "plane": zcol},
             "outline_cap": OUTLINE_CAP, "seconds": round(time.time() - started)}
    (staging / "index.json").write_text(json.dumps(about, indent=1), encoding="utf-8")
    if destination.exists():
        shutil.rmtree(destination)
    staging.rename(destination)
    return about


def _polygonal(geoms: np.ndarray) -> np.ndarray:
    """Of repaired outlines, their polygons only (a repair can leave lines and points beside
    them): a polygon, a multipolygon of several, or empty."""
    import shapely

    out = geoms.copy()
    for i in np.flatnonzero(~np.isin(shapely.get_type_id(out), (3, 6))):
        parts = shapely.get_parts(shapely.get_parts(out[i]))
        polys = [p for p in parts if shapely.get_type_id(p) == 3 and not p.is_empty]
        out[i] = (polys[0] if len(polys) == 1 else shapely.MultiPolygon(polys) if polys
                  else shapely.Polygon())
    return out


@dataclass
class CellTile:
    """A tile's cells: as dots (their numbers and centres) or as outlines (each ring: its
    cell's number, whether it is an outline's outside or a hole in it, and its points)."""

    mode: str
    cells: np.ndarray  # dots: a cell's number a dot; outlines: a cell's number a ring
    x: np.ndarray
    y: np.ndarray
    ring_start: np.ndarray | None = None  # outlines: where each ring's points start, and end
    ring_outer: np.ndarray | None = None  # outlines: 1 an outside, 0 a hole

    def to_bytes(self, header: dict[str, Any]) -> bytes:
        """The tile as the browser reads it: a JSON header (its length first, 4 bytes, little
        endian; padded to 4 bytes), then the cells' numbers (uint32), for outlines the rings'
        starts (uint32, one more than the rings), the points' x and y (float32), and for
        outlines a byte a ring (1: outside)."""
        rings = len(self.cells) if self.mode == "outlines" else 0
        head = json.dumps({**header, "mode": self.mode, "n": int(len(self.cells)),
                           "points": int(len(self.x)), "rings": rings}).encode()
        head += b" " * (-(len(head) + 4) % 4)
        parts = [len(head).to_bytes(4, "little"), head, self.cells.astype("<u4").tobytes()]
        if self.mode == "outlines":
            parts.append(self.ring_start.astype("<u4").tobytes())
        parts += [self.x.astype("<f4").tobytes(), self.y.astype("<f4").tobytes()]
        if self.mode == "outlines":
            outer = self.ring_outer.astype("u1").tobytes()
            parts.append(outer + b"\0" * (-len(outer) % 4))
        return b"".join(parts)


class CellIndex:
    """An index as read: its cells' centres in memory, their outlines read a tile at a time."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.about = json.loads((self.folder / "index.json").read_text(encoding="utf-8"))
        if self.about.get("format") != FORMAT:
            raise ValueError(f"{self.folder}: not a cell index of format {FORMAT}")
        self.cols, self.rows = int(self.about["cols"]), int(self.about["rows"])
        self.levels = int(self.about["levels"])
        self.centres = np.load(self.folder / "centres.npy")
        self.cx, self.cy = self.centres[:, 0], self.centres[:, 1]
        self._dataset: Any = None
        self._ids: np.ndarray | None = None
        self._lookup: dict[str, int] | None = None
        self._densest: dict[int, int] = {}
        self._lock = threading.Lock()

    @property
    def count(self) -> int:
        return len(self.centres)

    @property
    def ids(self) -> np.ndarray:
        """Each cell's id as its file has it, by the cell's number."""
        if self._ids is None:
            import pyarrow.parquet as pq

            with ARROW:
                self._ids = pq.read_table(str(self.folder / "ids.parquet"))["cell"].to_numpy(
                    zero_copy_only=False).astype(str)
        return self._ids

    def number(self) -> dict[str, int]:
        """A cell's number by its id."""
        if self._lookup is None:
            self._lookup = {c: i for i, c in enumerate(self.ids.tolist())}
        return self._lookup

    def densest(self, level: int) -> int:
        """How many cells the densest tile of ``level`` holds."""
        got = self._densest.get(level)
        if got is None:
            size = TILE * 2 ** level
            lc = math.ceil(self.cols / 2 ** level)
            lr = math.ceil(self.rows / 2 ** level)
            # a centre just outside the extent counts in the edge's tile, as the build files it
            tx = np.clip((self.cx // size).astype(np.int64), 0, lc - 1)
            ty = np.clip((self.cy // size).astype(np.int64), 0, lr - 1)
            tiles = ty * lc + tx
            got = int(np.bincount(tiles).max()) if len(tiles) else 0
            self._densest[level] = got
        return got

    def outlines_at(self, level: int) -> bool:
        """Whether tiles of ``level`` send outlines (else dots)."""
        return self.densest(level) <= OUTLINE_CAP

    def _box(self, level: int, tx: int, ty: int) -> tuple[float, float, float, float] | None:
        span = 2 ** level
        if tx < 0 or ty < 0 or tx * span >= self.cols or ty * span >= self.rows:
            return None
        size = TILE * span
        return tx * size, ty * size, (tx + 1) * size, (ty + 1) * size

    def _outlines(self) -> np.ndarray:
        """Every cell's outline (WKB), by the cell's number: read once, so that no request
        reads the table (pyarrow beside shapely in other threads crashed the process,
        2026-11-28). About 450 bytes a cell (180 MB for 399,120)."""
        if self._dataset is None:
            import pyarrow.parquet as pq

            with ARROW:
                if self._dataset is None:
                    t = pq.read_table(str(self.folder / "cells.parquet"), columns=["n", "geometry"],
                                      use_threads=False)
                    wkb = np.empty(t.num_rows, dtype=object)
                    wkb[t["n"].to_numpy()] = t["geometry"].to_pylist()
                    self._dataset = wkb
        return self._dataset

    def _rows(self, x0: float, y0: float, x1: float, y1: float) -> tuple[np.ndarray, np.ndarray]:
        """The cells whose centre is in a box: their numbers and outlines (WKB)."""
        inside = np.flatnonzero((self.cx >= x0) & (self.cx < x1)
                                & (self.cy >= y0) & (self.cy < y1))
        return inside, self._outlines()[inside]

    def tile(self, level: int, tx: int, ty: int) -> CellTile:
        """A tile's cells (those whose centre is in it): outlines or dots, as its level does."""
        import shapely

        empty = np.empty(0, dtype=np.float32)
        box = self._box(level, tx, ty)
        if box is None:
            return CellTile("outlines" if self.outlines_at(level) else "dots",
                            np.empty(0, dtype=np.uint32), empty, empty,
                            np.zeros(1, dtype=np.uint32), np.empty(0, dtype=np.uint8))
        x0, y0, x1, y1 = box
        if not self.outlines_at(level):
            inside = np.flatnonzero((self.cx >= x0) & (self.cx < x1)
                                    & (self.cy >= y0) & (self.cy < y1))
            return CellTile("dots", inside.astype(np.uint32), self.cx[inside], self.cy[inside])
        numbers, wkb = self._rows(x0, y0, x1, y1)
        geoms = shapely.from_wkb(wkb)
        polys, of_cell = shapely.get_parts(geoms, return_index=True)
        rings, of_poly = shapely.get_rings(polys, return_index=True)
        outer = np.r_[True, of_poly[1:] != of_poly[:-1]] if len(of_poly) else np.empty(0, bool)
        coords, of_ring = shapely.get_coordinates(rings, return_index=True)
        starts = np.r_[0, np.cumsum(np.bincount(of_ring, minlength=len(rings)))]
        return CellTile("outlines", numbers[of_cell[of_poly]].astype(np.uint32),
                        coords[:, 0].astype(np.float32), coords[:, 1].astype(np.float32),
                        starts.astype(np.uint32), outer.astype(np.uint8))

    def at(self, x: float, y: float) -> int | None:
        """The number of the cell whose outline holds a point (project pixels), if any."""
        import shapely

        r = float(self.about.get("reach") or TILE)
        numbers, wkb = self._rows(x - r, y - r, x + r, y + r)
        if not len(numbers):
            return None
        inside = np.flatnonzero(shapely.contains_xy(shapely.from_wkb(wkb), x, y))
        return int(numbers[inside[0]]) if len(inside) else None


@dataclass
class CellTypes:
    """A segmentation's cells by type: the types (``categories``), a cell's type by its number
    (``codes``: an index into ``categories``, ``NO_TYPE`` none), how many cells of each, how
    many rows of the table name no cell of the segmentation."""

    column: str
    categories: list[str]
    codes: np.ndarray
    counts: list[int]
    unmatched: int

    def to_bytes(self, header: dict[str, Any]) -> bytes:
        """A JSON header (its length first, 4 bytes, little endian; padded to 4 bytes), then
        each cell's type (uint16, ``NO_TYPE`` none), by the cell's number."""
        head = json.dumps({**header, "column": self.column, "categories": self.categories,
                           "counts": self.counts, "unmatched": self.unmatched,
                           "cells": int(len(self.codes)), "none": NO_TYPE}).encode()
        head += b" " * (-(len(head) + 4) % 4)
        return len(head).to_bytes(4, "little") + head + self.codes.astype("<u2").tobytes()


def read_cell_types(path: str | Path, index: CellIndex, *, column: str,
                    id_column: str | None = None) -> CellTypes:
    """The types of a segmentation's cells from a table (CSV, TSV or parquet): a column of
    the cells' ids (``id_column``, else one of ``ID_COLUMNS``, else the first) and one of their
    types (``column``)."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        with ARROW:
            names = pq.ParquetFile(str(path)).schema_arrow.names
            idc = _id_column(names, id_column, path)
            if column not in names:
                raise ValueError(f"{path.name}: no column {column!r}: it has {', '.join(names)}")
            t = pq.read_table(str(path), columns=list(dict.fromkeys([idc, column])))
            ids = [str(v) for v in t[idc].to_pylist()]
            labels = t[column].to_pylist()
    else:
        import csv

        sep = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f, delimiter=sep)
            names = next(reader, [])
            idc = _id_column(names, id_column, path)
            if column not in names:
                raise ValueError(f"{path.name}: no column {column!r}: it has {', '.join(names)}")
            i, j = names.index(idc), names.index(column)
            ids, labels = [], []
            for row in reader:
                if len(row) > max(i, j):
                    ids.append(row[i])
                    labels.append(row[j])
    number = index.number()
    codes = np.full(index.count, NO_TYPE, dtype=np.uint16)
    found = [(number.get(c), "" if v is None else str(v)) for c, v in zip(ids, labels)]
    named = [(n, v) for n, v in found if n is not None and v not in ("", "nan", "None")]
    categories = sorted({v for _, v in named}, key=_natural)
    if len(categories) >= NO_TYPE:
        raise ValueError(f"{path.name}: {len(categories):,} types in {column!r}: at most "
                         f"{NO_TYPE - 1:,}")
    code = {v: k for k, v in enumerate(categories)}
    for n, v in named:
        codes[n] = code[v]
    counts = np.bincount(codes[codes != NO_TYPE], minlength=len(categories))
    return CellTypes(column, categories, codes, [int(c) for c in counts],
                     sum(1 for n, _ in found if n is None))


def _id_column(names: list[str], given: str | None, path: Path) -> str:
    if given is not None:
        if given not in names:
            raise ValueError(f"{path.name}: no column {given!r}: it has {', '.join(names)}")
        return given
    if not names:
        raise ValueError(f"{path.name}: an empty table")
    return next((c for c in ID_COLUMNS if c in names), names[0])


def _natural(value: str) -> tuple[int, float, str]:
    """Numbers in their order (2 before 10), then words."""
    try:
        return (0, float(value), "")
    except ValueError:
        return (1, 0.0, value.casefold())


_OPEN: OrderedDict[tuple[str, int], CellIndex] = OrderedDict()
_OPEN_LOCK = threading.Lock()


def open_cell_index(folder: str | Path) -> CellIndex:
    """An index, opened once while it stays the same (its ``index.json``)."""
    folder = Path(folder)
    key = (str(folder.resolve()), (folder / "index.json").stat().st_mtime_ns)
    with _OPEN_LOCK:
        got = _OPEN.get(key)
        if got is not None:
            _OPEN.move_to_end(key)
            return got
    index = CellIndex(folder)
    with _OPEN_LOCK:
        _OPEN[key] = index
        while len(_OPEN) > 8:
            _OPEN.popitem(last=False)
    return index


_TYPES: OrderedDict[tuple[str, int, int, str, str | None, str], CellTypes] = OrderedDict()


def cell_types_of(path: str | Path, index: CellIndex, *, column: str,
                  id_column: str | None = None) -> CellTypes:
    """A table's cell types, read once while the table and the index stay the same."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size, column, id_column, str(index.folder))
    with _OPEN_LOCK:
        got = _TYPES.get(key)
        if got is not None:
            _TYPES.move_to_end(key)
            return got
    types = read_cell_types(p, index, column=column, id_column=id_column)
    with _OPEN_LOCK:
        _TYPES[key] = types
        while len(_TYPES) > 32:
            _TYPES.popitem(last=False)
    return types


@dataclass
class CellEmbedding:
    """An embedding of a segmentation's cells (a UMAP): a position each (``xy``, NaN for the
    cells it leaves out, as a zoom of some cells does), by the cell's number; how many it
    places and how many rows of its table name no cell of the segmentation."""

    xy: np.ndarray
    placed: int
    unmatched: int

    def to_bytes(self, header: dict[str, Any]) -> bytes:
        """A JSON header (its length first, 4 bytes, little endian; padded to 4 bytes: the
        cells, how many placed, the positions' extent), then x and y (float32), by the cell's
        number."""
        shown = self.xy[~np.isnan(self.xy[:, 0])]
        extent = ([float(shown[:, 0].min()), float(shown[:, 1].min()),
                   float(shown[:, 0].max()), float(shown[:, 1].max())] if len(shown) else None)
        head = json.dumps({**header, "cells": int(len(self.xy)), "placed": self.placed,
                           "unmatched": self.unmatched, "extent": extent}).encode()
        head += b" " * (-(len(head) + 4) % 4)
        return b"".join([len(head).to_bytes(4, "little"), head,
                         np.ascontiguousarray(self.xy[:, 0], dtype="<f4").tobytes(),
                         np.ascontiguousarray(self.xy[:, 1], dtype="<f4").tobytes()])


def read_embedding(path: str | Path, index: CellIndex, *, x: str = "x", y: str = "y",
                   id_column: str | None = None) -> CellEmbedding:
    """An embedding from a table (CSV, TSV or parquet): a column of the cells' ids
    (``id_column``, else one of ``ID_COLUMNS``, else the first) and their positions."""
    import pandas as pd

    path = Path(path)
    if path.suffix.lower() == ".parquet":
        with ARROW:
            table = pd.read_parquet(path)
    else:
        table = pd.read_csv(path, sep="\t" if path.suffix.lower() in (".tsv", ".tab") else ",")
    names = [str(c) for c in table.columns]
    idc = _id_column(names, id_column, path)
    for c in (x, y):
        if c not in names:
            raise ValueError(f"{path.name}: no column {c!r}: it has {', '.join(names)}")
    number = index.number()
    found = np.asarray([number.get(str(c), -1) for c in table[idc].tolist()], dtype=np.int64)
    ok = found >= 0
    xy = np.full((index.count, 2), np.nan, dtype=np.float32)
    xy[found[ok], 0] = table[x].to_numpy(dtype=np.float32)[ok]
    xy[found[ok], 1] = table[y].to_numpy(dtype=np.float32)[ok]
    return CellEmbedding(xy, int(ok.sum()), int((~ok).sum()))


_EMBEDDINGS: OrderedDict[tuple[str, int, int, str, str, str | None, str], CellEmbedding] = \
    OrderedDict()


def embedding_of(path: str | Path, index: CellIndex, *, x: str = "x", y: str = "y",
                 id_column: str | None = None) -> CellEmbedding:
    """A table's embedding, read once while the table and the index stay the same."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size, x, y, id_column, str(index.folder))
    with _OPEN_LOCK:
        got = _EMBEDDINGS.get(key)
        if got is not None:
            _EMBEDDINGS.move_to_end(key)
            return got
    embedding = read_embedding(p, index, x=x, y=y, id_column=id_column)
    with _OPEN_LOCK:
        _EMBEDDINGS[key] = embedding
        while len(_EMBEDDINGS) > 16:
            _EMBEDDINGS.popitem(last=False)
    return embedding


def centres_bytes(index: CellIndex) -> bytes:
    """Each cell's centre (project units) as the browser reads them: a JSON header (its length
    first, 4 bytes) with how many, then x and y (float32), by the cell's number."""
    head = json.dumps({"cells": index.count}).encode()
    head += b" " * (-(len(head) + 4) % 4)
    return b"".join([len(head).to_bytes(4, "little"), head,
                     np.ascontiguousarray(index.cx, dtype="<f4").tobytes(),
                     np.ascontiguousarray(index.cy, dtype="<f4").tobytes()])


class CellMatrix:
    """A segmentation's counts by gene: an AnnData of the cells by gene, CSC, in a zarr zip
    (10x's ``csc_cell_feature_matrix.zarr.zip``), read a gene at a time; each value by the
    cell's number in the index (cells of the index it lacks: 0). Its genes are those of
    ``feature_type`` Gene Expression (all, when it says no types)."""

    def __init__(self, path: str | Path, index: CellIndex):
        from .tenx_insitu import _text, open_zip

        self.path = Path(path)
        root = open_zip(self.path)
        x = root["X"]
        if x.attrs.get("encoding-type") != "csc_matrix":
            raise ValueError(f"{self.path.name}: counts by gene (CSC) expected")
        self.indptr = np.asarray(x["indptr"][:], dtype=np.int64)
        self.indices, self.data = x["indices"], x["data"]
        var = root["var"]
        names = _text(var["feature_name"][:] if "feature_name" in var else var["_index"][:])
        keep = np.ones(len(names), dtype=bool)
        if "feature_type" in var:
            kind = var["feature_type"]
            codes = np.asarray(kind["codes"][:], dtype=np.int64)
            categories = _text(kind["categories"][:]).tolist()
            if "Gene Expression" in categories:
                keep = codes == categories.index("Gene Expression")
        self.names = [str(n) for n in names]
        self._column = {n.casefold(): i for i, n in enumerate(self.names) if keep[i]}
        self.genes = sorted((n for i, n in enumerate(self.names) if keep[i]), key=str.casefold)
        obs = root["obs"]
        ids = _text(obs["barcode"][:] if "barcode" in obs else obs["_index"][:])
        number = index.number()
        self.row_to_cell = np.asarray([number.get(c, -1) for c in ids.tolist()], dtype=np.int64)
        self.count = index.count
        self._lock = threading.Lock()

    def find(self, name: str) -> int | None:
        return self._column.get(name.strip().casefold())

    def search(self, text: str, limit: int = 20) -> list[str]:
        """Genes whose name starts with ``text`` first, then those holding it."""
        t = text.strip().casefold()
        if not t:
            return self.genes[:limit]
        first = [g for g in self.genes if g.casefold().startswith(t)]
        then = [g for g in self.genes if t in g.casefold() and not g.casefold().startswith(t)]
        return (first + then)[:limit]

    def values(self, column: int) -> np.ndarray:
        """A gene's count in each cell, by the cell's number (float32)."""
        start, stop = int(self.indptr[column]), int(self.indptr[column + 1])
        with self._lock:
            rows = np.asarray(self.indices[start:stop], dtype=np.int64)
            counts = np.asarray(self.data[start:stop], dtype=np.float32)
        out = np.zeros(self.count, dtype=np.float32)
        cells = self.row_to_cell[rows]
        ok = cells >= 0
        out[cells[ok]] = counts[ok]
        return out


def gene_bytes(values: np.ndarray, header: dict[str, Any]) -> bytes:
    """A gene's values by the cell's number as the browser reads them: a JSON header (how
    many cells hold it, the highest value, the 99th percentile of those above 0), then a
    float32 a cell."""
    above = values[values > 0]
    head = json.dumps({**header, "cells": int(len(values)), "nonzero": int(len(above)),
                       "max": float(above.max()) if len(above) else 0.0,
                       "p99": float(np.percentile(above, 99)) if len(above) else 0.0}).encode()
    head += b" " * (-(len(head) + 4) % 4)
    return len(head).to_bytes(4, "little") + head + values.astype("<f4").tobytes()


_MATRICES: OrderedDict[tuple[str, int, int, str], CellMatrix] = OrderedDict()


def matrix_of(path: str | Path, index: CellIndex) -> CellMatrix:
    """A segmentation's counts by gene, opened once while the file and the index stay the same."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size, str(index.folder))
    with _OPEN_LOCK:
        got = _MATRICES.get(key)
        if got is not None:
            _MATRICES.move_to_end(key)
            return got
    matrix = CellMatrix(p, index)
    with _OPEN_LOCK:
        _MATRICES[key] = matrix
        while len(_MATRICES) > 4:
            _MATRICES.popitem(last=False)
    return matrix
