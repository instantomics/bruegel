"""Transcripts as puncta: an index of every transcript of a section, read a map tile at a time.

Every transcript is kept as itself: its position in the project's coordinates (x, y, as the
image's pixels), its plane (z) and its gene. Sorted by map tile (``TILE`` project pixels at full
resolution), then gene, then at random, so that

- a tile's transcripts of one gene are one run of rows, found in a table of runs
  (``runs_cell``, ``runs_gene``, ``runs_start``, ``runs_len``): a tile of a few genes reads only
  those rows, whatever the number of genes (one 2-byte number each, up to 65,535);
- a run's first rows are a random sample of it: zoomed out, a tile of a coarser level takes the
  same share of each run it covers, at most ``GENE_CAP`` transcripts of a gene per tile, and
  says how many it shows of how many (sampled per gene: a rare gene keeps all its puncta);
- all transcripts at once (one colour) come, zoomed out, from samples of their own per level
  (``all/``), at most ``ALL_CAP`` per tile.

Columns are plain ``.npy`` files, read in place (memory-mapped): the index is not loaded whole,
by the server or the browser. Built once from a table of transcripts (parquet), read in row
groups.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = 1
#: a tile at full resolution, in project pixels (as the rasters' tiles)
TILE = 512
#: zoomed out: at most this many transcripts of one gene in one tile
GENE_CAP = 4096
#: zoomed out: at most this many transcripts in one tile when all are asked for
ALL_CAP = 60_000
#: all transcripts, zoomed out: from the full columns (every n-th of the tile's rows: as many
#: of each gene) below this level, from samples of their own from it on
ALL_FROM = 3
#: the bits of a sort key: cell, gene, random
_CELL_BITS, _GENE_BITS, _RAND_BITS = 24, 20, 19
#: an index's column files and their types
COLUMNS = {"x": np.float32, "y": np.float32, "z": np.float32, "gene": np.uint16}


def build_transcript_index(
    source: str | Path,
    destination: str | Path,
    *,
    x: str,
    y: str,
    gene: str,
    z: str | None = None,
    transform_xy: Sequence[float] = (1.0, 1.0, 0.0, 0.0),
    extent_xy: Sequence[float] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Build the index of a table of transcripts (a parquet file) at ``destination`` (a folder,
    written beside it and renamed when complete). ``x``, ``y``, ``z``, ``gene``: its columns;
    ``transform_xy`` (scale x, scale y, offset x, offset y) takes its x and y to project pixels;
    ``extent_xy`` (width, height) the project's, else the transcripts' own. What it holds."""
    import pyarrow.parquet as pq

    started = time.time()
    destination = Path(destination)
    staging = destination.with_name(destination.name + ".part")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    sx, sy, ox, oy = (float(v) for v in transform_xy)

    pf = pq.ParquetFile(str(source))
    names: dict[str, int] = {}
    xs, ys, zs, gs = [], [], [], []
    columns = [x, y, gene, *([z] if z else [])]
    for batch in pf.iter_batches(batch_size=4_000_000, columns=columns):
        bx = batch.column(x).to_numpy(zero_copy_only=False)
        by = batch.column(y).to_numpy(zero_copy_only=False)
        xs.append((bx * sx + ox).astype(np.float32))
        ys.append((by * sy + oy).astype(np.float32))
        zs.append(batch.column(z).to_numpy(zero_copy_only=False).astype(np.float32) if z
                  else np.zeros(len(bx), dtype=np.float32))
        codes = batch.column(gene).dictionary_encode()
        local = codes.dictionary.to_pylist()
        remap = np.asarray([names.setdefault(str(g), len(names)) for g in local], dtype=np.int64)
        gs.append(remap[codes.indices.to_numpy(zero_copy_only=False)])
    if not xs:
        raise ValueError(f"{source}: no transcripts")
    if len(names) >= 2 ** 16:
        raise ValueError(f"{len(names)} genes: at most 65,535")
    px = np.concatenate(xs)
    del xs
    py = np.concatenate(ys)
    del ys
    pz = np.concatenate(zs)
    del zs
    pg = np.concatenate(gs)
    del gs
    # genes by name: their numbers in the index
    order_names = sorted(names, key=str.casefold)
    renumber = np.empty(len(names), dtype=np.int64)
    for new, name in enumerate(order_names):
        renumber[names[name]] = new
    pg = renumber[pg]

    width, height = (float(v) for v in extent_xy) if extent_xy else (
        float(max(px.max(), 1.0)), float(max(py.max(), 1.0)))
    cols = max(1, math.ceil(width / TILE))
    rows = max(1, math.ceil(height / TILE))
    if cols * rows >= 2 ** _CELL_BITS:
        raise ValueError("the section is too large for this index's tiles")
    cx = np.clip((px // TILE).astype(np.int64), 0, cols - 1)
    cy = np.clip((py // TILE).astype(np.int64), 0, rows - 1)
    cell = cy * cols + cx
    del cx, cy
    rng = np.random.default_rng(seed)
    key = ((cell << (_GENE_BITS + _RAND_BITS)) | (pg << _RAND_BITS)
           | rng.integers(0, 2 ** _RAND_BITS, len(cell), dtype=np.int64))
    del cell
    order = np.argsort(key, kind="stable")
    key = key[order]
    for name, values in (("x", px), ("y", py), ("z", pz), ("gene", pg)):
        np.save(staging / f"{name}.npy", values[order].astype(COLUMNS[name]))
    del px, py, pz, order
    # the runs: one per tile and gene
    run_key = key >> _RAND_BITS
    del key
    starts = np.flatnonzero(np.r_[True, run_key[1:] != run_key[:-1]])
    lengths = np.diff(np.r_[starts, len(run_key)])
    run_ids = run_key[starts]
    del run_key
    np.save(staging / "runs_cell.npy", (run_ids >> _GENE_BITS).astype(np.int32))
    np.save(staging / "runs_gene.npy", (run_ids & (2 ** _GENE_BITS - 1)).astype(np.uint16))
    np.save(staging / "runs_start.npy", starts.astype(np.int64))
    np.save(staging / "runs_len.npy", lengths.astype(np.int32))
    totals = np.bincount(pg, minlength=len(order_names)).astype(np.int64)
    del pg
    levels = 1 + max(0, math.ceil(math.log2(max(cols, rows))))
    n = int(lengths.sum())
    _build_all(staging, cols, rows, levels, seed)
    z_values = np.load(staging / "z.npy", mmap_mode="r")
    zmin, zmax = float(z_values.min()), float(z_values.max())
    planes = sorted({float(v) for v in np.unique(np.asarray(z_values[: 5_000_000]))}) \
        if z else [0.0]
    about = {"format": FORMAT, "tile": TILE, "cols": cols, "rows": rows, "levels": levels,
             "extent": [width, height], "transcripts": n, "genes": len(order_names),
             "z": [zmin, zmax], "planes": planes if len(planes) <= 64 else None,
             "gene_cap": GENE_CAP, "all_cap": ALL_CAP, "seconds": round(time.time() - started)}
    (staging / "genes.json").write_text(json.dumps(
        {"names": order_names, "totals": totals.tolist()}), encoding="utf-8")
    (staging / "index.json").write_text(json.dumps(about, indent=1), encoding="utf-8")
    if destination.exists():
        shutil.rmtree(destination)
    staging.rename(destination)
    return about


def _build_all(folder: Path, cols: int, rows: int, levels: int, seed: int) -> None:
    """Samples of all transcripts for each coarser level: at most ``ALL_CAP`` a tile, at
    random, sorted by tile (``all/L<n>_*.npy``)."""
    out = folder / "all"
    out.mkdir()
    x = np.load(folder / "x.npy", mmap_mode="r")
    y = np.load(folder / "y.npy", mmap_mode="r")
    rng = np.random.default_rng(seed + 1)
    # each level from the one below: what it kept, at most ALL_CAP a tile
    keep = np.arange(len(x), dtype=np.int64)
    for level in range(1, levels):
        if level < ALL_FROM:  # read with a stride from the full columns
            continue
        size = TILE * 2 ** level
        lc = math.ceil(cols / 2 ** level)
        tile = (np.minimum((np.asarray(y[keep]) // size).astype(np.int64),
                           math.ceil(rows / 2 ** level) - 1) * lc
                + np.minimum((np.asarray(x[keep]) // size).astype(np.int64), lc - 1))
        order = np.lexsort((rng.random(len(keep)), tile))
        keep, tile = keep[order], tile[order]
        first = np.flatnonzero(np.r_[True, tile[1:] != tile[:-1]])
        rank = np.arange(len(tile)) - np.repeat(first, np.diff(np.r_[first, len(tile)]))
        chosen = rank < ALL_CAP
        keep, tile = keep[chosen], tile[chosen]
        cells, starts = np.unique(tile, return_index=True)
        np.save(out / f"L{level}_rows.npy", keep.astype(np.uint32 if len(x) < 2 ** 32
                                                         else np.int64))
        np.save(out / f"L{level}_cells.npy", cells.astype(np.int64))
        np.save(out / f"L{level}_starts.npy", np.r_[starts, len(tile)].astype(np.int64))


@dataclass
class TilePoints:
    """A tile's transcripts: positions (project pixels), planes and genes, and of each gene
    asked for how many it shows of how many the tile holds."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    gene: np.ndarray
    counts: dict[int, tuple[int, int]] = field(default_factory=dict)
    shown_of: tuple[int, int] = (0, 0)  # all transcripts: shown, in the tile

    def to_bytes(self, header: dict[str, Any]) -> bytes:
        """The tile as the browser reads it: a JSON header (its length first, 4 bytes, little
        endian; padded to 4 bytes), then x, y, z (float32) and gene (uint16) of each point."""
        head = json.dumps({**header, "n": int(len(self.x)),
                           "counts": {str(g): list(c) for g, c in self.counts.items()},
                           "shown_of": list(self.shown_of)}).encode()
        head += b" " * (-(len(head) + 4) % 4)
        return b"".join([len(head).to_bytes(4, "little"), head,
                         self.x.astype("<f4").tobytes(), self.y.astype("<f4").tobytes(),
                         self.z.astype("<f4").tobytes(), self.gene.astype("<u2").tobytes()])


class TranscriptIndex:
    """An index as read: its columns memory-mapped, its runs and genes in memory."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.about = json.loads((self.folder / "index.json").read_text(encoding="utf-8"))
        if self.about.get("format") != FORMAT:
            raise ValueError(f"{self.folder}: not a transcript index of format {FORMAT}")
        genes = json.loads((self.folder / "genes.json").read_text(encoding="utf-8"))
        self.names: list[str] = genes["names"]
        self.totals = np.asarray(genes["totals"], dtype=np.int64)
        self._by_name = {n.casefold(): i for i, n in enumerate(self.names)}
        self.cols, self.rows = int(self.about["cols"]), int(self.about["rows"])
        self.levels = int(self.about["levels"])
        self.columns = {name: np.load(self.folder / f"{name}.npy", mmap_mode="r")
                        for name in COLUMNS}
        self.runs_cell = np.load(self.folder / "runs_cell.npy")
        self.runs_gene = np.load(self.folder / "runs_gene.npy")
        self.runs_start = np.load(self.folder / "runs_start.npy")
        self.runs_len = np.load(self.folder / "runs_len.npy")
        self._all: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        # a gene's runs at once (sorted by cell), and the transcripts in any block of cells
        self.by_gene = np.argsort(self.runs_gene, kind="stable")
        self.gene_starts = np.searchsorted(self.runs_gene[self.by_gene],
                                           np.arange(len(self.names) + 1))
        held = np.bincount(self.runs_cell, weights=self.runs_len,
                           minlength=self.cols * self.rows).reshape(self.rows, self.cols)
        self.held = np.zeros((self.rows + 1, self.cols + 1), dtype=np.int64)
        self.held[1:, 1:] = held.cumsum(0).cumsum(1)
        # a cell's rows: its runs are one block (sorted by cell)
        cells, first = np.unique(self.runs_cell, return_index=True)
        last = np.r_[first[1:], len(self.runs_cell)] - 1
        self.cell_ids = cells
        self.cell_rows = np.column_stack([self.runs_start[first],
                                          self.runs_start[last] + self.runs_len[last]])

    def find(self, name: str) -> int | None:
        return self._by_name.get(name.strip().casefold())

    def search(self, query: str, limit: int = 30) -> list[int]:
        """Genes whose name starts with ``query`` (then those that hold it), most transcripts
        first within each."""
        q = query.strip().casefold()
        if not q:
            return [int(i) for i in np.argsort(-self.totals)[:limit]]
        starts = [i for i, n in enumerate(self.names) if n.casefold().startswith(q)]
        holds = [i for i, n in enumerate(self.names)
                 if q in n.casefold() and not n.casefold().startswith(q)]
        by_total = lambda ids: sorted(ids, key=lambda i: -self.totals[i])  # noqa: E731
        return (by_total(starts) + by_total(holds))[:limit]

    def _block(self, level: int, tx: int, ty: int) -> tuple[int, int, int, int] | None:
        """The full-resolution cells a tile of ``level`` covers: columns x0..x1, rows y0..y1
        (ends excluded); None beyond the section."""
        span = 2 ** level
        x0, x1 = tx * span, min((tx + 1) * span, self.cols)
        y0, y1 = ty * span, min((ty + 1) * span, self.rows)
        if x0 >= self.cols or y0 >= self.rows or tx < 0 or ty < 0:
            return None
        return x0, x1, y0, y1

    def held_in(self, level: int, tx: int, ty: int) -> int:
        """How many transcripts a tile holds (all genes)."""
        b = self._block(level, tx, ty)
        if b is None:
            return 0
        x0, x1, y0, y1 = b
        h = self.held
        return int(h[y1, x1] - h[y0, x1] - h[y1, x0] + h[y0, x0])

    def _gene_runs(self, g: int, block: tuple[int, int, int, int]) -> np.ndarray:
        """A gene's runs in a block of cells (their numbers in the run table)."""
        runs = self.by_gene[self.gene_starts[g]:self.gene_starts[g + 1]]
        cells = self.runs_cell[runs]
        cx, cy = cells % self.cols, cells // self.cols
        x0, x1, y0, y1 = block
        return runs[(cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)]

    def tile(self, level: int, tx: int, ty: int, genes: Sequence[int] | None,
             zrange: tuple[float, float] | None = None) -> TilePoints:
        """A tile's transcripts of ``genes`` (None: all of them). At full resolution (level 0)
        every one; zoomed out, of each gene the same share of each run, at most ``GENE_CAP``
        (of all, a sample of at most ``ALL_CAP``)."""
        if genes is None:
            return self._all_tile(level, tx, ty, zrange)
        block = self._block(level, tx, ty)
        counts: dict[int, tuple[int, int]] = {}
        starts: list[np.ndarray] = []
        takes: list[np.ndarray] = []
        for g in sorted(set(int(g) for g in genes)):
            if block is None or not 0 <= g < len(self.names):
                continue
            mine = self._gene_runs(g, block)
            total = int(self.runs_len[mine].sum())
            if not total:
                continue
            share = 1.0 if level == 0 or total <= GENE_CAP else GENE_CAP / total
            take = np.ceil(self.runs_len[mine] * share).astype(np.int64)
            starts.append(self.runs_start[mine])
            takes.append(take)
            counts[g] = (int(take.sum()), total)
        return self._points(_ranges(starts, takes), counts, zrange)

    def _points(self, index: np.ndarray, counts: dict[int, tuple[int, int]],
                zrange: tuple[float, float] | None, shown_of: tuple[int, int] = (0, 0)
                ) -> TilePoints:
        c = self.columns
        x, y, z, g = (np.asarray(c[k][index]) for k in ("x", "y", "z", "gene"))
        if zrange is not None and len(z):
            keep = (z >= zrange[0]) & (z <= zrange[1])
            x, y, z, g = x[keep], y[keep], z[keep], g[keep]
        return TilePoints(x, y, z, g, counts, shown_of)

    def _all_tile(self, level: int, tx: int, ty: int,
                  zrange: tuple[float, float] | None) -> TilePoints:
        block = self._block(level, tx, ty)
        empty = np.empty(0, dtype=np.int64)
        if block is None:
            return self._points(empty, {}, zrange)
        held = self.held_in(level, tx, ty)
        if level < ALL_FROM:  # every n-th of the block's rows: as many of each gene
            x0, x1, y0, y1 = block
            ids = np.concatenate([np.arange(r * self.cols + x0, r * self.cols + x1)
                                  for r in range(y0, y1)])
            rows = self.cell_rows[np.isin(self.cell_ids, ids)]
            step = max(1, math.ceil(held / ALL_CAP))
            index = np.concatenate([np.arange(a, b, step) for a, b in rows]) if len(rows) \
                else empty
            return self._points(index, {}, zrange, (len(index), held))
        if level not in self._all:
            base = self.folder / "all"
            self._all[level] = tuple(np.load(base / f"L{level}_{k}.npy", mmap_mode="r")
                                     for k in ("rows", "cells", "starts"))
        rows, cells, starts = self._all[level]
        lc = math.ceil(self.cols / 2 ** level)
        cell = ty * lc + tx
        i = int(np.searchsorted(cells, cell))
        if i >= len(cells) or cells[i] != cell:
            return self._points(np.empty(0, dtype=np.int64), {}, zrange)
        index = np.sort(np.asarray(rows[starts[i]:starts[i + 1]]).astype(np.int64))
        return self._points(index, {}, zrange, (len(index), held))


def _ranges(starts: list[np.ndarray], takes: list[np.ndarray]) -> np.ndarray:
    """The rows of many runs at once: ``take`` rows from each ``start``."""
    if not starts:
        return np.empty(0, dtype=np.int64)
    s = np.concatenate(starts).astype(np.int64)
    n = np.concatenate(takes).astype(np.int64)
    keep = n > 0
    s, n = s[keep], n[keep]
    if not len(n):
        return np.empty(0, dtype=np.int64)
    first = np.cumsum(n) - n
    return np.arange(int(n.sum()), dtype=np.int64) + np.repeat(s - first, n)


_OPEN: OrderedDict[tuple[str, int], TranscriptIndex] = OrderedDict()
_LOCK = threading.Lock()


def open_index(folder: str | Path) -> TranscriptIndex:
    """An index, opened once while it stays the same (its ``index.json``)."""
    folder = Path(folder)
    key = (str(folder.resolve()), (folder / "index.json").stat().st_mtime_ns)
    with _LOCK:
        got = _OPEN.get(key)
        if got is not None:
            _OPEN.move_to_end(key)
            return got
    index = TranscriptIndex(folder)
    with _LOCK:
        _OPEN[key] = index
        while len(_OPEN) > 8:
            _OPEN.popitem(last=False)
    return index


def measure(index: TranscriptIndex, genes: Sequence[int], repeats: int = 20,
            pick: Callable[[int], tuple[int, int]] | None = None) -> dict[str, float]:
    """Milliseconds a tile takes at each level (the middle tile), for ``genes`` and all."""
    out: dict[str, float] = {}
    for level in range(index.levels):
        lc = math.ceil(index.cols / 2 ** level)
        lr = math.ceil(index.rows / 2 ** level)
        tx, ty = pick(level) if pick else (lc // 2, lr // 2)
        for label, g in (("genes", genes), ("all", None)):
            t = time.perf_counter()
            for _ in range(repeats):
                points = index.tile(level, tx, ty, g)
            out[f"L{level} {label} ({len(points.x)} points)"] = round(
                (time.perf_counter() - t) / repeats * 1000, 2)
    return out
