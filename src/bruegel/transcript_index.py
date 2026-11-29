"""Transcripts as puncta: an index of every transcript of a section, read a map tile at a time.

Every transcript is kept as itself: its position in the project's coordinates (x, y, as the
image's pixels), its plane (z) and its gene. Sorted by map tile (``TILE`` project pixels at full
resolution), then gene, then at random, so that

- a tile's transcripts of one gene are one run of rows, found in a table of runs
  (``runs_cell``, ``runs_gene``, ``runs_start``, ``runs_len``): a tile of a few genes reads only
  those rows, whatever the number of genes (one 2-byte number each, up to 65,535);
- a run's first rows are a random sample of it: zoomed out, a gene shows one share of its
  transcripts at each level, the same in every tile of that level (set by its densest tile:
  at most ``GENE_CAP`` there), so that how dense its puncta look follows how dense it is, with
  no edges between tiles; each run gives that share of its rows, rounded up or down at random
  (a sparse corner is not drawn denser than it is). A tile says how many it shows of how many
  (sampled per gene: a rare gene keeps all its puncta);
- all transcripts at once (one colour), zoomed out, are every n-th row, the same n in every
  tile of a level (at most ``ALL_CAP`` in its densest tile);
- a transcript's certainty (its decoder's score, 0 to 1), when the table has one, is kept
  too (``score``): a tile can show only those above a score, and the index says, for each
  score, how many of the genes' transcripts it keeps and, from the blank barcodes (genes
  named ``Blank...``), how many of those are likely misidentified (``certainty``).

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
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = 1
#: how a tile is sampled, in its URL: a browser keeps no tile of an earlier way
SAMPLING = 2
#: a tile at full resolution, in project pixels (as the rasters' tiles)
TILE = 512
#: zoomed out: about this many transcripts of one gene in its densest tile of a level (the
#: others show the same share of theirs)
GENE_CAP = 16_384
#: zoomed out: about this many transcripts in the densest tile of a level when all are asked for
ALL_CAP = 60_000
#: the bits of a sort key: cell, gene, random
_CELL_BITS, _GENE_BITS, _RAND_BITS = 24, 20, 19
#: an index's column files and their types
COLUMNS = {"x": np.float32, "y": np.float32, "z": np.float32, "gene": np.uint16}
#: the certainty, when the table has one: its score (0 to 1) in 65,535 steps
SCORE_STEPS = 65_535
#: certainty: the shares likely misidentified to offer (of those the section reaches)
MISIDENTIFIED = (0.05, 0.04, 0.03, 0.02, 0.01, 0.005, 0.0025)


@dataclass
class TranscriptBatch:
    """Some transcripts of a table, as a reader gives them to ``build_transcript_index_from``:
    their x and y (the table's units), plane (``z``), gene (numbers into ``names``, the batch's
    own list) and decoder's certainty (``score``, 0 to 1)."""

    x: np.ndarray
    y: np.ndarray
    gene: np.ndarray
    names: Sequence[str]
    z: np.ndarray | None = None
    score: np.ndarray | None = None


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
    score: str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Build the index of a table of transcripts (a parquet file) at ``destination`` (a folder,
    written beside it and renamed when complete). ``x``, ``y``, ``z``, ``gene``, ``score``
    (the decoder's certainty, 0 to 1): its columns;
    ``transform_xy`` (scale x, scale y, offset x, offset y) takes its x and y to project pixels;
    ``extent_xy`` (width, height) the project's, else the transcripts' own. What it holds."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(source))
    columns = [x, y, gene, *([z] if z else []), *([score] if score else [])]

    def batches():
        for batch in pf.iter_batches(batch_size=4_000_000, columns=columns):
            codes = batch.column(gene).dictionary_encode()
            yield TranscriptBatch(
                x=batch.column(x).to_numpy(zero_copy_only=False),
                y=batch.column(y).to_numpy(zero_copy_only=False),
                gene=codes.indices.to_numpy(zero_copy_only=False),
                names=[str(n) for n in codes.dictionary.to_pylist()],
                z=batch.column(z).to_numpy(zero_copy_only=False) if z else None,
                score=batch.column(score).to_numpy(zero_copy_only=False) if score else None)

    try:
        return build_transcript_index_from(batches(), destination, transform_xy=transform_xy,
                                           extent_xy=extent_xy, has_z=bool(z),
                                           has_score=bool(score), seed=seed)
    except ValueError as error:
        raise ValueError(f"{source}: {error}") from error


#: the build sorts this many rows of tiles at a time (``build_transcript_index_from``)
BAND_ROWS = 8


def is_blank(name: str) -> bool:
    """A blank barcode (MERSCOPE's ``Blank-…``): its transcripts say how many are misread."""
    return name.casefold().startswith("blank")


def build_transcript_index_from(
    batches: Iterable[TranscriptBatch],
    destination: str | Path,
    *,
    transform_xy: Sequence[float] = (1.0, 1.0, 0.0, 0.0),
    extent_xy: Sequence[float] | None = None,
    has_z: bool = False,
    has_score: bool = False,
    blank: Callable[[str], bool] = is_blank,
    band_rows: int = BAND_ROWS,
    quality: dict[str, Any] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Build the index of the transcripts a reader gives in ``batches`` (``TranscriptBatch``) at
    ``destination``. ``blank``: which genes are blank barcodes (or another reader's negative
    controls), for the certainty. Built in two passes, so that what it holds in memory is a band
    of tiles (``band_rows`` rows of them), not the section: the first writes each transcript to
    the file of its band (beside the index, removed after) and counts genes and certainty; the
    second sorts one band at a time into the index's columns. ``quality``: the scores are a
    quality on a scale ({"name": "Q", "scale": 60, "steps": [20, 30]}: a Phred score over
    60): the certainties offered are its steps, each with what it keeps. What it holds."""
    started = time.time()
    destination = Path(destination)
    staging = destination.with_name(destination.name + ".part")
    shutil.rmtree(staging, ignore_errors=True)
    spill = staging / "bands"
    spill.mkdir(parents=True)
    sx, sy, ox, oy = (float(v) for v in transform_xy)
    band_px = TILE * max(1, int(band_rows))
    height_given = float(extent_xy[1]) if extent_xy else None

    names: dict[str, int] = {}
    blanks: list[bool] = []
    totals = np.zeros(0, dtype=np.int64)
    hist_real = np.zeros(SCORE_STEPS + 1, dtype=np.int64)
    hist_blank = np.zeros(SCORE_STEPS + 1, dtype=np.int64)
    counts: dict[int, int] = {}
    files: dict[int, dict[str, Any]] = {}
    planes: set[float] = set()
    sampled = 0
    n = 0
    zmin, zmax = math.inf, -math.inf
    xmax = ymax = 1.0
    try:
        for batch in batches:
            if not len(batch.x):
                continue
            remap = np.asarray([names.setdefault(str(g), len(names)) for g in batch.names],
                               dtype=np.int64)
            blanks.extend(blank(name) for name in list(names)[len(blanks):])
            if len(names) >= 2 ** 16:
                raise ValueError(f"{len(names)} genes: at most 65,535")
            px = (np.asarray(batch.x, dtype=np.float64) * sx + ox).astype(np.float32)
            py = (np.asarray(batch.y, dtype=np.float64) * sy + oy).astype(np.float32)
            pz = (np.asarray(batch.z, dtype=np.float32) if has_z and batch.z is not None
                  else np.zeros(len(px), dtype=np.float32))
            pg = remap[np.asarray(batch.gene, dtype=np.int64)]
            totals = np.bincount(pg, minlength=len(names)) + np.pad(
                totals, (0, len(names) - len(totals)))
            n += len(px)
            zmin, zmax = min(zmin, float(pz.min())), max(zmax, float(pz.max()))
            xmax, ymax = max(xmax, float(px.max())), max(ymax, float(py.max()))
            if has_z and sampled < 5_000_000:
                planes.update(float(v) for v in np.unique(pz[: 5_000_000 - sampled]))
                sampled += len(pz)
            ps = None
            if has_score:
                ps = np.rint(np.clip(np.asarray(batch.score, dtype=np.float32), 0, 1)
                             * SCORE_STEPS).astype(np.uint16)
                b = np.asarray(blanks, dtype=bool)[pg]
                hist_real += np.bincount(ps[~b], minlength=SCORE_STEPS + 1)
                hist_blank += np.bincount(ps[b], minlength=SCORE_STEPS + 1)
            limit = height_given - 1 if height_given else math.inf
            band = (np.clip(py, 0, limit) // band_px).astype(np.int64)
            for k in np.unique(band):
                at = band == k
                handles = files.get(int(k))
                if handles is None:
                    handles = files[int(k)] = {c: (spill / f"{int(k)}.{c}").open("ab")
                                               for c in ("x", "y", "z", "g", "s")}
                handles["x"].write(px[at].tobytes())
                handles["y"].write(py[at].tobytes())
                handles["z"].write(pz[at].tobytes())
                handles["g"].write(pg[at].astype(np.uint16).tobytes())
                if ps is not None:
                    handles["s"].write(ps[at].tobytes())
                counts[int(k)] = counts.get(int(k), 0) + int(at.sum())
    finally:
        for handles in files.values():
            for f in handles.values():
                f.close()
    if not n:
        raise ValueError("no transcripts")

    # genes by name: their numbers in the index
    order_names = sorted(names, key=str.casefold)
    renumber = np.empty(len(names), dtype=np.int64)
    for new, name in enumerate(order_names):
        renumber[names[name]] = new
    width, height = (float(v) for v in extent_xy) if extent_xy else (xmax, ymax)
    cols = max(1, math.ceil(width / TILE))
    rows = max(1, math.ceil(height / TILE))
    if cols * rows >= 2 ** _CELL_BITS:
        raise ValueError("the section is too large for this index's tiles")

    out = {c: np.lib.format.open_memmap(staging / f"{c}.npy", mode="w+", dtype=COLUMNS[c],
                                        shape=(n,)) for c in COLUMNS}
    score_out = (np.lib.format.open_memmap(staging / "score.npy", mode="w+", dtype=np.uint16,
                                           shape=(n,)) if has_score else None)
    rng = np.random.default_rng(seed)
    runs_cell, runs_gene, runs_start, runs_len = [], [], [], []
    at = 0
    for k in sorted(files):
        m = counts[k]
        px = np.fromfile(spill / f"{k}.x", dtype=np.float32)
        py = np.fromfile(spill / f"{k}.y", dtype=np.float32)
        pg = renumber[np.fromfile(spill / f"{k}.g", dtype=np.uint16)]
        cx = np.clip((px // TILE).astype(np.int64), 0, cols - 1)
        cy = np.clip((py // TILE).astype(np.int64), 0, rows - 1)
        key = (((cy * cols + cx) << (_GENE_BITS + _RAND_BITS)) | (pg << _RAND_BITS)
               | rng.integers(0, 2 ** _RAND_BITS, m, dtype=np.int64))
        del cx, cy
        order = np.argsort(key, kind="stable")
        key = key[order]
        out["x"][at:at + m] = px[order]
        out["y"][at:at + m] = py[order]
        del px, py
        out["z"][at:at + m] = np.fromfile(spill / f"{k}.z", dtype=np.float32)[order]
        out["gene"][at:at + m] = pg[order].astype(np.uint16)
        del pg
        if score_out is not None:
            score_out[at:at + m] = np.fromfile(spill / f"{k}.s", dtype=np.uint16)[order]
        del order
        run_key = key >> _RAND_BITS
        del key
        starts = np.flatnonzero(np.r_[True, run_key[1:] != run_key[:-1]])
        runs_len.append(np.diff(np.r_[starts, m]).astype(np.int32))
        run_ids = run_key[starts]
        runs_cell.append((run_ids >> _GENE_BITS).astype(np.int32))
        runs_gene.append((run_ids & (2 ** _GENE_BITS - 1)).astype(np.uint16))
        runs_start.append(starts.astype(np.int64) + at)
        del run_key
        for c in ("x", "y", "z", "g", "s"):
            (spill / f"{k}.{c}").unlink(missing_ok=True)
        at += m
    for column in (*out.values(), *([score_out] if score_out is not None else [])):
        column.flush()
    del out, score_out
    shutil.rmtree(spill, ignore_errors=True)
    np.save(staging / "runs_cell.npy", np.concatenate(runs_cell))
    np.save(staging / "runs_gene.npy", np.concatenate(runs_gene))
    np.save(staging / "runs_start.npy", np.concatenate(runs_start))
    np.save(staging / "runs_len.npy", np.concatenate(runs_len))

    by_name = np.zeros(len(order_names), dtype=np.int64)
    by_name[renumber] = totals
    is_blank_name = np.zeros(len(order_names), dtype=bool)
    is_blank_name[renumber] = np.asarray(blanks, dtype=bool)
    certainty = (_certainty(hist_real, hist_blank, int(is_blank_name.sum()),
                            int((~is_blank_name).sum())) if has_score else None)
    if certainty is not None and quality:
        certainty["quality"] = _quality(hist_real, hist_blank, int(is_blank_name.sum()),
                                        int((~is_blank_name).sum()), quality)
    levels = 1 + max(0, math.ceil(math.log2(max(cols, rows))))
    plane_list = sorted(planes) if has_z else [0.0]
    about = {"format": FORMAT, "tile": TILE, "cols": cols, "rows": rows, "levels": levels,
             "extent": [width, height], "transcripts": n, "genes": len(order_names),
             "z": [zmin, zmax], "planes": plane_list if len(plane_list) <= 64 else None,
             "gene_cap": GENE_CAP, "all_cap": ALL_CAP, "certainty": certainty,
             "seconds": round(time.time() - started)}
    (staging / "genes.json").write_text(json.dumps(
        {"names": order_names, "totals": by_name.tolist()}), encoding="utf-8")
    (staging / "index.json").write_text(json.dumps(about, indent=1), encoding="utf-8")
    if destination.exists():
        shutil.rmtree(destination)
    staging.rename(destination)
    return about


def _quality(real: np.ndarray, blank: np.ndarray, n_blank: int, n_real: int,
             quality: dict[str, Any]) -> dict[str, Any]:
    """The certainties of a quality's steps (a Phred score's 20 and 30): each its score as the
    tiles take it, its name, the share of the genes' transcripts it keeps and, with blanks, the
    share of those likely misidentified."""
    name, scale = str(quality.get("name") or "Q"), float(quality["scale"])
    total = int(real.sum())
    choices = []
    for step in quality.get("steps") or ():
        score = round(float(step) / scale, 6)
        least = math.ceil(score * SCORE_STEPS - 1e-6)
        kept = int(real[least:].sum())
        wrong = (round(int(blank[least:].sum()) / n_blank * n_real / kept, 5)
                 if n_blank and kept else None)
        choices.append({"score": score, "label": f"{name} ≥ {step:g}",
                        "kept": round(kept / total, 5) if total else 0.0, "misidentified": wrong})
    return {"name": name, "scale": scale, "choices": choices}


def _certainty(real: np.ndarray, blank: np.ndarray, n_blank: int, n_real: int) -> dict[str, Any]:
    """For scores from the lowest to the highest (from how many of the genes' transcripts, and
    of the blanks', have each score step): the share of the genes' transcripts at or above it,
    and, when there are blank barcodes, the share of those likely misidentified: a blank's
    transcripts a barcode, times the genes' barcodes, of the genes' transcripts."""
    total = int(real.sum())
    curve = []
    if total:
        cdf = np.cumsum(real)
        at_or_above = total - np.r_[0, cdf[:-1]]
        blank_above = int(blank.sum()) - np.r_[0, np.cumsum(blank)[:-1]]
        steps = np.unique(np.searchsorted(cdf, np.linspace(0, 0.995, 200) * total, side="right"))
        seen = set()
        for b in steps:
            t = round(float(b) / SCORE_STEPS, 4)
            if t in seen:
                continue
            seen.add(t)
            kept = int(at_or_above[b])
            wrong = (round(int(blank_above[b]) / n_blank * n_real / kept, 5)
                     if n_blank and kept else None)
            curve.append([t, round(kept / total, 5), wrong])
    return {"blanks": n_blank, "genes": n_real, "curve": curve}


def certainty_choices(about: dict[str, Any]) -> list[dict[str, Any]]:
    """The certainties to offer: all transcripts (the lowest score), then the lowest score at
    which at most 5%, 4%, ... are likely misidentified (with blank barcodes), else the scores
    that keep 90%, 75% and 50%. Each: its score, the share kept, the share likely
    misidentified (None without blanks)."""
    c = about.get("certainty")
    if not c or not c.get("curve"):
        return []
    curve = c["curve"]
    score, kept, wrong = curve[0]
    out = [{"score": None, "kept": 1.0, "misidentified": wrong}]
    if c.get("quality"):  # a quality's own steps (Phred: Q >= 20, Q >= 30)
        return out + [dict(q) for q in c["quality"]["choices"]]
    if wrong is not None:
        for target in MISIDENTIFIED:
            if target >= wrong:
                continue
            hit = next((p for p in curve if p[2] is not None and p[2] <= target), None)
            if hit and all(o["score"] != hit[0] for o in out):
                out.append({"score": hit[0], "kept": hit[1], "misidentified": hit[2]})
    else:
        for share in (0.9, 0.75, 0.5):
            hit = next((p for p in curve if p[1] <= share), None)
            if hit and all(o["score"] != hit[0] for o in out):
                out.append({"score": hit[0], "kept": hit[1], "misidentified": None})
    return out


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
        scored = self.folder / "score.npy"
        self.score = np.load(scored, mmap_mode="r") if scored.exists() else None
        self.runs_cell = np.load(self.folder / "runs_cell.npy")
        self.runs_gene = np.load(self.folder / "runs_gene.npy")
        self.runs_start = np.load(self.folder / "runs_start.npy")
        self.runs_len = np.load(self.folder / "runs_len.npy")
        # zoomed out: a gene's share at each level, and the stride of all transcripts
        self._shares: dict[tuple[int, int], float] = {}
        self._steps: dict[int, int] = {}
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
        self.cell_x, self.cell_y = cells % self.cols, cells // self.cols
        self.cell_rows = np.column_stack([self.runs_start[first],
                                          self.runs_start[last] + self.runs_len[last]])
        self.held_cells = held

    def observed_genes(self) -> set[str]:
        """The genes the section has transcripts of."""
        got = getattr(self, "_observed", None)
        if got is None:
            got = self._observed = {n for n, t in zip(self.names, self.totals, strict=True) if t}
        return got

    def name_array(self) -> np.ndarray:
        """The genes' names by number, as an array (to name many transcripts at once)."""
        got = getattr(self, "_name_array", None)
        if got is None:
            got = self._name_array = np.asarray(self.names, dtype=object)
        return got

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

    def share(self, g: int, level: int) -> float:
        """The share of gene ``g`` a tile of ``level`` shows: the same in every tile of the
        level, ``GENE_CAP`` in its densest one (all of them at full resolution)."""
        if level == 0:
            return 1.0
        got = self._shares.get((g, level))
        if got is None:
            runs = self.by_gene[self.gene_starts[g]:self.gene_starts[g + 1]]
            cells = self.runs_cell[runs].astype(np.int64)
            lc = math.ceil(self.cols / 2 ** level)
            tiles = (cells // self.cols >> level) * lc + (cells % self.cols >> level)
            densest = float(np.bincount(tiles, weights=self.runs_len[runs]).max()) \
                if len(runs) else 0.0
            got = 1.0 if densest <= GENE_CAP else GENE_CAP / densest
            self._shares[(g, level)] = got
        return got

    def step(self, level: int) -> int:
        """All transcripts at ``level``: every n-th row, the same n in every tile of it."""
        got = self._steps.get(level)
        if got is None:
            span = 2 ** level
            h = self.held_cells
            padded = np.zeros((math.ceil(self.rows / span) * span,
                               math.ceil(self.cols / span) * span))
            padded[:self.rows, :self.cols] = h
            densest = padded.reshape(padded.shape[0] // span, span, padded.shape[1] // span,
                                     span).sum(axis=(1, 3)).max()
            got = 1 if level == 0 else max(1, math.ceil(densest / ALL_CAP))
            self._steps[level] = got
        return got

    def _gene_runs(self, g: int, block: tuple[int, int, int, int]) -> np.ndarray:
        """A gene's runs in a block of cells (their numbers in the run table)."""
        runs = self.by_gene[self.gene_starts[g]:self.gene_starts[g + 1]]
        cells = self.runs_cell[runs]
        cx, cy = cells % self.cols, cells // self.cols
        x0, x1, y0, y1 = block
        return runs[(cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)]

    def tile(self, level: int, tx: int, ty: int, genes: Sequence[int] | None,
             zrange: tuple[float, float] | None = None,
             score: float | None = None) -> TilePoints:
        """A tile's transcripts of ``genes`` (None: all of them). At full resolution (level 0)
        every one; zoomed out, of each gene its share at that level (``share``), of all every
        n-th (``step``): the same in every tile, so that tiles meet without an edge. Of those,
        the ones in ``zrange`` (planes) and at or above ``score`` (certainty)."""
        keep = (zrange, score)
        if genes is None:
            return self._all_tile(level, tx, ty, keep)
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
            share = self.share(g, level)
            if share >= 1.0:
                take = self.runs_len[mine].astype(np.int64)
            else:  # rounded up or down at random: as many as the share, on average
                take = np.floor(self.runs_len[mine] * share + _unit(mine)).astype(np.int64)
            starts.append(self.runs_start[mine])
            takes.append(take)
            counts[g] = (int(take.sum()), total)
        return self._points(_ranges(starts, takes), counts, keep)

    def within(self, bounds: tuple[float, float, float, float],
               zrange: tuple[float, float] | None = None,
               score: float | None = None) -> TilePoints:
        """Every transcript in a rectangle of project pixels (x0, y0, x1, y1), of all genes,
        in the planes and at the certainty asked for: the full-resolution tiles it touches,
        read whole, then cut to it. For counting what lies in a shape (the genes of a cell),
        not for drawing: nothing is sampled."""
        x0, y0, x1, y1 = (float(v) for v in bounds)
        c0, c1 = max(0, int(x0 // TILE)), min(self.cols, int(x1 // TILE) + 1)
        r0, r1 = max(0, int(y0 // TILE)), min(self.rows, int(y1 // TILE) + 1)
        empty = np.empty(0, dtype=np.int64)
        if c0 >= c1 or r0 >= r1:
            return self._points(empty, {}, (zrange, score))
        inside = ((self.cell_x >= c0) & (self.cell_x < c1)
                  & (self.cell_y >= r0) & (self.cell_y < r1))
        rows = self.cell_rows[inside]
        index = (_ranges([rows[:, 0]], [(rows[:, 1] - rows[:, 0]).astype(np.int64)])
                 if len(rows) else empty)
        p = self._points(index, {}, (zrange, score))
        keep = (p.x >= x0) & (p.x <= x1) & (p.y >= y0) & (p.y <= y1)
        return TilePoints(p.x[keep], p.y[keep], p.z[keep], p.gene[keep], {},
                          (int(keep.sum()), 0))

    def _points(self, index: np.ndarray, counts: dict[int, tuple[int, int]],
                keep: tuple[tuple[float, float] | None, float | None],
                held: int | None = None) -> TilePoints:
        """The rows' points, of those in the planes and certainty asked for; how many of each
        gene it shows (of how many the tile holds), of all (of ``held``)."""
        zrange, score = keep
        c = self.columns
        x, y, z, g = (np.asarray(c[k][index]) for k in ("x", "y", "z", "gene"))
        mask = None
        if zrange is not None and len(z):
            mask = (z >= zrange[0]) & (z <= zrange[1])
        if score is not None and self.score is not None and len(z):
            least = math.ceil(min(max(score, 0.0), 1.0) * SCORE_STEPS - 1e-6)
            above = np.asarray(self.score[index]) >= least
            mask = above if mask is None else mask & above
        if mask is not None:
            x, y, z, g = x[mask], y[mask], z[mask], g[mask]
            if counts:
                shown = np.bincount(g, minlength=max(counts) + 1)
                counts = {k: (int(shown[k]), total) for k, (_, total) in counts.items()}
        return TilePoints(x, y, z, g, counts, (len(x), held) if held is not None else (0, 0))

    def _all_tile(self, level: int, tx: int, ty: int,
                  keep: tuple[tuple[float, float] | None, float | None]) -> TilePoints:
        block = self._block(level, tx, ty)
        empty = np.empty(0, dtype=np.int64)
        if block is None:
            return self._points(empty, {}, keep)
        held = self.held_in(level, tx, ty)
        x0, x1, y0, y1 = block
        inside = ((self.cell_x >= x0) & (self.cell_x < x1)
                  & (self.cell_y >= y0) & (self.cell_y < y1))
        rows = self.cell_rows[inside]
        if not len(rows):
            return self._points(empty, {}, keep, held)
        step = self.step(level)
        # every step-th row of each cell, from a place of its own in the first step (a cell
        # with fewer rows than the step shows one of them as often as it should, on average)
        first = rows[:, 0] + np.floor(_unit(self.cell_ids[inside], 1) * step).astype(np.int64)
        n = np.maximum(0, -(-(rows[:, 1] - first) // step))
        start = np.cumsum(n) - n
        index = (np.repeat(first, n)
                 + (np.arange(int(n.sum()), dtype=np.int64) - np.repeat(start, n)) * step)
        return self._points(index, {}, keep, held)


def _unit(ids: np.ndarray, salt: int = 0) -> np.ndarray:
    """A number in [0, 1) for each id, the same each time (Fibonacci hashing)."""
    h = (ids.astype(np.uint64) + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
    return (h >> np.uint64(40)).astype(np.float64) / float(2 ** 24)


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
