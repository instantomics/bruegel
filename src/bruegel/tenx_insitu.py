"""10x Genomics' in situ outputs (Atera; Xenium's are alike) as Bruegel's indexes take them.

An outs folder holds, among others:

- ``transcripts.zarr.zip``: every decoded transcript, in a few large grid squares
  (``grid/<i>,<j>/``): its position in µm (``location``: x, y, z), its codeword
  (``codeword_identity``), whose gene the top's ``codeword_gene_mapping`` names, its calibrated
  quality (``quality_score``, a Phred score), the cell it was assigned to (``cell_id``);
  ``gene_category`` says which genes are genes and which are controls;
- ``cells.zarr.zip``: 10x's segmentation (``polygon_sets``: 0 the nuclei, 1 the cells; each
  outline up to 25 vertices in µm, its cell by ``cell_index``) with the cells' ids
  (``cell_id``, two numbers: a prefix and the dataset's suffix);
- ``cell_feature_matrix.zarr.zip``: an AnnData (zarr) of the cells' counts, with 10x's clusters
  and labels (``obs``) and embeddings (``obsm``, ``X_umap``); ``csc_cell_feature_matrix`` the
  same counts by gene;
- ``morphology_2d/ch000*.ome.tif``: the stains, ``morphology_3d`` the DAPI z-stack;
- ``experiment.spatial``: the run's description, with the images' pixel size.

Functions here read them without unpacking the zarr zips, and give what Bruegel's indexes
build from: batches of transcripts (``transcript_batches``), the outlines as a GeoParquet table
(``write_cells``), the clusters and labels as tables of types and the embeddings as tables of
positions (``write_cell_tables``), all with the cells' ids as 10x writes them
(``aaaabcde-1``).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .transcript_index import TranscriptBatch

TRANSCRIPTS = "transcripts.zarr.zip"
CELLS = "cells.zarr.zip"
MATRIX = "cell_feature_matrix.zarr.zip"
EXPERIMENT = "experiment.spatial"
#: the stains of ``morphology_2d``, by file name; a stain's own name follows ``chNNNN_``
MORPHOLOGY = "morphology_2d"
#: a transcript's quality as the index's certainty (0 to 1): its Phred score over this, and
#: the certainties offered: Q 20 (1 in 100 wrong, by the score) and Q 30 (1 in 1,000)
QUALITY_SCALE = 60.0
QUALITY = {"name": "Q", "scale": QUALITY_SCALE, "steps": [20, 30]}
#: the polygon sets of ``cells.zarr.zip``
NUCLEUS, CELL = 0, 1


def open_zip(path: str | Path):
    """A zarr store packed in a zip (10x's ``*.zarr.zip``), opened to read."""
    import zarr
    from zarr.storage import ZipStore

    return zarr.open_group(ZipStore(str(path), mode="r"), mode="r")


def read_experiment(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pixel_size_um(experiment: dict[str, Any]) -> float:
    """The morphology images' pixel size, µm (``experiment.spatial``'s ``pixel_size``)."""
    for key in ("pixel_size", "pixel_size_um", "morphology_pixel_size"):
        if isinstance(experiment.get(key), (int, float)) and experiment[key] > 0:
            return float(experiment[key])
    raise ValueError("experiment.spatial says no pixel size")


def cell_ids(pairs: np.ndarray) -> np.ndarray:
    """10x's cell ids as it writes them: the prefix (a 32-bit number) as eight letters, its
    hexadecimal digits each a letter from ``a`` (0) to ``p`` (15), then ``-`` and the
    dataset's suffix (``aaaabcde-1``)."""
    pairs = np.asarray(pairs, dtype=np.uint64)
    prefix, suffix = pairs[:, 0], pairs[:, 1]
    letters = np.stack([((prefix >> np.uint64(4 * (7 - k))) & np.uint64(15)).astype(np.uint8)
                        for k in range(8)], axis=1) + ord("a")
    words = letters.view("S8").ravel().astype(str)
    return np.char.add(np.char.add(words, "-"), suffix.astype(str))


def _attrs(node: Any) -> dict[str, Any]:
    return dict(node.attrs)


def _text(values: Any) -> np.ndarray:
    """Strings of a zarr array (zarr 3 reads them as numpy's StringDType) as plain ``str``."""
    return np.asarray(values).astype(object).astype(str)


def gene_names(path: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Of a transcripts store: its genes' names, which are genes (not controls) and which
    are negative-control codewords (the blanks that say how many are misread)."""
    root = open_zip(path)
    attrs = _attrs(root)
    names = next((attrs[k] for k in ("gene_names", "feature_names", "genes") if k in attrs),
                 None)
    if names is None:
        raise ValueError(f"{Path(path).name}: no gene names (it has {', '.join(attrs)})")
    categories = np.asarray(root["gene_category"][:], dtype=bool)
    columns = _attrs(root["gene_category"]).get("column_names") or []
    is_gene = categories[:, columns.index("is_gene")] if "is_gene" in columns \
        else np.ones(len(names), dtype=bool)
    control = (categories[:, columns.index("is_negative_control_codeword")]
               if "is_negative_control_codeword" in columns else np.zeros(len(names), bool))
    return [str(n) for n in names], is_gene, control


def transcript_batches(path: str | Path, *, keep_controls: bool = True,
                       z_step: float = 1.0) -> tuple[Iterator[TranscriptBatch], set[str]]:
    """The transcripts of a store as batches (a grid square each, cut in parts), positions in
    µm, the plane as ``z`` in steps of ``z_step`` µm, the quality as a score from 0 to 1
    (``QUALITY_SCALE``). Only genes' transcripts and, with ``keep_controls``, the negative
    control codewords' (for the certainty: their names are returned as the blanks)."""
    root = open_zip(path)
    names, is_gene, control = gene_names(path)
    mapping = np.asarray(_attrs(root)["codeword_gene_mapping"], dtype=np.int64)
    wanted = is_gene | (control if keep_controls else False)
    blanks = {names[i] for i in np.flatnonzero(control)} if keep_controls else set()
    # the genes kept, numbered anew (the others: -1), so the index names no gene it lacks
    kept = np.flatnonzero(wanted)
    renumber = np.full(len(names) + 1, -1, dtype=np.int64)
    renumber[kept] = np.arange(len(kept))
    kept_names = [names[i] for i in kept]
    mapping = np.where((mapping >= 0) & (mapping < len(names)), mapping, len(names))
    mapping = renumber[mapping]
    grid = root["grid"]
    squares = sorted(grid.group_keys()) if hasattr(grid, "group_keys") else sorted(grid)

    def batches() -> Iterator[TranscriptBatch]:
        for square in squares:
            node = grid[square]
            if "location" not in node:
                continue
            location = node["location"]
            n = location.shape[0]
            step = 20_000_000
            for start in range(0, n, step):
                stop = min(n, start + step)
                xyz = np.asarray(location[start:stop])
                codeword = np.asarray(node["codeword_identity"][start:stop]).ravel()
                gene = mapping[codeword]
                ok = gene >= 0
                quality = np.asarray(node["quality_score"][start:stop], dtype=np.float32).ravel()
                yield TranscriptBatch(
                    x=xyz[ok, 0], y=xyz[ok, 1], gene=gene[ok], names=kept_names,
                    z=np.round(xyz[ok, 2] / z_step) * z_step,
                    score=np.clip(quality[ok] / QUALITY_SCALE, 0, 1))

    return batches(), blanks


def write_cells(path: str | Path, destination: str | Path, *, polygons: int = CELL) -> int:
    """10x's outlines (``polygons``: ``CELL`` or ``NUCLEUS``) as a GeoParquet table of WKB in µm
    with each cell's id (``cell_id``) at ``destination``. How many."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import shapely

    root = open_zip(path)
    ids = cell_ids(np.asarray(root["cell_id"][:]))
    sets = root["polygon_sets"][str(polygons)]
    vertices = np.asarray(sets["vertices"][:], dtype=np.float64)
    count = np.asarray(sets["num_vertices"][:], dtype=np.int64)
    owner = np.asarray(sets["cell_index"][:], dtype=np.int64)
    # num_vertices counts the points (Atera: up to 25 in a row of 50 numbers); a file whose
    # counts exceed the points a row holds counts the numbers
    points = count // 2 if count.max(initial=0) > vertices.shape[1] // 2 else count
    xy = vertices.reshape(len(vertices), -1, 2)
    rings = [xy[i, : points[i]] for i in range(len(xy))]
    keep = np.asarray([len(r) >= 3 for r in rings])
    geoms = shapely.polygons([shapely.linearrings(r) for r, k in zip(rings, keep) if k])
    table = pa.table({"cell_id": ids[owner[keep]], "geometry": shapely.to_wkb(geoms)})
    meta = {b"geo": json.dumps({"version": "1.0.0", "primary_column": "geometry", "columns": {
        "geometry": {"encoding": "WKB", "geometry_types": ["Polygon"]}}}).encode()}
    pq.write_table(table.replace_schema_metadata(meta), str(destination), compression="zstd")
    return int(keep.sum())


#: obs columns of a matrix that are not types (numbers of a cell, its ids)
_NOT_TYPES = {"barcode", "cell_id", "filtered"}


def _obs_column(group: Any) -> np.ndarray:
    """An AnnData obs column as values: a categorical's labels, else its array."""
    if hasattr(group, "keys") and "codes" in group and "categories" in group:
        codes = np.asarray(group["codes"][:], dtype=np.int64)
        categories = _text(group["categories"][:])
        out = np.where(codes >= 0, categories[np.clip(codes, 0, None)], "")
        return out
    values = np.asarray(group[:])
    return _text(values) if values.dtype.kind in "OTU" else values


def write_cell_tables(path: str | Path, destination: str | Path) -> dict[str, Any]:
    """Of a cell-feature matrix (AnnData in a zarr zip): each categorical column of its cells
    (10x's clusters and labels) as a table of types, ``types/<column>.parquet`` (``cell_id``
    and the column), and each two-column embedding (``X_umap``) as a table of positions,
    ``embeddings/<name>.parquet`` (``cell_id``, ``x``, ``y``), under ``destination``. What it
    wrote: types and embeddings by name, with their categories and how many cells."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    destination = Path(destination)
    root = open_zip(path)
    obs = root["obs"]
    ids = _text(obs["barcode"][:]) if "barcode" in obs else _text(obs["cell_id"][:])
    out: dict[str, Any] = {"types": {}, "embeddings": {}, "cells": int(len(ids))}
    (destination / "types").mkdir(parents=True, exist_ok=True)
    (destination / "embeddings").mkdir(parents=True, exist_ok=True)
    for name in sorted(obs.group_keys()):
        if name in _NOT_TYPES:
            continue
        values = _obs_column(obs[name])
        labels = sorted({v for v in values.tolist() if v != ""})
        target = destination / "types" / f"{name}.parquet"
        pq.write_table(pa.table({"cell_id": ids, name: values}), str(target))
        out["types"][name] = {"path": f"types/{name}.parquet", "column": name,
                              "categories": len(labels)}
    obsm = root["obsm"] if "obsm" in root else None
    for name in sorted(obsm.array_keys()) if obsm is not None else []:
        values = np.asarray(obsm[name][:], dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 2:
            continue  # PCA and the like: not a picture
        short = name.removeprefix("X_")
        target = destination / "embeddings" / f"{short}.parquet"
        pq.write_table(pa.table({"cell_id": ids, "x": values[:, 0], "y": values[:, 1]}),
                       str(target))
        out["embeddings"][short] = {"path": f"embeddings/{short}.parquet", "cells": int(len(ids))}
    return out
