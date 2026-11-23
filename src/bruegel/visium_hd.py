from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

SUPPORTED_BIN_SIZES_UM = (2, 8, 16)
POSITION_COLUMNS = (
    "barcode",
    "in_tissue",
    "array_row",
    "array_col",
    "pxl_row_in_fullres",
    "pxl_col_in_fullres",
)


def read_10x_h5(path: str | Path) -> tuple[sparse.csr_matrix, tuple[str, ...], pd.DataFrame]:
    """Read a 10x feature-by-barcode H5 matrix without densifying it."""

    with h5py.File(path, "r") as handle:
        if "matrix" not in handle:
            raise ValueError("10x H5 file has no 'matrix' group")
        matrix = handle["matrix"]
        required = {"data", "indices", "indptr", "shape", "barcodes", "features"}
        missing = required.difference(matrix)
        if missing:
            raise ValueError(f"10x H5 matrix is missing datasets: {sorted(missing)}")
        shape = tuple(int(value) for value in matrix["shape"][:])
        if len(shape) != 2:
            raise ValueError("10x H5 matrix shape must have two dimensions")
        feature_by_barcode = sparse.csc_matrix(
            (matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]),
            shape=shape,
        )
        counts = _canonical_counts(feature_by_barcode.T)
        barcodes = tuple(_decode(value) for value in matrix["barcodes"][:])
        if len(barcodes) != counts.shape[0] or len(set(barcodes)) != len(barcodes):
            raise ValueError("10x H5 barcodes are missing, duplicated, or inconsistent with matrix shape")

        feature_group = matrix["features"]
        if "id" not in feature_group:
            raise ValueError("10x H5 features have no 'id' dataset")
        ids = [_decode(value) for value in feature_group["id"][:]]
        names = (
            [_decode(value) for value in feature_group["name"][:]]
            if "name" in feature_group
            else ids.copy()
        )
        feature_types = (
            [_decode(value) for value in feature_group["feature_type"][:]]
            if "feature_type" in feature_group
            else ["Gene Expression"] * len(ids)
        )
        if not (len(ids) == len(names) == len(feature_types) == counts.shape[1]):
            raise ValueError("10x H5 feature metadata is inconsistent with matrix shape")
        features = pd.DataFrame(
            {"ensembl_id": ids, "symbol": names, "feature_type": feature_types}
        )
    return counts, barcodes, features


def collapse_gene_symbols(
    counts: sparse.spmatrix,
    features: pd.DataFrame,
    *,
    feature_type: str | None = None,
) -> tuple[sparse.csr_matrix, pd.DataFrame]:
    """Optionally filter features, then sum duplicate symbols without overflow."""

    required = {"ensembl_id", "symbol"}
    if not required.issubset(features):
        raise ValueError(f"features must contain columns {sorted(required)}")
    if counts.shape[1] != len(features):
        raise ValueError("Feature metadata length does not match count matrix")
    if feature_type is not None:
        if not isinstance(feature_type, str) or not feature_type:
            raise ValueError("feature_type must be a non-empty string or None")
        if "feature_type" not in features:
            raise ValueError("features must contain 'feature_type' when filtering")
        retained = features["feature_type"].astype(str).eq(feature_type).to_numpy()
        if not retained.any():
            raise ValueError(f"No features have feature_type {feature_type!r}")
        counts = counts[:, retained]
        features = features.loc[retained].copy()

    counts = _canonical_counts(counts)

    if features["symbol"].isna().any():
        raise ValueError("10x feature symbols must be non-empty")
    symbols = features["symbol"].astype(str).tolist()
    symbol_index: dict[str, int] = {}
    grouped_ids: dict[str, list[str]] = defaultdict(list)
    grouped_types: dict[str, list[str]] = defaultdict(list)
    inverse = np.empty(len(symbols), dtype=np.int64)
    feature_types = features.get("feature_type", pd.Series("Gene Expression", index=features.index))
    for index, (symbol, feature_id, row_type) in enumerate(
        zip(symbols, features["ensembl_id"].astype(str), feature_types.astype(str), strict=True)
    ):
        if not symbol.strip():
            raise ValueError("10x feature symbols must be non-empty")
        inverse[index] = symbol_index.setdefault(symbol, len(symbol_index))
        grouped_ids[symbol].append(feature_id)
        if row_type not in grouped_types[symbol]:
            grouped_types[symbol].append(row_type)

    projection = sparse.csr_matrix(
        (
            np.ones(len(symbols), dtype=np.int64),
            (np.arange(len(symbols), dtype=np.int64), inverse),
        ),
        shape=(len(symbols), len(symbol_index)),
    )
    if counts.nnz:
        max_count = int(counts.data.max())
        if max_count and counts.shape[1] > np.iinfo(np.int64).max // max_count:
            raise OverflowError("Duplicate-symbol sums could exceed int64")
    collapsed = _canonical_counts(counts.astype(np.int64) @ projection)
    ordered_symbols = tuple(symbol_index)
    var = pd.DataFrame(
        {
            "symbol": ordered_symbols,
            "ensembl_ids": [";".join(grouped_ids[symbol]) for symbol in ordered_symbols],
            "n_ensembl_ids": [len(grouped_ids[symbol]) for symbol in ordered_symbols],
            "feature_types": [";".join(grouped_types[symbol]) for symbol in ordered_symbols],
        },
        index=pd.Index(ordered_symbols, name="gene_id"),
    )
    return collapsed, var


def read_tissue_positions(path: str | Path) -> pd.DataFrame:
    """Read a Space Ranger tissue_positions parquet or CSV table."""

    path = Path(path)
    if path.suffix.lower() == ".parquet":
        positions = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        positions = pd.read_csv(path)
        if not set(POSITION_COLUMNS).issubset(positions.columns):
            positions = pd.read_csv(path, header=None, names=POSITION_COLUMNS)
    else:
        raise ValueError("tissue positions must be a .parquet or .csv file")
    missing = set(POSITION_COLUMNS).difference(positions.columns)
    if missing:
        raise ValueError(f"Tissue positions are missing columns: {sorted(missing)}")
    positions = positions.loc[:, POSITION_COLUMNS].copy()
    positions["barcode"] = positions["barcode"].astype(str)
    if positions["barcode"].duplicated().any():
        raise ValueError("Tissue position barcodes must be unique")
    positions["in_tissue"] = _parse_in_tissue(positions["in_tissue"])
    for column in ("array_row", "array_col"):
        values = pd.to_numeric(positions[column], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{column} must contain finite integers")
        positions[column] = values.astype(np.int64)
    for column in ("pxl_row_in_fullres", "pxl_col_in_fullres"):
        values = pd.to_numeric(positions[column], errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} must contain finite coordinates")
        positions[column] = values
    return positions.set_index("barcode", verify_integrity=True)


def align_tissue_positions(
    positions: pd.DataFrame,
    barcodes: tuple[str, ...],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Align positions to matrix barcode order and select in-tissue rows."""

    missing = pd.Index(barcodes).difference(positions.index)
    if len(missing):
        raise ValueError(f"{len(missing)} matrix barcodes have no tissue position")
    aligned = positions.loc[list(barcodes)].copy()
    retained = aligned["in_tissue"].to_numpy(dtype=bool)
    if not retained.any():
        raise ValueError("No in-tissue matrix barcodes remain")
    return aligned.loc[retained].copy(), retained


def load_visium_hd(
    matrix_path: str | Path,
    positions_path: str | Path,
    *,
    bin_size_um: int | None = None,
    gene_expression_only: bool = True,
) -> ad.AnnData:
    """Load 2, 8, or 16 um Visium HD bins into a canonical sparse AnnData.

    Raw counts are stored exactly once in ``layers['counts']`` as sorted CSR
    integers; ``X`` and ``raw`` remain unset. Counts use int32 when possible and
    int64 when duplicate-symbol sums exceed the int32 range. By default, only
    features whose type is exactly ``Gene Expression`` are retained.

    ``obsm['spatial']`` and ``obsm['spaceranger_fullres_pixels']`` contain
    Space Ranger full-resolution image ``(x, y)`` pixel centers. These are image
    coordinates, not micrometers. ``obsm['spatial_um']`` contains idealized
    physical ``(x, y)`` bin centers derived from array column/row indices.
    """

    if not isinstance(gene_expression_only, bool):
        raise TypeError("gene_expression_only must be boolean")
    bin_size_um = _resolve_bin_size(bin_size_um, matrix_path, positions_path)
    counts, barcodes, features = read_10x_h5(matrix_path)
    positions = read_tissue_positions(positions_path)
    obs, retained = align_tissue_positions(positions, barcodes)
    feature_type = "Gene Expression" if gene_expression_only else None
    counts, var = collapse_gene_symbols(
        counts[retained], features, feature_type=feature_type
    )
    obs.index = pd.Index(obs.index.astype(str), name="spatial_bin_id")
    obs["total_counts"] = np.asarray(counts.sum(axis=1, dtype=np.int64)).ravel()

    pixels = obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
    spatial_um = np.column_stack(
        (
            (obs["array_col"].to_numpy(dtype=np.float64) + 0.5) * bin_size_um,
            (obs["array_row"].to_numpy(dtype=np.float64) + 0.5) * bin_size_um,
        )
    )
    adata = ad.AnnData(X=None, obs=obs, var=var)
    adata.layers["counts"] = counts
    adata.obsm["spatial"] = pixels
    adata.obsm["spaceranger_fullres_pixels"] = pixels.copy()
    adata.obsm["spatial_um"] = spatial_um
    adata.uns["bin_size_um"] = bin_size_um
    area = capture_area_xy(positions)
    if area is not None:
        adata.uns["capture_area_xy"] = area
    adata.uns["count_semantics"] = "raw non-negative integer molecules"
    adata.uns["feature_type_filter"] = feature_type
    adata.uns["coordinate_semantics"] = {
        "spatial": "Space Ranger full-resolution image pixels in (x, y) order",
        "spaceranger_fullres_pixels": (
            "Space Ranger full-resolution image pixels in (x, y) order"
        ),
        "spatial_um": "idealized bin-center micrometers in (x, y) order",
    }
    return adata


def capture_area_xy(positions: pd.DataFrame) -> np.ndarray | None:
    """The corners of the capture area in full-resolution image pixels, (x, y), clockwise:
    the grid of every bin Space Ranger lists (in tissue or not), half a bin beyond the
    outermost centres. None when the positions do not fit one grid."""
    needed = {"array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"}
    if not needed <= set(positions.columns) or len(positions) < 3:
        return None
    col = positions["array_col"].to_numpy(np.float64)
    row = positions["array_row"].to_numpy(np.float64)
    pixels = positions[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(np.float64)
    design = np.column_stack([col, row, np.ones_like(col)])
    transform, *_ = np.linalg.lstsq(design, pixels, rcond=None)
    if np.abs(design @ transform - pixels).max() > 2.0:
        return None
    c0, c1, r0, r1 = col.min() - 0.5, col.max() + 0.5, row.min() - 0.5, row.max() + 0.5
    corners = np.array([[c0, r0, 1.0], [c1, r0, 1.0], [c1, r1, 1.0], [c0, r1, 1.0]])
    return corners @ transform


def _canonical_counts(matrix: sparse.spmatrix) -> sparse.csr_matrix:
    counts = matrix.tocsr(copy=True)
    data = counts.data
    if data.size:
        if np.issubdtype(data.dtype, np.integer):
            if np.issubdtype(data.dtype, np.signedinteger) and np.min(data) < 0:
                raise ValueError("10x counts must be non-negative integers")
            if int(np.max(data)) > np.iinfo(np.int64).max:
                raise OverflowError("10x counts exceed the int64 range")
        else:
            numeric = data.astype(np.float64)
            if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
                raise ValueError("10x counts must be finite integers")
            if np.min(numeric) < 0:
                raise ValueError("10x counts must be non-negative integers")
            if np.max(numeric) >= 2**63:
                raise OverflowError("10x counts exceed the int64 range")

        max_count = int(np.max(data))
        if max_count and counts.nnz > np.iinfo(np.int64).max // max_count:
            raise OverflowError("Canonicalizing sparse duplicates could exceed int64")
    counts = counts.astype(np.int64)
    counts.sum_duplicates()
    counts.sort_indices()
    data = counts.data
    dtype = np.int32 if not data.size or int(np.max(data)) <= np.iinfo(np.int32).max else np.int64
    counts = counts.astype(dtype)
    counts.eliminate_zeros()
    counts.sort_indices()
    return counts


def _parse_in_tissue(values: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(values):
        return values.to_numpy(dtype=bool)
    normalized = values.astype(str).str.strip().str.lower()
    mapping = {"0": False, "1": True, "false": False, "true": True}
    if not normalized.isin(mapping).all():
        raise ValueError("in_tissue must contain only true/false or 0/1")
    return normalized.map(mapping).to_numpy(dtype=bool)


def _resolve_bin_size(bin_size_um: int | None, *paths: str | Path) -> int:
    if bin_size_um is None:
        matches = {
            int(match)
            for path in paths
            for match in re.findall(
                r"(?<!\d)(?:square_)?0*(2|8|16)um(?!\d)",
                str(path),
                flags=re.IGNORECASE,
            )
        }
        if len(matches) != 1:
            raise ValueError("bin_size_um must be supplied when it cannot be inferred from paths")
        bin_size_um = matches.pop()
    if isinstance(bin_size_um, bool) or bin_size_um not in SUPPORTED_BIN_SIZES_UM:
        raise ValueError(f"bin_size_um must be one of {SUPPORTED_BIN_SIZES_UM}")
    return int(bin_size_um)


def _decode(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)
