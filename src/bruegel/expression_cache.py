from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ._zarr import create_array, open_group_v2

_CACHE_SCHEMA_VERSION = 2
#: what a cache's values are, by ``normalization``
NORMALIZATIONS = {
    "library_size": "log1p(count / library_size * target_sum)",
    "none": "log1p(count)",
}


def build_expression_cache(
    source_h5ad: str | Path,
    destination: str | Path,
    *,
    layer: str = "counts",
    coordinates_obsm: str,
    coordinate_order: Literal["x_y", "y_x"] = "x_y",
    feature_id_column: str | None = None,
    feature_symbol_column: str | None = None,
    target_sum: float = 10_000,
    normalization: Literal["library_size", "none"] = "library_size",
    force: bool = False,
) -> Path:
    """Build an immutable, runtime-safe sparse expression cache from an H5AD file.

    ``normalization``: ``library_size`` stores log1p(count / library_size * target_sum), for
    bins of many counts (Visium HD's 8 and 16 um); ``none`` stores log1p(count), for bins of a
    few counts (2 um), where one count over a tiny library would look like a peak."""

    source = Path(source_h5ad).resolve(strict=True)
    destination = Path(destination).resolve(strict=False)
    if not source.is_file():
        raise ValueError(f"source_h5ad is not a file: {source}")
    if not layer:
        raise ValueError("layer must be non-empty")
    if not coordinates_obsm:
        raise ValueError("coordinates_obsm must be non-empty")
    if coordinate_order not in {"x_y", "y_x"}:
        raise ValueError("coordinate_order must be 'x_y' or 'y_x'")
    if not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError("target_sum must be finite and positive")
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {', '.join(NORMALIZATIONS)}")

    parameters = {
        "layer": layer,
        "coordinates_obsm": coordinates_obsm,
        "coordinate_order": coordinate_order,
        "feature_id_column": feature_id_column,
        "feature_symbol_column": feature_symbol_column,
        "target_sum": float(target_sum),
        "normalization": NORMALIZATIONS[normalization],
    }
    source_sha256 = _sha256_file(source)
    existing = _read_completion(destination)
    if existing is not None:
        same_input = (
            existing.get("schema_version") == _CACHE_SCHEMA_VERSION
            and existing.get("source_sha256") == source_sha256
            and existing.get("parameters") == parameters
            and _cache_files_exist(destination)
        )
        if same_input:
            return destination
        if not force:
            raise ValueError(
                f"expression cache already exists with a different identity: {destination}"
            )
    elif destination.exists() and not force:
        raise ValueError(f"expression cache destination is incomplete: {destination}")

    matrix, coordinates_yx, feature_ids, feature_symbols, obs_names, var_names = _read_h5ad(
        source,
        layer=layer,
        coordinates_obsm=coordinates_obsm,
        coordinate_order=coordinate_order,
        feature_id_column=feature_id_column,
        feature_symbol_column=feature_symbol_column,
        target_sum=float(target_sum) if normalization == "library_size" else None,
    )
    if _sha256_file(source) != source_sha256:
        raise RuntimeError(f"source_h5ad changed while the cache was being built: {source}")

    completion = {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "source_sha256": source_sha256,
        "ordered_observation_hash": _ordered_string_hash(obs_names),
        "ordered_feature_hash": _ordered_string_hash(var_names),
        "parameters": parameters,
        **({"capture_area_xy": area} if (area := _capture_area(source)) else {}),
        "dimensions": {
            "observations": int(matrix.shape[0]),
            "features": int(matrix.shape[1]),
            "nonzero": int(matrix.nnz),
        },
        "output_metadata": {
            "format": "bruegel-expression-cache",
            "zarr_format": 2,
            "coordinates_yx": {"shape": list(coordinates_yx.shape), "dtype": "float32"},
            "matrix": {
                "format": "csc",
                "data_dtype": "float32",
                "index_dtype": str(matrix.indices.dtype),
                "indptr_dtype": str(matrix.indptr.dtype),
            },
            "features_columns": [
                "feature_index",
                "feature_id",
                *(["feature_symbol"] if feature_symbols is not None else []),
                "nonzero_count",
                "positive_q99",
                "maximum",
            ],
        },
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(f".{destination.name}.{secrets.token_hex(8)}.staged")
    backup = destination.with_name(f".{destination.name}.{secrets.token_hex(8)}.replaced")
    try:
        _write_cache(
            staging,
            matrix=matrix,
            coordinates_yx=coordinates_yx,
            feature_ids=feature_ids,
            feature_symbols=feature_symbols,
            completion=completion,
        )
        if destination.exists():
            os.replace(destination, backup)
        try:
            os.replace(staging, destination)
        except BaseException:
            if backup.exists() and not destination.exists():
                os.replace(backup, destination)
            raise
        if backup.exists():
            _remove_path(backup)
    finally:
        if staging.exists():
            _remove_path(staging)
        if backup.exists() and destination.exists():
            _remove_path(backup)
    return destination


def _capture_area(source: Path) -> list[list[float]] | None:
    """The capture area's corners the source names (Visium HD: ``uns['capture_area_xy']``,
    image pixels, (x, y)), kept with the cache for the viewer's outline of the slide."""
    import anndata

    adata = anndata.read_h5ad(source, backed="r")
    try:
        area = adata.uns.get("capture_area_xy")
        if area is None:
            return None
        area = np.asarray(area, dtype=np.float64)
        if area.shape != (4, 2) or not np.isfinite(area).all():
            return None
        return [[round(float(x), 2), round(float(y), 2)] for x, y in area]
    finally:
        if getattr(adata, "file", None) is not None:
            adata.file.close()


def _read_h5ad(
    source: Path,
    *,
    layer: str,
    coordinates_obsm: str,
    coordinate_order: str,
    feature_id_column: str | None,
    feature_symbol_column: str | None,
    target_sum: float | None,
) -> tuple[Any, np.ndarray, list[str], list[str] | None, list[str], list[str]]:
    import anndata
    from scipy import sparse

    adata = anndata.read_h5ad(source, backed="r")
    try:
        if layer not in adata.layers:
            raise ValueError(f"H5AD has no layer {layer!r}")
        if coordinates_obsm not in adata.obsm:
            raise ValueError(f"H5AD has no obsm entry {coordinates_obsm!r}")
        raw_matrix = adata.layers[layer]
        if not sparse.issparse(raw_matrix) and hasattr(raw_matrix, "__getitem__"):
            raw_matrix = raw_matrix[:]
        matrix = sparse.csr_matrix(raw_matrix, dtype=np.float32)
        if matrix.shape != adata.shape:
            raise ValueError("expression layer dimensions do not match the H5AD dimensions")
        if matrix.data.size and (not np.all(np.isfinite(matrix.data)) or np.any(matrix.data < 0)):
            raise ValueError("expression counts must be finite and non-negative")
        if target_sum is not None:  # per library_size: else the count itself
            library_sizes = np.asarray(matrix.sum(axis=1)).reshape(-1)
            factors = np.divide(
                target_sum,
                library_sizes,
                out=np.zeros_like(library_sizes, dtype=np.float64),
                where=library_sizes > 0,
            )
            matrix = matrix.multiply(factors[:, None]).tocsr()
        np.log1p(matrix.data, out=matrix.data)
        matrix = matrix.astype(np.float32).tocsc()
        matrix.sort_indices()

        coordinates = np.asarray(adata.obsm[coordinates_obsm], dtype=np.float32)
        if coordinates.shape != (adata.n_obs, 2):
            raise ValueError("expression coordinates must have shape (observations, 2)")
        if not np.all(np.isfinite(coordinates)):
            raise ValueError("expression coordinates must be finite")
        coordinates_yx = coordinates[:, ::-1] if coordinate_order == "x_y" else coordinates.copy()

        feature_ids = _feature_values(adata.var, adata.var_names, feature_id_column, "feature ID")
        feature_symbols = (
            _feature_values(adata.var, adata.var_names, feature_symbol_column, "feature symbol")
            if feature_symbol_column is not None
            else None
        )
        obs_names = [str(value) for value in adata.obs_names]
        var_names = [str(value) for value in adata.var_names]
    finally:
        adata.file.close()
    return matrix, coordinates_yx, feature_ids, feature_symbols, obs_names, var_names


def _feature_values(frame: Any, index: Any, column: str | None, role: str) -> list[str]:
    values = index if column is None else frame[column] if column in frame.columns else None
    if values is None:
        raise ValueError(f"H5AD var has no {role} column {column!r}")
    result = [str(value) for value in values]
    if any(not value for value in result):
        raise ValueError(f"{role}s must be non-empty")
    return result


def _write_cache(
    path: Path,
    *,
    matrix: Any,
    coordinates_yx: np.ndarray,
    feature_ids: list[str],
    feature_symbols: list[str] | None,
    completion: dict[str, Any],
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = open_group_v2(str(path))
    create_array(root,
        "coordinates_yx",
        data=np.asarray(coordinates_yx, dtype="f4"),
        chunks=(min(max(len(coordinates_yx), 1), 65_536), 2),
    )
    for name, values in (
        ("data", matrix.data),
        ("indices", matrix.indices),
        ("indptr", matrix.indptr),
    ):
        values = np.asarray(values)
        create_array(root,
            name,
            data=values,
            chunks=(min(max(len(values), 1), 262_144),),
        )
    columns: dict[str, Any] = {
        "feature_index": pa.array(np.arange(len(feature_ids), dtype=np.int64)),
        "feature_id": pa.array(feature_ids, type=pa.string()),
    }
    if feature_symbols is not None:
        columns["feature_symbol"] = pa.array(feature_symbols, type=pa.string())
    nonzero_count = np.diff(matrix.indptr).astype(np.int64, copy=False)
    positive_q99 = np.ones(len(feature_ids), dtype=np.float32)
    maximum = np.zeros(len(feature_ids), dtype=np.float32)
    for feature_index in range(len(feature_ids)):
        start = int(matrix.indptr[feature_index])
        end = int(matrix.indptr[feature_index + 1])
        values = np.asarray(matrix.data[start:end], dtype=np.float32)
        if len(values):
            positive_q99[feature_index] = max(
                float(np.quantile(values, 0.99)), np.finfo(np.float32).eps
            )
            maximum[feature_index] = float(values.max())
    columns["nonzero_count"] = pa.array(nonzero_count)
    columns["positive_q99"] = pa.array(positive_q99)
    columns["maximum"] = pa.array(maximum)
    pq.write_table(pa.table(columns), path / "features.parquet")
    (path / ".complete.json").write_text(
        json.dumps(completion, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _read_completion(path: Path) -> dict[str, Any] | None:
    completion = path / ".complete.json"
    if not completion.is_file():
        return None
    try:
        payload = json.loads(completion.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _cache_files_exist(path: Path) -> bool:
    return all(
        (path / name).exists()
        for name in (
            ".complete.json",
            ".zgroup",
            "coordinates_yx",
            "data",
            "indices",
            "indptr",
            "features.parquet",
        )
    )


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ordered_string_hash(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


__all__ = ["build_expression_cache"]


@dataclass(frozen=True)
class ExpressionCache:
    """An expression cache as read: its arrays opened (zarr, read on demand), its feature
    table in memory. What the tile server and ``bruegel.view`` draw from."""

    path: Path
    identity: str  # the sha256 of its completion
    completion: dict[str, Any]
    coordinates_yx: Any
    data: Any
    indices: Any
    indptr: Any
    feature_ids: list[str]
    feature_symbols: list[str | None]
    nonzero_counts: np.ndarray
    positive_q99: np.ndarray

    def find(self, name: str) -> int | None:
        """A gene by its symbol or id, whatever the case (a symbol before an id; of names
        given twice, the first)."""
        index = self._names().get(name.strip().casefold())
        return index

    def _names(self) -> dict[str, int]:
        names = self.__dict__.get("_by_name")
        if names is None:
            names = {}
            for index in range(len(self.feature_ids)):
                for value in (self.feature_symbols[index], self.feature_ids[index]):
                    if value:
                        names.setdefault(value.casefold(), index)
            object.__setattr__(self, "_by_name", names)
        return names

    def name(self, index: int) -> str:
        return self.feature_symbols[index] or self.feature_ids[index]

    def column(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """(bins, values) where a gene was counted."""
        start, end = int(self.indptr[index]), int(self.indptr[index + 1])
        return (np.asarray(self.indices[start:end], dtype=np.int64),
                np.asarray(self.data[start:end], dtype=np.float64))


def read_expression_cache(path: str | Path,
                          completion_bytes: bytes | None = None) -> ExpressionCache:
    """An expression cache made by ``build_expression_cache``, checked; ``ValueError`` when
    it is not one."""
    import pyarrow.parquet as pq

    from . import _stores as stores

    path = Path(path)
    if completion_bytes is None:
        completion_bytes = stores.member(path, ".complete.json")
        if completion_bytes is None:
            raise ValueError(f"{path} has no .complete.json")
    completion = json.loads(completion_bytes)
    if not isinstance(completion, dict) or completion.get("schema_version") != 2:
        raise ValueError("unsupported completion schema")
    parameters = completion["parameters"]
    dimensions = completion["dimensions"]
    observation_count = int(dimensions["observations"])
    feature_count = int(dimensions["features"])
    if (
        parameters.get("normalization") not in NORMALIZATIONS.values()
        or not isinstance(parameters.get("layer"), str)
        or float(parameters.get("target_sum")) <= 0
        or observation_count < 0
        or feature_count < 0
    ):
        raise ValueError("invalid completion metadata")
    root = stores.open_read(path)
    coordinates = root["coordinates_yx"]
    data = root["data"]
    indices = root["indices"]
    indptr = root["indptr"]
    if coordinates.shape != (observation_count, 2):
        raise ValueError("coordinate dimensions do not match completion metadata")
    if data.shape[0] != indices.shape[0] or indptr.shape[0] != feature_count + 1:
        raise ValueError("CSC array dimensions do not match completion metadata")
    features = stores.member(path, "features.parquet")
    if features is None:
        raise ValueError("no feature table (features.parquet)")
    import pyarrow as pa

    table = pq.read_table(pa.BufferReader(features))
    required = {"feature_index", "feature_id", "nonzero_count", "positive_q99", "maximum"}
    if not required.issubset(table.column_names) or table.num_rows != feature_count:
        raise ValueError("feature table does not match completion metadata")
    feature_indices = table["feature_index"].to_numpy(zero_copy_only=False)
    if not np.array_equal(feature_indices, np.arange(feature_count)):
        raise ValueError("feature indices must be ordered and contiguous")
    feature_ids = table["feature_id"].to_pylist()
    feature_symbols = (
        table["feature_symbol"].to_pylist()
        if "feature_symbol" in table.column_names
        else [None] * feature_count
    )
    nonzero_counts = table["nonzero_count"].to_numpy(zero_copy_only=False)
    positive_q99 = table["positive_q99"].to_numpy(zero_copy_only=False)
    maxima = table["maximum"].to_numpy(zero_copy_only=False)
    if any(not isinstance(value, str) or not value for value in feature_ids):
        raise ValueError("feature IDs must be non-empty strings")
    if any(value is not None and not isinstance(value, str) for value in feature_symbols):
        raise ValueError("feature symbols must be strings or null")
    if (
        np.any(nonzero_counts < 0)
        or not np.isfinite(positive_q99).all()
        or np.any(positive_q99 <= 0)
        or not np.isfinite(maxima).all()
        or np.any(maxima < 0)
    ):
        raise ValueError("feature display statistics are invalid")
    return ExpressionCache(
        path=path, identity=hashlib.sha256(completion_bytes).hexdigest(),
        completion=completion, coordinates_yx=coordinates, data=data, indices=indices,
        indptr=indptr, feature_ids=feature_ids, feature_symbols=feature_symbols,
        nonzero_counts=nonzero_counts, positive_q99=positive_q99)
