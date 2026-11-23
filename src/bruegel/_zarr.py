"""Writing zarr v2 stores with zarr 2 or zarr 3, whichever is installed.

Bruegel's stores (pyramids, expression caches, field displays) are in the zarr v2 format on
disk. Sources pin ``zarr<3``; ALN needs zarr 3. Reading works the same in both; writing
differs in names: ``zarr_version``/``zarr_format``, ``create_dataset``/``create_array``,
``compressor``/``compressors``, ``dimension_separator``/``chunk_key_encoding``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import zarr

ZARR3 = int(zarr.__version__.split(".")[0]) >= 3


def open_group_v2(path: str, mode: str = "w"):
    """A group in the zarr v2 format."""
    if ZARR3:
        return zarr.open_group(path, mode=mode, zarr_format=2)
    return zarr.open_group(path, mode=mode, zarr_version=2)


def create_array(
    group,
    name: str,
    *,
    data: Any = None,
    shape: tuple[int, ...] | None = None,
    chunks: tuple[int, ...] | None = None,
    dtype: Any = None,
    compressor: Any = None,
    fill_value: Any = None,
    overwrite: bool = False,
    slash_keys: bool = False,
):
    """An array of ``group``: from ``data``, or empty of ``shape`` and ``dtype``.
    ``slash_keys``: chunks named ``0/1/2`` (folders) rather than ``0.1.2``."""
    kwargs: dict[str, Any] = {}
    if chunks is not None:
        kwargs["chunks"] = chunks
    if fill_value is not None:
        kwargs["fill_value"] = fill_value
    if ZARR3:
        if compressor is not None:
            kwargs["compressors"] = compressor
        if slash_keys:
            kwargs["chunk_key_encoding"] = {"name": "v2", "separator": "/"}
        if data is not None:
            data = np.asarray(data, dtype=dtype) if dtype is not None else np.asarray(data)
            return group.create_array(name, data=data, overwrite=overwrite, **kwargs)
        return group.create_array(name, shape=shape, dtype=dtype, overwrite=overwrite, **kwargs)
    if compressor is not None:
        kwargs["compressor"] = compressor
    if slash_keys:
        kwargs["dimension_separator"] = "/"
    if data is not None:
        data = np.asarray(data, dtype=dtype) if dtype is not None else np.asarray(data)
        return group.create_dataset(
            name, data=data, shape=data.shape, dtype=data.dtype, overwrite=overwrite, **kwargs
        )
    return group.create_dataset(name, shape=shape, dtype=dtype, overwrite=overwrite, **kwargs)


def length(array) -> int:
    """The first dimension (a zarr 3 array has no ``len``)."""
    return int(array.shape[0])
