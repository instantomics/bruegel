from __future__ import annotations

import json
import os
import shutil
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import tiffslide
import zarr
from numcodecs import Blosc

from .acquisition import file_md5

PYRAMID_MARKER = ".complete.json"
PYRAMID_SCHEMA_VERSION = 2


def convert_tiff_to_ome_ngff(
    source: str | Path,
    destination: str | Path,
    *,
    chunk_shape: tuple[int, int] = (1024, 1024),
    min_level_size: int = 512,
    max_levels: int | None = None,
    compression: str = "zstd",
    compression_level: int = 5,
    force: bool = False,
) -> Path:
    """Convert a tiled TIFF slide to a staged, pyramidal OME-NGFF Zarr v2 store.

    Level zero is read in full-resolution tiles and retains the source pixel grid.
    Lower levels are generated from the preceding level in bounded chunks. An
    interrupted ``.part`` store is removed and rebuilt on the next call.
    """

    source = Path(source)
    destination = Path(destination)
    if not source.is_file():
        raise FileNotFoundError(f"Missing TIFF source: {source}")
    if destination.parent.exists() and not destination.parent.is_dir():
        raise NotADirectoryError(destination.parent)
    destination.parent.mkdir(parents=True, exist_ok=True)
    chunk_y, chunk_x = _validate_conversion_config(
        chunk_shape, min_level_size, max_levels, compression, compression_level
    )

    original_height, original_width = _source_dimensions(source)
    dimensions = _pyramid_dimensions(
        original_height,
        original_width,
        min_level_size=min_level_size,
        max_levels=max_levels,
    )
    padded_height, padded_width = dimensions[0]
    source_record = {
        "size_bytes": source.stat().st_size,
        "digest": {"algorithm": "md5", "value": file_md5(source)},
        "original_shape_yx": [original_height, original_width],
    }
    config = {
        "chunk_shape_yx": [chunk_y, chunk_x],
        "min_level_size": min_level_size,
        "max_levels": max_levels,
        "compression": compression,
        "compression_level": compression_level,
        "padded_shape_yx": [padded_height, padded_width],
        "n_levels": len(dimensions),
        "padding": "bottom-right-white-v1",
        "downsample": "2x2-rounded-mean-v2",
        "output": "ome-ngff-0.4-zarr-v2-rgb-cyx-v2",
    }
    expected_marker = {
        "schema_version": PYRAMID_SCHEMA_VERSION,
        "source": source_record,
        "conversion": config,
    }
    staging = destination.with_name(f"{destination.name}.part")

    if destination.exists():
        if _marker_matches(destination / PYRAMID_MARKER, expected_marker):
            if staging.is_dir():
                shutil.rmtree(staging)
            elif staging.exists():
                staging.unlink()
            return destination
        if not force:
            raise ValueError(
                "Completion marker does not match source and conversion config; "
                "pass force=True to replace the destination"
            )

    if staging.exists():
        if staging.is_dir():
            shutil.rmtree(staging)
        else:
            staging.unlink()
    staging.mkdir()

    try:
        _write_pyramid(
            source,
            staging,
            chunk_y=chunk_y,
            chunk_x=chunk_x,
            config=config,
            dimensions=dimensions,
            original_shape=(original_height, original_width),
        )
        _atomic_json_write(staging / PYRAMID_MARKER, expected_marker)
        if destination.exists():
            if destination.is_dir():
                shutil.rmtree(destination)
            else:
                destination.unlink()
        os.replace(staging, destination)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return destination


def _validate_conversion_config(
    chunk_shape: tuple[int, int],
    min_level_size: int,
    max_levels: int | None,
    compression: str,
    compression_level: int,
) -> tuple[int, int]:
    if (
        not isinstance(chunk_shape, tuple)
        or len(chunk_shape) != 2
        or any(isinstance(value, bool) or not isinstance(value, Integral) for value in chunk_shape)
        or any(value <= 0 for value in chunk_shape)
    ):
        raise ValueError("chunk_shape must contain two positive integers in (y, x) order")
    if isinstance(min_level_size, bool) or not isinstance(min_level_size, Integral):
        raise TypeError("min_level_size must be an integer")
    if min_level_size < 1:
        raise ValueError("min_level_size must be positive")
    if max_levels is not None and (
        isinstance(max_levels, bool) or not isinstance(max_levels, Integral) or max_levels < 1
    ):
        raise ValueError("max_levels must be None or a positive integer")
    if compression not in {"zstd", "lz4", "zlib"}:
        raise ValueError("compression must be one of: zstd, lz4, zlib")
    if (
        isinstance(compression_level, bool)
        or not isinstance(compression_level, Integral)
        or not 0 <= compression_level <= 9
    ):
        raise ValueError("compression_level must be an integer between 0 and 9")
    return int(chunk_shape[0]), int(chunk_shape[1])


def _write_pyramid(
    source: Path,
    staging: Path,
    *,
    chunk_y: int,
    chunk_x: int,
    config: dict[str, Any],
    dimensions: list[tuple[int, int]],
    original_shape: tuple[int, int],
) -> None:
    slide = tiffslide.TiffSlide(source)
    try:
        compressor = Blosc(
            cname=config["compression"],
            clevel=config["compression_level"],
            shuffle=Blosc.BITSHUFFLE,
        )
        root = zarr.open_group(str(staging), mode="w", zarr_format=2)
        datasets = []
        for level, (level_height, level_width) in enumerate(dimensions):
            array = root.create_array(
                str(level),
                shape=(3, level_height, level_width),
                chunks=(3, min(chunk_y, level_height), min(chunk_x, level_width)),
                dtype="u1",
                compressors=compressor,
                fill_value=255,
                overwrite=False,
                chunk_key_encoding={"name": "v2", "separator": "/"},
            )
            array.attrs["_ARRAY_DIMENSIONS"] = ["c", "y", "x"]
            if level == 0:
                _copy_level_zero(
                    slide,
                    array,
                    original_shape=original_shape,
                    chunk_y=chunk_y,
                    chunk_x=chunk_x,
                )
            else:
                _downsample_level(root[str(level - 1)], array, chunk_y=chunk_y, chunk_x=chunk_x)
            datasets.append(
                {
                    "path": str(level),
                    "coordinateTransformations": [
                        {"type": "scale", "scale": [1.0, 2**level, 2**level]}
                    ],
                }
            )

        root.attrs["multiscales"] = [
            {
                "version": "0.4",
                "name": source.stem,
                "axes": [
                    {"name": "c", "type": "channel"},
                    {"name": "y", "type": "space"},
                    {"name": "x", "type": "space"},
                ],
                "datasets": datasets,
            }
        ]
        root.attrs["bruegel"] = {
            "original_shape_yx": list(original_shape),
            "padded_shape_yx": list(dimensions[0]),
            "source_region_yx": [[0, original_shape[0]], [0, original_shape[1]]],
            "padding": "white pixels on bottom and right only",
            "annotation_coordinates": "original full-resolution image pixels",
        }
    finally:
        slide.close()


def _pyramid_dimensions(
    height: int, width: int, *, min_level_size: int, max_levels: int | None
) -> list[tuple[int, int]]:
    n_levels = 1
    while max(
        _ceil_div(height, 2 ** (n_levels - 1)), _ceil_div(width, 2 ** (n_levels - 1))
    ) > min_level_size and (max_levels is None or n_levels < max_levels):
        n_levels += 1
    factor = 2 ** (n_levels - 1)
    padded_height = _ceil_div(height, factor) * factor
    padded_width = _ceil_div(width, factor) * factor
    return [(padded_height // 2**level, padded_width // 2**level) for level in range(n_levels)]


def _copy_level_zero(
    slide,
    destination,
    *,
    original_shape: tuple[int, int],
    chunk_y: int,
    chunk_x: int,
) -> None:
    height, width = original_shape
    for y in range(0, height, chunk_y):
        tile_height = min(chunk_y, height - y)
        for x in range(0, width, chunk_x):
            tile_width = min(chunk_x, width - x)
            tile = slide.read_region((x, y), 0, (tile_width, tile_height), as_array=True)
            destination[:, y : y + tile_height, x : x + tile_width] = np.moveaxis(
                _as_rgb_uint8(tile), -1, 0
            )


def _as_rgb_uint8(tile: np.ndarray) -> np.ndarray:
    tile = np.asarray(tile)
    if tile.ndim == 2:
        tile = np.repeat(tile[..., None], 3, axis=2)
    elif tile.ndim == 3 and tile.shape[2] == 1:
        tile = np.repeat(tile, 3, axis=2)
    elif tile.ndim == 3 and tile.shape[2] >= 3:
        tile = tile[..., :3]
    else:
        raise ValueError(f"Unsupported TIFF tile shape: {tile.shape}")
    if tile.dtype != np.uint8:
        raise ValueError(f"TiffSlide returned unsupported pixel dtype: {tile.dtype}")
    return tile


def _downsample_level(source, destination, *, chunk_y: int, chunk_x: int) -> None:
    _, height, width = destination.shape
    for y in range(0, height, chunk_y):
        tile_height = min(chunk_y, height - y)
        for x in range(0, width, chunk_x):
            tile_width = min(chunk_x, width - x)
            source_tile = np.asarray(
                source[
                    :,
                    2 * y : 2 * (y + tile_height),
                    2 * x : 2 * (x + tile_width),
                ]
            )
            summed = (
                source_tile.astype(np.uint16)
                .reshape(3, tile_height, 2, tile_width, 2)
                .sum(axis=(2, 4))
            )
            destination[:, y : y + tile_height, x : x + tile_width] = (summed + 2) // 4


def _source_dimensions(source: Path) -> tuple[int, int]:
    slide = tiffslide.TiffSlide(source)
    try:
        width, height = (int(value) for value in slide.level_dimensions[0])
        return height, width
    finally:
        slide.close()


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _marker_matches(path: Path, expected: dict[str, Any]) -> bool:
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle) == expected
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return False


def _atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


__all__ = ["PYRAMID_MARKER", "convert_tiff_to_ome_ngff"]
