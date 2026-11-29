"""Fluorescence rasters: each channel in its own colour over its own range, the channels added
up on black, as ALN's microscope viewer (and Viv) draw them.

A raster whose config names its channels (``channel_display``) is drawn this way: a channel is
transparent at its low end and full colour at its high end, the colours of the channels shown
summed and clamped. Its default range comes from the whole slide (the pyramid's smallest
level), not from a tile: the floor is the most common value (the background), the top the
99.9th percentile of the values above it. So neighbouring tiles match.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from . import _stores as stores

#: at most this many channels drawn at once
MAX_CHANNELS = 8
#: colours of channels a config names without one: blue, green, red, magenta, cyan, yellow
FALLBACK = ("#3d7bff", "#3ddc5f", "#ff4b3d", "#e040fb", "#26d6e0", "#ffd23d", "#ff8a3d",
            "#bdbdbd")

_STATS: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_LOCK = threading.Lock()


def _multiscale(root: Any) -> dict[str, Any]:
    ms = root.attrs.get("multiscales") or (root.attrs.get("ome") or {}).get("multiscales")
    return ms[0]


def _version(path: Path) -> tuple[Any, ...]:
    """What says the raster is still the same: its zip's, or its folder's metadata's, size and
    time of writing."""
    path = Path(path)
    marks = [path] if stores.is_zip(path) else [
        path / n for n in ("zarr.json", ".zattrs", ".zgroup") if (path / n).is_file()]
    return tuple((str(m), m.stat().st_size, m.stat().st_mtime_ns) for m in marks)


def smallest(path: Path) -> np.ndarray:
    """The pyramid's smallest level, all its channels (c, y, x)."""
    root = stores.open_read(path)
    datasets = _multiscale(root)["datasets"]
    level = root[datasets[-1]["path"]]
    values = np.asarray(level[:])
    return values[None] if values.ndim == 2 else values


def stats(path: Path, index: int) -> dict[str, Any]:
    """A channel's values over the whole slide (its smallest level), zeros left out: the floor
    (the most common value, the background), the top (the 99.9th percentile above the floor),
    the end of a range slider and the histogram behind it."""
    key = (*_version(path), index)
    with _LOCK:
        got = _STATS.get(key)
        if got is not None:
            _STATS.move_to_end(key)
            return got
    level = smallest(path)
    integer = np.issubdtype(level.dtype, np.integer)
    values = level[index].ravel()
    values = values[np.isfinite(values) & (values > 0)].astype(np.float64)
    if len(values) == 0:
        got = {"floor": 0.0, "top": 1.0, "max": 1.0, "counts": [], "nonzero": 0}
    else:
        if integer:
            counts = np.bincount(values.astype(np.int64))
            floor = float(np.argmax(counts))
        else:
            counts, edges = np.histogram(values, bins=1024)
            i = int(np.argmax(counts))
            floor = float((edges[i] + edges[i + 1]) / 2)
        above = values[values > floor]
        top = float(np.percentile(above, 99.9)) if len(above) else float(values.max())
        if top <= floor:
            top = floor + 1.0
        end = max(1.2 * float(np.percentile(values, 99.99)), 2 * top, 16.0)
        hist, _ = np.histogram(np.minimum(values, end), bins=96, range=(0.0, end))
        got = {"floor": floor, "top": top, "max": end, "counts": hist.tolist(),
               "nonzero": int(len(values))}
    with _LOCK:
        _STATS[key] = got
        while len(_STATS) > 64:
            _STATS.popitem(last=False)
    return got


def defaults(path: Path, configured: list[Any]) -> list[dict[str, Any]]:
    """The channels a raster's config names, each with its range: as configured, else from the
    whole slide."""
    out = []
    for n, c in enumerate(configured):
        s = stats(path, c.index) if c.minimum is None or c.maximum is None else None
        out.append({"index": c.index, "name": c.name,
                    "color": c.color or FALLBACK[n % len(FALLBACK)],
                    "vmin": c.minimum if c.minimum is not None else s["floor"],
                    "vmax": c.maximum if c.maximum is not None else s["top"],
                    "visible": c.visible})
    return out


def hex_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    if len(color) != 6:
        raise ValueError(f"{color!r}: a colour as rrggbb")
    return int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)


def parse(items: list[str], channel_count: int) -> list[tuple[int, tuple[int, int, int],
                                                              float, float]]:
    """Channels asked for in a tile's address: ``<index>:<rrggbb>:<low>:<high>`` each."""
    if not 1 <= len(items) <= MAX_CHANNELS:
        raise ValueError(f"ask for one to {MAX_CHANNELS} channels")
    out = []
    for item in items:
        parts = item.split(":")
        if len(parts) != 4:
            raise ValueError(f"{item!r}: <index>:<rrggbb>:<low>:<high>")
        index, rgb, low, high = int(parts[0]), hex_rgb(parts[1]), float(parts[2]), float(parts[3])
        if not 0 <= index < channel_count:
            raise ValueError(f"{item!r}: the raster has channels 0 to {channel_count - 1}")
        if not (np.isfinite(low) and np.isfinite(high) and high > low):
            raise ValueError(f"{item!r}: high must be above low")
        out.append((index, rgb, low, high))
    return out


def shown(display: list[dict[str, Any]]) -> list[tuple[int, tuple[int, int, int], float, float]]:
    """The visible channels of ``defaults``, as ``parse`` gives them."""
    return [(c["index"], hex_rgb(c["color"]), float(c["vmin"]), float(c["vmax"]))
            for c in display if c["visible"] and float(c["vmax"]) > float(c["vmin"])]


def composite(block: np.ndarray, display: list[tuple[int, tuple[int, int, int], float, float]],
              ) -> np.ndarray:
    """``block`` (one plane per entry of ``display``, y, x) as RGB uint8: each channel scaled
    to its range, times its colour, summed, clamped."""
    acc = np.zeros((*block.shape[1:], 3), dtype=np.float32)
    for plane, (_, rgb, low, high) in zip(block, display, strict=True):
        v = np.clip((plane.astype(np.float32) - low) / (high - low), 0.0, 1.0)
        acc += v[..., None] * np.asarray(rgb, dtype=np.float32)
    return np.clip(acc, 0, 255).astype(np.uint8)


def read_composite(array: Any, display: list[tuple[int, tuple[int, int, int], float, float]],
                   ys: slice, xs: slice) -> np.ndarray:
    """A region of one pyramid level (c, y, x), its channels composited."""
    if not display:
        return np.zeros((ys.stop - ys.start, xs.stop - xs.start, 3), dtype=np.uint8)
    indices = [d[0] for d in display]
    if array.ndim == 2:
        block = np.asarray(array[ys, xs])[None]
    else:
        block = np.asarray(array[:, ys, xs])[indices]  # a chunk holds every channel
    return composite(block, display)
