"""Bruegel's zarr stores read from a folder or from one zip file.

A pyramid (``histology.zarr``) or an expression cache is a folder of thousands of chunk
files. The same store packed into one zip without compression (``histology.zarr.zip``; its
chunks are compressed already) is one file to copy, keep or mount, and is read in place:
the zip's table of contents once, then each chunk as the stretch of bytes it is. A path
whose name ends in ``.zip`` is such a zip; any other is a folder.

``pack`` makes one from a folder.
"""

from __future__ import annotations

import os
import threading
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import zarr

#: opened zips kept open (reading their table of contents again for every tile would cost
#: what the tile does)
_KEEP = 32
_OPEN: OrderedDict[tuple[str, int, int], tuple[Any, zipfile.ZipFile]] = OrderedDict()
_LOCK = threading.Lock()


def is_zip(path: Path) -> bool:
    """A store packed into one zip file (by its name: ``….zip``)."""
    return Path(path).name.lower().endswith(".zip")


def available(path: Path) -> bool:
    """The store is there: its folder, or its zip file."""
    path = Path(path)
    return path.is_file() if is_zip(path) else path.is_dir()


def _opened(path: Path) -> tuple[Any, zipfile.ZipFile]:
    """The zip's zarr store and its zip file, opened once while the file stays the same."""
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    with _LOCK:
        held = _OPEN.get(key)
        if held is not None:
            _OPEN.move_to_end(key)
            return held
    from zarr.storage import ZipStore

    store = ZipStore(str(path), mode="r")
    members = zipfile.ZipFile(str(path))
    with _LOCK:
        _OPEN[key] = (store, members)
        while len(_OPEN) > _KEEP:
            _OPEN.popitem(last=False)  # closed when nothing reads it any more
    return store, members


def open_read(path: Path):
    """The store's root group, read only."""
    path = Path(path)
    if not is_zip(path):
        return zarr.open_group(str(path), mode="r")
    store, _ = _opened(path)
    return zarr.open_group(store=store, mode="r")


def member(path: Path, name: str) -> bytes | None:
    """A file of the store that is not an array (``.complete.json``, ``features.parquet``):
    its bytes, None when the store has none."""
    path = Path(path)
    if not is_zip(path):
        f = path / name
        return f.read_bytes() if f.is_file() else None
    if not path.is_file():
        return None
    _, members = _opened(path)
    try:
        with _LOCK:  # one zip file read from many threads
            return members.read(name)
    except KeyError:
        return None


def has(path: Path, name: str) -> bool:
    path = Path(path)
    if not is_zip(path):
        return (path / name).exists()
    if not path.is_file():
        return False
    _, members = _opened(path)
    return name in members.NameToInfo or any(
        n.startswith(f"{name}/") for n in members.NameToInfo)


def pack(folder: Path, destination: Path) -> Path:
    """The store in ``folder`` as one zip (``destination``, a name ending in ``.zip``):
    stored, not compressed, the store's root at the zip's root. Written beside it and
    renamed when complete."""
    folder, destination = Path(folder), Path(destination)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    if not is_zip(destination):
        raise ValueError(f"{destination.name}: a packed store's name ends in .zip")
    staging = destination.with_name(f"{destination.name}.part")
    with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for here, dirs, files in os.walk(folder):
            dirs.sort()
            for name in sorted(files):
                full = Path(here) / name
                z.write(full, full.relative_to(folder).as_posix())
    os.replace(staging, destination)
    return destination
