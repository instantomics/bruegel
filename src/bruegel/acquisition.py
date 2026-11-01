from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class DownloadSpec:
    """An immutable description of one reproducible HTTP download."""

    filename: str
    url: str
    size_bytes: int
    md5: str

    def __post_init__(self) -> None:
        path = PurePosixPath(self.filename)
        if (
            not isinstance(self.filename, str)
            or not self.filename
            or path.as_posix() != self.filename
            or not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or "\\" in self.filename
        ):
            raise ValueError("filename must be a safe relative POSIX path")
        if not isinstance(self.url, str) or not self.url:
            raise ValueError("url must be a non-empty string")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise TypeError("size_bytes must be an integer")
        if self.size_bytes < 0:
            raise ValueError("size_bytes must be non-negative")
        if not isinstance(self.md5, str):
            raise TypeError("md5 must be a string")
        normalized_md5 = self.md5.lower()
        if len(normalized_md5) != 32 or any(character not in "0123456789abcdef" for character in normalized_md5):
            raise ValueError("md5 must be a 32-character hexadecimal digest")
        object.__setattr__(self, "md5", normalized_md5)


def file_md5(path: str | Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Return the hexadecimal MD5 digest of a local file."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_download(path: str | Path, spec: DownloadSpec) -> str:
    """Verify a download against its expected byte size and MD5 digest."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing download: {path}")
    observed_size = path.stat().st_size
    if observed_size != spec.size_bytes:
        raise ValueError(
            f"Unexpected size for {path.name}: expected {spec.size_bytes}, observed {observed_size}"
        )
    observed_md5 = file_md5(path)
    if observed_md5 != spec.md5:
        raise ValueError(
            f"MD5 mismatch for {path.name}: expected {spec.md5}, observed {observed_md5}"
        )
    return observed_md5


def acquire_downloads(
    specs: Iterable[DownloadSpec],
    destination: str | Path,
    *,
    inventory_path: str | Path | None = None,
    verify_only: bool = False,
    force: bool = False,
    select: Iterable[str] | str | None = None,
    user_agent: str = "bruegel/1",
    timeout: float | None = None,
) -> dict:
    """Download or verify files and return a deterministic JSON inventory.

    Downloads are verified before an atomic rename from ``<filename>.part``.
    ``select`` contains filenames and preserves the order of ``specs``.
    """

    if force and verify_only:
        raise ValueError("force and verify_only cannot be used together")
    destination = Path(destination)
    specs = tuple(specs)
    by_name = {spec.filename: spec for spec in specs}
    if len(by_name) != len(specs):
        raise ValueError("DownloadSpec filenames must be unique")

    paths = {
        spec.filename: destination.joinpath(*PurePosixPath(spec.filename).parts) for spec in specs
    }
    final_paths = set(paths.values())
    temporary_paths = {path.with_name(path.name + ".part") for path in final_paths}
    collisions = final_paths.intersection(temporary_paths)
    if collisions:
        raise ValueError(f"Download filenames collide with temporary paths: {sorted(collisions)}")

    if select is None:
        selected = specs
    else:
        requested = {select} if isinstance(select, str) else set(select)
        unknown = requested.difference(by_name)
        if unknown:
            raise ValueError(f"Unknown selected downloads: {sorted(unknown)}")
        selected = tuple(spec for spec in specs if spec.filename in requested)

    inventory = Path(inventory_path) if inventory_path is not None else destination / "downloads.json"
    if inventory in final_paths or inventory.with_name(inventory.name + ".part") in final_paths:
        raise ValueError("Download filenames collide with the JSON inventory")
    if not verify_only:
        destination.mkdir(parents=True, exist_ok=True)
    records = []
    for spec in selected:
        path = paths[spec.filename]
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Download destination is not a regular file: {path}")
        if force:
            observed_md5 = _download(spec, path, user_agent=user_agent, timeout=timeout)
        elif path.exists():
            observed_md5 = verify_download(path, spec)
        elif verify_only:
            raise FileNotFoundError(f"Missing download: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            observed_md5 = _download(spec, path, user_agent=user_agent, timeout=timeout)
        records.append(
            {
                "filename": spec.filename,
                "url": spec.url,
                "size_bytes": spec.size_bytes,
                "md5": observed_md5,
            }
        )

    payload = {"schema_version": 1, "files": records}
    if not verify_only:
        _write_json_atomic(inventory, payload)
    return payload


def _download(
    spec: DownloadSpec,
    destination: Path,
    *,
    user_agent: str,
    timeout: float | None,
) -> str:
    temporary = destination.with_name(destination.name + ".part")
    temporary.unlink(missing_ok=True)
    request = urllib.request.Request(spec.url, headers={"User-Agent": user_agent})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, temporary.open("xb") as output:
            shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        observed_md5 = verify_download(temporary, spec)
        temporary.replace(destination)
        return observed_md5
    finally:
        temporary.unlink(missing_ok=True)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.unlink(missing_ok=True)
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
