from __future__ import annotations

import json
import os
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from .acquisition import file_md5


EXTRACTION_POLICY = "regular-files-and-directories-only-v1"


def extract_tar_gz(
    archive_path: str | Path,
    destination: str | Path,
    *,
    force: bool = False,
    marker_name: str = ".complete.json",
) -> Path:
    """Safely extract a tar.gz into an atomically completed directory.

    Only directories and regular files are accepted. Absolute paths, parent
    traversal, links, devices, and other special members are rejected.
    """

    archive_path = Path(archive_path)
    destination = Path(destination)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Missing tar.gz archive: {archive_path}")
    if destination.is_symlink():
        raise ValueError(f"Extraction destination must not be a symlink: {destination}")
    if Path(marker_name).name != marker_name or marker_name in {"", ".", ".."}:
        raise ValueError("marker_name must be a filename")

    archive_stat = archive_path.stat()
    marker_record = {
        "schema_version": 2,
        "archive": {
            "filename": archive_path.name,
            "size_bytes": archive_stat.st_size,
            "digest": {"algorithm": "md5", "value": file_md5(archive_path)},
        },
        "extraction": {
            "format": "tar.gz",
            "member_policy": EXTRACTION_POLICY,
            "marker_name": marker_name,
        },
    }
    marker = destination / marker_name
    if destination.exists() and not force:
        if not marker.is_file():
            raise FileExistsError(f"Extraction destination is incomplete: {destination}")
        observed = json.loads(marker.read_text(encoding="utf-8"))
        if observed != marker_record:
            raise ValueError(f"Completion marker does not match archive: {marker}")
        return marker
    if destination.exists():
        _remove_directory(destination)

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(destination.name + ".part")
    if staging.exists():
        _remove_directory(staging)
    staging.mkdir()
    try:
        with tarfile.open(archive_path, mode="r:gz") as archive:
            members = archive.getmembers()
            for member in members:
                _validate_member(member)
            for member in members:
                _extract_member(archive, member, staging)
        final_stat = archive_path.stat()
        if (
            final_stat.st_size != archive_stat.st_size
            or final_stat.st_mtime_ns != archive_stat.st_mtime_ns
        ):
            raise RuntimeError("Archive changed during extraction")
        _write_marker(staging / marker_name, marker_record)
        staging.replace(destination)
    except BaseException:
        if staging.exists():
            _remove_directory(staging)
        raise
    return marker


safe_extract_tar_gz = extract_tar_gz


def _validate_member(member: tarfile.TarInfo) -> None:
    path = PurePosixPath(member.name)
    if not member.name or path.is_absolute() or ".." in path.parts or "\\" in member.name:
        raise ValueError(f"Unsafe tar member path: {member.name!r}")
    if not (member.isdir() or member.isreg()):
        raise ValueError(f"Unsupported tar member type: {member.name!r}")


def _extract_member(archive: tarfile.TarFile, member: tarfile.TarInfo, staging: Path) -> None:
    relative = PurePosixPath(member.name)
    target = staging.joinpath(*relative.parts)
    if member.isdir():
        if target.exists() and not target.is_dir():
            raise ValueError(f"Conflicting tar members at {member.name!r}")
        target.mkdir(parents=True, exist_ok=True)
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError(f"Duplicate tar member: {member.name!r}")
    source = archive.extractfile(member)
    if source is None:
        raise ValueError(f"Could not read tar member: {member.name!r}")
    with source, target.open("xb") as output:
        shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
        output.flush()
        os.fsync(output.fileno())
    target.chmod(member.mode & 0o777)


def _write_marker(path: Path, record: dict) -> None:
    temporary = path.with_name(path.name + ".part")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _remove_directory(path: Path) -> None:
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Refusing to remove non-directory extraction path: {path}")
    shutil.rmtree(path)
