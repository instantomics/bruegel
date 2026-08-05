from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .annotation_projects import (
    AnnotationProject,
    OverlayConfig,
    ProjectConfig,
    RasterConfig,
    ResolvedOverlay,
    ResolvedRaster,
)


class DirectViewError(ValueError):
    """An invalid or unavailable stateless spatial view."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class DirectRaster(_StrictModel):
    path: str = Field(min_length=1)
    label: str = "DAPI"
    channels: list[int] | None = None


class DirectPointOverlay(_StrictModel):
    path: str = Field(min_length=1)
    format: Literal["parquet"] = "parquet"
    label: str = "Transcripts"
    coordinate_columns_yx: list[str] = Field(min_length=2, max_length=2)
    value_column: str = Field(min_length=1)
    category_column: str | None = Field(default=None, min_length=1)
    coordinate_transform_xy: list[float] | None = Field(default=None, min_length=4, max_length=4)


class DirectSpatialView(_StrictModel):
    schema_version: Literal[1] = 1
    title: str = Field(min_length=1, max_length=240)
    description: str = Field(default="", max_length=1000)
    coordinate_extent: list[float] = Field(min_length=4, max_length=4)
    units: str = Field(default="image pixels", min_length=1, max_length=80)
    raster: DirectRaster
    points: DirectPointOverlay


def encode_direct_view(view: DirectSpatialView) -> str:
    payload = json.dumps(
        view.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def decode_direct_view(value: str) -> DirectSpatialView:
    if not value or len(value) > 8192:
        raise DirectViewError("direct view descriptor is missing or too large")
    try:
        padded = value + "=" * (-len(value) % 4)
        payload = json.loads(base64.b64decode(padded, altchars=b"-_", validate=True))
        return DirectSpatialView.model_validate(payload)
    except (ValueError, TypeError, json.JSONDecodeError) as error:
        raise DirectViewError("direct view descriptor is invalid") from error


def resolve_direct_view(value: str, roots: tuple[Path, ...]) -> AnnotationProject:
    view = decode_direct_view(value)
    raster_root, raster_path = _resolve_path(view.raster.path, roots, suffix=".zarr")
    point_root, point_path = _resolve_path(view.points.path, roots, suffix=".parquet")
    if raster_root != point_root:
        raise DirectViewError("direct view resources must share one configured root")
    if not raster_path.is_dir() or not point_path.is_file():
        raise DirectViewError("direct view resources are unavailable")

    identity = hashlib.sha256(value.encode("ascii")).hexdigest()[:20]
    raster = RasterConfig(
        raster_id="dapi",
        path=view.raster.path,
        label=view.raster.label,
        channels=view.raster.channels,
    )
    points = OverlayConfig(
        overlay_id="transcripts",
        path=view.points.path,
        format=view.points.format,
        label=view.points.label,
        coordinate_columns_yx=view.points.coordinate_columns_yx,
        value_column=view.points.value_column,
        category_column=view.points.category_column,
        coordinate_transform_xy=view.points.coordinate_transform_xy,
        visible=True,
    )
    config = ProjectConfig(
        project_id=f"direct-{identity}",
        title=view.title,
        description=view.description,
        dataset_id=f"direct-{identity}",
        output_path=f".bruegel/direct-{identity}",
        coordinate_extent=view.coordinate_extent,
        units=view.units,
        rasters=[raster],
        overlays=[points],
        groups=[],
    )
    return AnnotationProject(
        config=config,
        manifest_path=raster_root / "<direct-view>",
        root=raster_root,
        output_path=raster_root / ".bruegel" / f"direct-{identity}",
        rasters=(ResolvedRaster(raster, raster_path),),
        overlays=(ResolvedOverlay(points, point_path),),
        expressions=(),
        groups=(),
    )


def _resolve_path(value: str, roots: tuple[Path, ...], *, suffix: str) -> tuple[Path, Path]:
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() != suffix:
        raise DirectViewError(f"direct view resource must be a confined {suffix} path")
    matches = []
    for supplied_root in roots:
        root = supplied_root.resolve()
        candidate = root.joinpath(relative)
        current = root
        unsafe = False
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                unsafe = True
                break
        if (
            not unsafe
            and candidate.resolve(strict=False).is_relative_to(root)
            and candidate.exists()
        ):
            matches.append((root, candidate.resolve()))
    if len(matches) != 1:
        raise DirectViewError("direct view resource does not resolve uniquely")
    return matches[0]


__all__ = [
    "DirectSpatialView",
    "DirectViewError",
    "decode_direct_view",
    "encode_direct_view",
    "resolve_direct_view",
]
