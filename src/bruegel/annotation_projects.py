from __future__ import annotations

import json
import math
import os
import re
import tomllib
from dataclasses import dataclass, replace
from dataclasses import field as _field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ._stores import is_zip
from .annotations import AnnotationField
from .depth import DepthAxis

JsonScalar = str | int | float | bool | None
JsonFieldValue = JsonScalar | list[JsonScalar]
_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
ZONE_FIELD = "zone"


class ManifestError(ValueError):
    """A malformed or unsafe Bruegel project declaration."""


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class RasterChannelConfig(StrictModel):
    """A channel of a fluorescence raster (``channel_display``): which plane of the image, its
    name, colour and range (by default from the whole slide), and whether it starts shown."""

    index: int = Field(ge=0)
    name: str = Field(min_length=1)
    color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    minimum: float | None = None
    maximum: float | None = None
    visible: bool = True

    @model_validator(mode="after")
    def validate_range(self) -> RasterChannelConfig:
        if self.minimum is not None and self.maximum is not None and self.minimum >= self.maximum:
            raise ValueError("a channel's minimum must be smaller than its maximum")
        return self


class RasterConfig(StrictModel):
    raster_id: str = Field(pattern=_ID_PATTERN)
    path: str = Field(min_length=1)
    label: str | None = None
    channels: list[int] | None = None
    #: a fluorescence image: each channel in its colour over its range, added up on black
    #: (raster_channels.py); people switch them on and off and set colour and range
    channel_display: list[RasterChannelConfig] = Field(default_factory=list, max_length=8)
    visible: bool = True
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    depth: bool = False

    @field_validator("channels")
    @classmethod
    def validate_channels(cls, value: list[int] | None) -> list[int] | None:
        if value is not None and (not value or len(value) > 3 or min(value) < 0):
            raise ValueError("channels must contain one to three non-negative channel indices")
        return value

    @model_validator(mode="after")
    def validate_channel_display(self) -> RasterConfig:
        if self.channel_display and (self.channels is not None or self.depth):
            raise ValueError("channel_display draws the channels itself: no channels, no depth")
        indices = [c.index for c in self.channel_display]
        if len(set(indices)) != len(indices):
            raise ValueError("channel_display names a channel twice")
        return self


class OverlayConfig(StrictModel):
    """Points over the map: a table (parquet, npz) of values or of categories (genes), or a
    section's transcript index (``transcript_index``, its folder): every transcript as a gene
    category, read where a tile or a shape is, never whole, for annotating a whole section as
    a field (genes in groups by colour, a cell's top genes, marker suggestions)."""

    overlay_id: str = Field(pattern=_ID_PATTERN)
    path: str = Field(min_length=1)
    format: Literal["parquet", "npz", "transcript_index"]
    label: str | None = None
    coordinate_columns_yx: list[str] | None = None
    coordinates_key: str | None = None
    value_column: str | None = None
    category_column: str | None = None
    category_scaling_group: str | None = Field(default=None, pattern=_ID_PATTERN)
    semantic_type: Literal["transcripts"] | None = None
    depth_column: str | None = None
    values_key: str | None = None
    visible: bool = False
    opacity: float = Field(default=0.72, ge=0.0, le=1.0)
    minimum: float | None = None
    maximum: float | None = None
    coordinate_transform_xy: list[float] | None = None
    #: a transcript index's transcripts at or above this certainty only (its scores, 0 to 1)
    certainty: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_format_fields(self) -> OverlayConfig:
        if self.format == "transcript_index":
            if self.semantic_type != "transcripts" or self.category_column is None:
                raise ValueError("a transcript index overlay is transcripts by gene: "
                                 "semantic_type transcripts and a category_column (a name)")
            if any(v is not None for v in (
                    self.coordinate_columns_yx, self.coordinates_key, self.value_column,
                    self.values_key, self.depth_column, self.coordinate_transform_xy,
                    self.category_scaling_group)):
                raise ValueError("a transcript index overlay is in project pixels already: "
                                 "no columns, keys, depth or transform")
            return self
        if self.certainty is not None:
            raise ValueError("certainty is for transcript index overlays")
        if self.depth_column is not None and (
            self.format != "parquet" or self.semantic_type != "transcripts"
        ):
            raise ValueError("Depth requires a semantic Parquet transcript overlay")
        if self.minimum is not None and self.maximum is not None and self.minimum >= self.maximum:
            raise ValueError("overlay minimum must be smaller than maximum")
        if self.format == "parquet":
            if self.coordinate_columns_yx is None or len(self.coordinate_columns_yx) != 2:
                raise ValueError("Parquet overlays require two coordinate_columns_yx")
            if not self.value_column:
                raise ValueError("Parquet overlays require value_column")
            if self.coordinates_key is not None or self.values_key is not None:
                raise ValueError("Parquet overlays cannot declare NPZ keys")
        else:
            if not self.coordinates_key or not self.values_key:
                raise ValueError("NPZ overlays require coordinates_key and values_key")
            if self.coordinate_columns_yx is not None or self.value_column is not None:
                raise ValueError("NPZ overlays cannot declare Parquet columns")
            if self.category_column is not None:
                raise ValueError("NPZ overlays cannot declare category_column")
        if self.category_scaling_group is not None and (
            self.format != "parquet" or self.category_column is None
        ):
            raise ValueError("category_scaling_group requires a categorical Parquet overlay")
        if self.semantic_type == "transcripts" and (
            self.format != "parquet" or self.category_column is None
        ):
            raise ValueError("transcript overlays require categorical Parquet data")
        if self.coordinate_transform_xy is not None:
            if len(self.coordinate_transform_xy) != 4 or not all(
                math.isfinite(value) for value in self.coordinate_transform_xy
            ):
                raise ValueError("coordinate_transform_xy must contain four finite values")
            if self.coordinate_transform_xy[0] == 0 or self.coordinate_transform_xy[1] == 0:
                raise ValueError("coordinate_transform_xy scales must be nonzero")
        return self


class ExpressionGeneConfig(StrictModel):
    """A gene an expression layer starts with (a host's file names it): its symbol or id,
    its colour and its range (by default 0 to the gene's 99th percentile where counted).
    With ``genes`` it is a marker set: those genes drawn as one, their mean per bin, and
    ``name`` its label (its range by default 0 to the set's 99th percentile). ``size``: its
    squares, times a bin's."""

    name: str = Field(min_length=1)
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    minimum: float | None = None
    maximum: float | None = None
    genes: list[str] = Field(default_factory=list, max_length=500)
    #: its squares' size, times a bin's (as the viewer's size slider)
    size: float | None = Field(default=None, ge=0.1, le=5.0)
    #: drawn when the layer opens (off: listed in the layer, switched on by its eye)
    visible: bool = True

    @model_validator(mode="after")
    def validate_range(self) -> ExpressionGeneConfig:
        if self.minimum is not None and self.maximum is not None and self.minimum >= self.maximum:
            raise ValueError("a gene's minimum must be smaller than its maximum")
        return self


class ExpressionConfig(StrictModel):
    expression_id: str = Field(pattern=_ID_PATTERN)
    label: str = Field(min_length=1)
    cache_path: str = Field(min_length=1)
    visible: bool = False
    opacity: float = Field(default=0.72, ge=0.0, le=1.0)
    #: the genes the layer starts with, the first on top (one to twelve; none: people pick)
    genes: list[ExpressionGeneConfig] = Field(default_factory=list, max_length=12)
    #: observations on no grid (StrataMap's native sites, about one a µm²) drawn as their
    #: Voronoi cells close up (the area nearer to each than to any other), zoomed out as
    #: squares of the area each has, at every zoom as a grid's bins are; else as dots, close
    #: up only
    voronoi: bool = False


class TranscriptGeneConfig(StrictModel):
    """A gene a puncta layer starts with: its name, colour and the dots' size (screen
    pixels)."""

    name: str = Field(min_length=1)
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    size: float = Field(default=3.0, ge=1.0, le=16.0)


class TranscriptLayerConfig(StrictModel):
    """Transcripts as puncta (transcript_index.py): each transcript of the genes picked a dot
    in its gene's colour, drawn in the browser; zoomed out, sampled per gene."""

    layer_id: str = Field(pattern=_ID_PATTERN)
    label: str = Field(min_length=1)
    #: a folder made by build_transcript_index
    index_path: str = Field(min_length=1)
    visible: bool = True
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    #: the genes the layer starts with, the first on top (none: people pick)
    genes: list[TranscriptGeneConfig] = Field(default_factory=list, max_length=24)


class CellTypesConfig(StrictModel):
    """A table of a segmentation's cells by type (cell_index.read_cell_types): a column of the
    cells' ids (``id_column``, else found) and one of their types (``column``)."""

    types_id: str = Field(pattern=_ID_PATTERN)
    label: str | None = None
    #: a CSV, TSV or parquet file
    path: str = Field(min_length=1)
    column: str = Field(min_length=1)
    id_column: str | None = None
    #: a type's colour (others: the palette's, in turn)
    colors: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_colors(self) -> CellTypesConfig:
        for name, color in self.colors.items():
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
                raise ValueError(f"cell type {name!r}: a colour is #rrggbb")
        return self


class CellEmbeddingConfig(StrictModel):
    """An embedding of a segmentation's cells (a UMAP, of all of them or of some: a zoom): a
    table (CSV, TSV or parquet) of the cells' ids (``id_column``, else found) and their
    positions (``x``, ``y``), shown beside the map and linked to it."""

    embedding_id: str = Field(pattern=_ID_PATTERN)
    label: str | None = None
    path: str = Field(min_length=1)
    id_column: str | None = None
    x: str = "x"
    y: str = "y"


class CellLayerConfig(StrictModel):
    """A segmentation's cells (cell_index.py): their outlines zoomed in, a dot each zoomed
    out, in the layer's colour or by a table of their types."""

    layer_id: str = Field(pattern=_ID_PATTERN)
    label: str = Field(min_length=1)
    #: a folder made by build_cell_index
    index_path: str = Field(min_length=1)
    visible: bool = True
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    #: the outlines' colour (when no types colour them)
    color: str = Field(default="#ffffff", pattern=r"^#[0-9a-fA-F]{6}$")
    #: how opaque a cell's inside is when its type colours it (0: outlines only)
    fill_opacity: float = Field(default=0.35, ge=0.0, le=1.0)
    types: list[CellTypesConfig] = Field(default_factory=list)
    #: the types the layer opens coloured by (a ``types_id``; none: its colour)
    color_by: str | None = None
    embeddings: list[CellEmbeddingConfig] = Field(default_factory=list)
    #: the cells' counts by gene (an AnnData, CSC, in a zarr zip: 10x's
    #: csc_cell_feature_matrix): to colour the cells by a gene
    matrix_path: str | None = None

    @model_validator(mode="after")
    def validate_types(self) -> CellLayerConfig:
        ids = [t.types_id for t in self.types]
        if len(set(ids)) != len(ids):
            raise ValueError(f"cells {self.layer_id!r}: types named twice")
        named = [e.embedding_id for e in self.embeddings]
        if len(set(named)) != len(named):
            raise ValueError(f"cells {self.layer_id!r}: embeddings named twice")
        if self.color_by is not None and self.color_by not in ids:
            raise ValueError(f"cells {self.layer_id!r}: color_by names no types of it")
        return self


class FieldConfig(StrictModel):
    name: str = Field(pattern=_ID_PATTERN)
    value_type: Literal["str", "int", "float", "bool"]
    default: JsonFieldValue = None
    choices: list[JsonScalar] = Field(default_factory=list)
    choices_from: str | None = Field(default=None, pattern=_ID_PATTERN)
    required: bool = False
    multiple: bool = False
    minimum: int | float | None = None
    maximum: int | float | None = None

    @model_validator(mode="after")
    def validate_annotation_field(self) -> FieldConfig:
        if self.multiple and not (self.choices or self.choices_from):
            raise ValueError("multiple annotation fields require choices or choices_from")
        try:
            AnnotationField(
                name=self.name,
                value_type=self.value_type,
                default=self.default,
                choices=tuple(self.choices),
                required=self.required,
                multiple=self.multiple,
                minimum=self.minimum,
                maximum=self.maximum,
            )
        except (TypeError, ValueError) as error:
            raise ValueError(str(error)) from error
        return self

    def runtime_field(self) -> AnnotationField:
        return AnnotationField(
            name=self.name,
            value_type=self.value_type,
            default=self.default,
            choices=tuple(self.choices),
            required=self.required,
            multiple=self.multiple,
            minimum=self.minimum,
            maximum=self.maximum,
        )


class ComparisonConfig(StrictModel):
    reference_group_id: str = Field(pattern=_ID_PATTERN)
    type_mapping: dict[str, list[str]] = Field(default_factory=dict)
    provenance: dict[str, JsonScalar] = Field(default_factory=dict)


class VectorGroupConfig(StrictModel):
    group_id: str = Field(pattern=_ID_PATTERN)
    geometry_types: list[Literal["polygon", "point", "path"]] = Field(min_length=1)
    editable: bool
    reviewed_path: str | None = None
    draft_path: str | None = None
    export_path: str | None = None
    generated_initial_path: str | None = None
    label: str | None = None
    fields: list[FieldConfig] = Field(default_factory=list)
    fixed_properties: dict[str, JsonScalar] = Field(default_factory=dict)
    reviewed_field: str | None = None
    reviewed_value: JsonScalar = "reviewed"
    allow_empty_export: bool = False
    visible: bool = True
    opacity: float | None = Field(default=None, ge=0.0, le=1.0)
    color: str | None = None
    comparison: ComparisonConfig | None = None

    @model_validator(mode="after")
    def validate_group(self) -> VectorGroupConfig:
        if len(set(self.geometry_types)) != len(self.geometry_types):
            raise ValueError("geometry_types must not contain duplicates")
        field_names = [field.name for field in self.fields]
        if len(set(field_names)) != len(field_names):
            raise ValueError("annotation field names must be unique")
        collisions = set(field_names).intersection(self.fixed_properties)
        if collisions:
            raise ValueError(f"fields cannot also be fixed properties: {sorted(collisions)}")
        if "instance_id" in self.fixed_properties:
            raise ValueError("instance_id is reserved")
        if self.editable and (self.draft_path is None or self.export_path is None):
            raise ValueError("editable groups require draft_path and export_path")
        if not self.editable and (self.draft_path is not None or self.export_path is not None):
            raise ValueError("read-only groups cannot declare draft_path or export_path")
        if not self.editable and self.generated_initial_path is not None:
            raise ValueError("read-only groups cannot declare generated_initial_path")
        if self.reviewed_path is None and not self.editable:
            raise ValueError("read-only groups require reviewed_path")
        if self.reviewed_field is not None and self.reviewed_field not in field_names:
            raise ValueError("reviewed_field must name a declared field")
        self.fields = _resolve_field_choices(self.fields)
        return self


class AnnotationProfileConfig(StrictModel):
    type: Literal["cell_nucleus"]
    group_id: str = Field(pattern=_ID_PATTERN)
    nucleus_proposal_group_id: str | None = Field(default=None, pattern=_ID_PATTERN)
    # Histological zones (an editable polygon group with a `zone` choice field) that select the
    # transcript panel per transcript and per cell.
    zone_group_id: str | None = Field(default=None, pattern=_ID_PATTERN)


def _resolve_field_choices(fields: list[FieldConfig]) -> list[FieldConfig]:
    by_name = {field.name: field for field in fields}
    positions = {field.name: index for index, field in enumerate(fields)}
    for field in fields:
        reference = field.choices_from
        if reference is None:
            continue
        if field.choices:
            raise ValueError(f"field {field.name!r} cannot declare choices and choices_from")
        if reference == field.name:
            raise ValueError(f"field {field.name!r} choices_from cannot reference itself")
        if reference not in by_name:
            raise ValueError(f"field {field.name!r} choices_from names unknown field {reference!r}")

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(name: str) -> None:
        if name in visiting:
            raise ValueError("annotation field choices_from references must not be cyclic")
        if name in visited:
            return
        visiting.add(name)
        reference = by_name[name].choices_from
        if reference is not None and reference in by_name:
            visit(reference)
        visiting.remove(name)
        visited.add(name)

    for field in fields:
        visit(field.name)

    resolved: list[FieldConfig] = []
    for index, field in enumerate(fields):
        reference = field.choices_from
        if reference is None:
            resolved.append(field)
            continue
        if positions[reference] >= index:
            raise ValueError(f"field {field.name!r} choices_from must reference an earlier field")
        source = resolved[positions[reference]]
        if source.value_type != field.value_type:
            raise ValueError(f"field {field.name!r} choices_from has incompatible element type")
        if not source.choices:
            raise ValueError(
                f"field {field.name!r} choices_from source {reference!r} has no choices"
            )
        field = field.model_copy(update={"choices": list(source.choices)})
        field.runtime_field()
        resolved.append(field)
    return resolved


def _validate_annotation_profile(
    profile: AnnotationProfileConfig, groups: list[VectorGroupConfig]
) -> None:
    group = next((item for item in groups if item.group_id == profile.group_id), None)
    if group is None:
        raise ValueError(f"annotation_profile names unknown group {profile.group_id!r}")
    if not group.editable or group.geometry_types != ["polygon"]:
        raise ValueError("cell_nucleus annotation profile group must be editable and polygon-only")
    fields = {field.name: field for field in group.fields}
    required_names = {
        "annotation_kind",
        "cell_type",
        "cell_type_candidates",
        "parent_cell_id",
    }
    missing = sorted(required_names.difference(fields))
    if missing:
        raise ValueError(f"cell_nucleus annotation profile is missing fields: {missing}")

    annotation_kind = fields["annotation_kind"]
    if (
        annotation_kind.value_type != "str"
        or annotation_kind.multiple
        or not annotation_kind.required
        or annotation_kind.choices[:2] != ["Cell", "Nucleus"]
        or not set(annotation_kind.choices) <= {"Cell", "Nucleus", "Empty", "Type region"}
    ):
        raise ValueError(
            "annotation_kind must start with Cell and Nucleus, optionally followed by Empty and Type region"
        )
    cell_type = fields["cell_type"]
    if (
        cell_type.value_type != "str"
        or cell_type.multiple
        or cell_type.required
        or not cell_type.choices
    ):
        raise ValueError("cell_type must be an optional scalar string with choices")
    candidates = fields["cell_type_candidates"]
    if (
        candidates.value_type != "str"
        or not candidates.multiple
        or candidates.required
        or candidates.choices != cell_type.choices
    ):
        raise ValueError(
            "cell_type_candidates must be an optional multiple string with cell_type choices"
        )
    parent = fields["parent_cell_id"]
    if parent.value_type != "str" or parent.multiple or parent.required or parent.choices:
        raise ValueError("parent_cell_id must be an optional scalar string")
    if "Empty" in annotation_kind.choices:
        empty_region_type = fields.get("empty_region_type")
        if (
            empty_region_type is None
            or empty_region_type.value_type != "str"
            or empty_region_type.multiple
            or empty_region_type.required
            or not empty_region_type.choices
        ):
            raise ValueError(
                "profiles with Empty annotations require an optional scalar empty_region_type "
                "field with choices"
            )
    if profile.zone_group_id is not None:
        _validate_zone_group(profile, groups)
    if profile.nucleus_proposal_group_id is None:
        return
    proposals = next(
        (item for item in groups if item.group_id == profile.nucleus_proposal_group_id),
        None,
    )
    if proposals is None:
        raise ValueError(
            "annotation_profile names unknown nucleus proposal group "
            f"{profile.nucleus_proposal_group_id!r}"
        )
    if proposals.editable or proposals.geometry_types != ["polygon"]:
        raise ValueError("cell_nucleus proposal group must be read-only and polygon-only")
    if proposals.fixed_properties.get("annotation_kind") != "Nucleus":
        raise ValueError("cell_nucleus proposal group must fix annotation_kind to 'Nucleus'")


def _validate_zone_group(profile: AnnotationProfileConfig, groups: list[VectorGroupConfig]) -> None:
    if profile.zone_group_id in {profile.group_id, profile.nucleus_proposal_group_id}:
        raise ValueError("the zone group must differ from the cell and nucleus proposal groups")
    zones = next((item for item in groups if item.group_id == profile.zone_group_id), None)
    if zones is None:
        raise ValueError(f"annotation_profile names unknown zone group {profile.zone_group_id!r}")
    if not zones.editable or zones.geometry_types != ["polygon"]:
        raise ValueError("the zone group must be editable and polygon-only")
    field = next((item for item in zones.fields if item.name == ZONE_FIELD), None)
    if field is None or field.value_type != "str" or field.multiple or not field.choices:
        raise ValueError(f"the zone group needs a scalar string {ZONE_FIELD!r} field with choices")


def zone_choices(project: AnnotationProject) -> list[str]:
    """The project's zone vocabulary; empty without a zone group."""
    profile = project.config.annotation_profile
    if profile is None or profile.zone_group_id is None:
        return []
    group = project.group(profile.zone_group_id)
    field = next(item for item in group.config.fields if item.name == ZONE_FIELD)
    return [str(value) for value in field.choices]


class ProjectConfig(StrictModel):
    project_id: str = Field(pattern=_ID_PATTERN)
    title: str = Field(min_length=1)
    description: str = ""
    dataset_id: str = Field(min_length=1)
    output_path: str = Field(min_length=1)
    coordinate_extent: list[float] = Field(min_length=4, max_length=4)
    axis_convention: Literal["x_y"] = "x_y"
    units: str = Field(default="pixels", min_length=1)
    rasters: list[RasterConfig] = Field(min_length=1)
    overlays: list[OverlayConfig] = Field(default_factory=list)
    expressions: list[ExpressionConfig] = Field(default_factory=list)
    transcripts: list[TranscriptLayerConfig] = Field(default_factory=list)
    cells: list[CellLayerConfig] = Field(default_factory=list)
    groups: list[VectorGroupConfig] = Field(default_factory=list)
    annotation_profile: AnnotationProfileConfig | None = None
    depth_axis: DepthAxis | None = None
    #: the layers' order, top first, as keys (``raster:<id>``, ``expression:<id>``,
    #: ``overlay:<id>``, ``group:<id>``); those not named follow in the viewer's default order
    layer_order: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_project(self) -> ProjectConfig:
        if self.depth_axis is None and (
            any(raster.depth for raster in self.rasters)
            or any(overlay.depth_column for overlay in self.overlays)
        ):
            raise ValueError("Depth-aware layers require a project depth_axis")
        xmin, ymin, xmax, ymax = self.coordinate_extent
        if xmin >= xmax or ymin >= ymax:
            raise ValueError("coordinate_extent must be [xmin, ymin, xmax, ymax]")
        for label, values in (
            ("raster", [item.raster_id for item in self.rasters]),
            ("overlay", [item.overlay_id for item in self.overlays]),
            ("expression", [item.expression_id for item in self.expressions]),
            ("transcripts", [item.layer_id for item in self.transcripts]),
            ("cells", [item.layer_id for item in self.cells]),
            ("group", [item.group_id for item in self.groups]),
        ):
            if len(set(values)) != len(values):
                raise ValueError(f"duplicate {label} IDs in project {self.project_id!r}")
        if self.annotation_profile is not None:
            _validate_annotation_profile(self.annotation_profile, self.groups)
        keys = {
            *(f"raster:{item.raster_id}" for item in self.rasters),
            *(f"overlay:{item.overlay_id}" for item in self.overlays),
            *(f"expression:{item.expression_id}" for item in self.expressions),
            *(f"transcripts:{item.layer_id}" for item in self.transcripts),
            *(f"cells:{item.layer_id}" for item in self.cells),
            *(f"group:{item.group_id}" for item in self.groups),
        }
        if unknown := [key for key in self.layer_order if key not in keys]:
            raise ValueError(f"layer_order names no layer of the project: {unknown}")
        if len(set(self.layer_order)) != len(self.layer_order):
            raise ValueError("layer_order names a layer twice")
        return self


class BruegelManifest(StrictModel):
    schema_version: Literal[1]
    projects: list[ProjectConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_project_ids(self) -> BruegelManifest:
        identifiers = [project.project_id for project in self.projects]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("project IDs must be unique within a manifest")
        return self


@dataclass(frozen=True)
class ResolvedRaster:
    config: RasterConfig
    path: Path


@dataclass(frozen=True)
class ResolvedOverlay:
    config: OverlayConfig
    #: the table; of a transcript index its ``index.json`` (its folder: ``index_folder``)
    path: Path

    @property
    def index_folder(self) -> Path | None:
        return self.path.parent if self.config.format == "transcript_index" else None


@dataclass(frozen=True)
class ResolvedExpression:
    config: ExpressionConfig
    cache_path: Path


@dataclass(frozen=True)
class ResolvedTranscripts:
    config: TranscriptLayerConfig
    index_path: Path


@dataclass(frozen=True)
class ResolvedCells:
    config: CellLayerConfig
    index_path: Path
    #: the tables of types, by their id
    types: dict[str, Path]
    #: the tables of positions, by their id
    embeddings: dict[str, Path] = _field(default_factory=dict)
    #: the counts by gene, when it has them
    matrix: Path | None = None


@dataclass(frozen=True)
class ResolvedVectorGroup:
    config: VectorGroupConfig
    draft_path: Path | None
    reviewed_path: Path | None
    export_path: Path | None
    generated_initial_path: Path | None

    @property
    def fields(self) -> tuple[AnnotationField, ...]:
        return tuple(field.runtime_field() for field in self.config.fields)


@dataclass(frozen=True)
class AnnotationProject:
    config: ProjectConfig
    manifest_path: Path
    root: Path
    output_path: Path
    rasters: tuple[ResolvedRaster, ...]
    overlays: tuple[ResolvedOverlay, ...]
    expressions: tuple[ResolvedExpression, ...]
    groups: tuple[ResolvedVectorGroup, ...]
    transcripts: tuple[ResolvedTranscripts, ...] = ()
    cells: tuple[ResolvedCells, ...] = ()

    @property
    def project_id(self) -> str:
        return self.config.project_id

    @property
    def annotation_extent(self) -> tuple[float, float, float, float]:
        """Where saved polygons may lie: one display pixel inside the coordinate extent.

        The extent is the integer pixel window around a field, so it overhangs the field by
        up to a pixel; the inset keeps annotations inside the field itself.
        """
        xmin, ymin, xmax, ymax = self.config.coordinate_extent
        return (xmin + 1, ymin + 1, xmax - 1, ymax - 1)

    def group(self, group_id: str) -> ResolvedVectorGroup:
        try:
            return next(group for group in self.groups if group.config.group_id == group_id)
        except StopIteration as error:
            raise KeyError(group_id) from error

    def raster(self, raster_id: str) -> ResolvedRaster:
        try:
            return next(raster for raster in self.rasters if raster.config.raster_id == raster_id)
        except StopIteration as error:
            raise KeyError(raster_id) from error

    def overlay(self, overlay_id: str) -> ResolvedOverlay:
        try:
            return next(
                overlay for overlay in self.overlays if overlay.config.overlay_id == overlay_id
            )
        except StopIteration as error:
            raise KeyError(overlay_id) from error

    def cell_layer(self, layer_id: str) -> ResolvedCells:
        try:
            return next(c for c in self.cells if c.config.layer_id == layer_id)
        except StopIteration as error:
            raise KeyError(layer_id) from error

    def transcript_layer(self, layer_id: str) -> ResolvedTranscripts:
        try:
            return next(t for t in self.transcripts if t.config.layer_id == layer_id)
        except StopIteration as error:
            raise KeyError(layer_id) from error

    def expression(self, expression_id: str) -> ResolvedExpression:
        try:
            return next(
                expression
                for expression in self.expressions
                if expression.config.expression_id == expression_id
            )
        except StopIteration as error:
            raise KeyError(expression_id) from error


class ProjectCatalog:
    """Projects by ID; a catalog with discovery roots follows later manifest changes."""

    def __init__(self, projects: list[AnnotationProject], roots: list[str | Path] = ()) -> None:
        self._roots = list(roots)
        self._set(projects)

    def _set(self, projects: list[AnnotationProject]) -> None:
        stamps = {
            project.manifest_path: _manifest_stamp(project.manifest_path) for project in projects
        }
        self._state = ({project.project_id: project for project in projects}, stamps)

    def refresh(self) -> None:
        """Rediscover manifests under the roots, picking up added, changed and removed projects."""
        if self._roots:
            self._set(_discover_projects(self._roots))

    def __iter__(self):
        return iter(self._state[0].values())

    def __len__(self) -> int:
        return len(self._state[0])

    def get(self, project_id: str) -> AnnotationProject:
        projects, stamps = self._state
        project = projects.get(project_id)
        if self._roots and (
            project is None
            or _manifest_stamp(project.manifest_path) != stamps[project.manifest_path]
        ):
            self.refresh()
            project = self._state[0].get(project_id)
        if project is None:
            raise KeyError(project_id)
        return with_imported_groups(project)


def _manifest_stamp(path: Path) -> tuple[int, int] | None:
    try:
        status = path.stat()
    except FileNotFoundError:
        return None
    return status.st_mtime_ns, status.st_size


def with_imported_groups(project: AnnotationProject) -> AnnotationProject:
    """Read independently published, read-only layers without changing source manifests."""
    groups = list(project.groups)
    ids = {group.config.group_id for group in groups}
    for path in sorted((project.output_path / "imports").glob("*/layer.json")):
        _reject_symlink_path(project.output_path, path, "imported layer")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1 or payload.get("project_id") != project.project_id:
            raise ManifestError(f"imported layer has an incompatible project identity: {path}")
        config = VectorGroupConfig.model_validate(payload["group"])
        if config.editable or config.group_id in ids:
            raise ManifestError(f"imported layer must be read-only with a unique ID: {path}")
        group = _resolve_group(path.parent, project.output_path, config)
        if config.comparison and config.comparison.reference_group_id not in ids:
            raise ManifestError(f"imported comparison names an unknown reference group: {path}")
        groups.append(group)
        ids.add(config.group_id)
    return replace(project, groups=tuple(groups))


def discover_annotation_projects(roots: list[str | Path]) -> ProjectCatalog:
    """Recursively discover and fully validate Bruegel v1 manifests."""

    return ProjectCatalog(_discover_projects(roots), roots)


def _manifest_paths(root: Path) -> list[Path]:
    """`bruegel.toml` files below root, skipping hidden, cache and package directories."""
    found = []
    for directory, subdirectories, files in os.walk(root):
        subdirectories[:] = [
            name
            for name in subdirectories
            if not name.startswith(".") and name not in {"node_modules", "__pycache__"}
        ]
        if "bruegel.toml" in files:
            found.append(Path(directory) / "bruegel.toml")
    return found


def _discover_projects(roots: list[str | Path]) -> list[AnnotationProject]:
    if not roots:
        raise ManifestError("at least one discovery root is required")
    manifests: list[Path] = []
    for supplied_root in roots:
        root = Path(supplied_root)
        if not root.is_dir():
            raise ManifestError(f"discovery root is not a directory: {root}")
        if root.is_symlink():
            raise ManifestError(f"discovery root must not be a symlink: {root}")
        resolved_root = root.resolve()
        _reject_symlink_path(resolved_root.parent, resolved_root, "discovery root")
        manifests.extend(_manifest_paths(resolved_root))

    projects: list[AnnotationProject] = []
    seen_ids: dict[str, Path] = {}
    seen_outputs: dict[Path, str] = {}
    for manifest_path in sorted(set(manifests)):
        if manifest_path.is_symlink():
            raise ManifestError(f"manifest must not be a symlink: {manifest_path}")
        manifest = load_manifest(manifest_path)
        for config in manifest.projects:
            previous = seen_ids.get(config.project_id)
            if previous is not None:
                raise ManifestError(
                    f"duplicate project ID {config.project_id!r} in {previous} and {manifest_path}"
                )
            project = _resolve_project(manifest_path, config)
            for previous_output, owner in seen_outputs.items():
                if project.output_path.is_relative_to(
                    previous_output
                ) or previous_output.is_relative_to(project.output_path):
                    raise ManifestError(
                        f"projects {owner!r} and {config.project_id!r} have conflicting "
                        f"output paths {previous_output} and {project.output_path}"
                    )
            seen_ids[config.project_id] = manifest_path
            seen_outputs[project.output_path] = config.project_id
            projects.append(project)
    return projects


def load_manifest(path: str | Path) -> BruegelManifest:
    path = Path(path)
    try:
        with path.open("rb") as handle:
            payload: Any = tomllib.load(handle)
        return BruegelManifest.model_validate(payload)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ManifestError(f"cannot read {path}: {error}") from error
    except ValueError as error:
        raise ManifestError(f"invalid {path}: {error}") from error


def project_from_config(
    config: ProjectConfig | dict, root: str | Path, output_root: str | Path | None = None
) -> AnnotationProject:
    """A project a host made itself, without a ``bruegel.toml``: ``config`` as one
    ``[[projects]]`` entry of a manifest, its paths relative to ``root`` (or ``output://``),
    checked as a manifest's are. The host keeps it in its own catalog.

    ``output_root``: where what is written lives, apart from what is read (ALN: a person's
    drafts, apart from a cache that may be removed). The groups' paths are then relative to
    it, and it is the project's output path."""
    if not isinstance(config, ProjectConfig):
        config = ProjectConfig.model_validate(config)
    root = Path(root).resolve()
    if output_root is None:
        return _resolve_project(root / "<host>", config)
    output = Path(output_root).resolve()
    read = _resolve_project(
        root / "<host>", config.model_copy(update={"groups": [], "output_path": "."})
    )
    groups = tuple(_resolve_group(output, output, group) for group in config.groups)
    return replace(read, config=config, output_path=output, groups=groups)


def _resolve_project(manifest_path: Path, config: ProjectConfig) -> AnnotationProject:
    root = manifest_path.parent.resolve()
    output_path = _resolve_confined(root, config.output_path, "output_path")
    rasters = tuple(
        ResolvedRaster(
            raster,
            _resolve_confined(root, raster.path, f"raster {raster.raster_id!r}"),
        )
        for raster in config.rasters
    )
    for raster in rasters:
        if not raster.path.exists() and not raster.path.is_relative_to(output_path):
            raise ManifestError(f"raster {raster.config.raster_id!r} does not exist: {raster.path}")
        packed = raster.path.name.endswith(".zarr.zip")
        if raster.path.exists() and not (raster.path.is_file() if packed
                                         else raster.path.is_dir()):
            raise ManifestError(f"OME-Zarr raster is not a directory or a .zarr.zip file: "
                                f"{raster.path}")
        if not raster.path.name.endswith(".zarr") and not packed:
            raise ManifestError(f"OME-Zarr raster is not a .zarr directory or a .zarr.zip "
                                f"file: {raster.path}")

    overlays = tuple(
        ResolvedOverlay(
            overlay,
            _resolve_confined(root, overlay.path, f"overlay {overlay.overlay_id!r}")
            / ("index.json" if overlay.format == "transcript_index" else ""),
        )
        for overlay in config.overlays
    )
    for overlay in overlays:
        if overlay.index_folder is not None:
            continue
        if not overlay.path.exists() and not overlay.path.is_relative_to(output_path):
            raise ManifestError(
                f"overlay {overlay.config.overlay_id!r} does not exist: {overlay.path}"
            )
        suffix = overlay.path.suffix.lower().removeprefix(".")
        if (
            overlay.path.exists() and not overlay.path.is_file()
        ) or suffix != overlay.config.format:
            raise ManifestError(
                f"overlay {overlay.config.overlay_id!r} must be a .{overlay.config.format} file"
            )

    expressions = tuple(
        ResolvedExpression(
            expression,
            _resolve_confined(
                root, expression.cache_path, f"expression {expression.expression_id!r}"
            ),
        )
        for expression in config.expressions
    )
    for expression in expressions:
        if not expression.cache_path.is_relative_to(output_path):
            raise ManifestError(
                f"expression {expression.config.expression_id!r} cache_path must be below output_path"
            )
        if expression.cache_path.exists() and not (
            expression.cache_path.is_file() if is_zip(expression.cache_path)
            else expression.cache_path.is_dir()
        ):
            raise ManifestError(
                f"expression {expression.config.expression_id!r} cache_path must be a directory "
                "or a .zip file"
            )

    groups = tuple(_resolve_group(root, output_path, group) for group in config.groups)
    writable_paths: dict[Path, str] = {}
    for group in groups:
        for role, path in (
            ("draft", group.draft_path),
            ("export", group.export_path),
            ("initial", group.generated_initial_path),
        ):
            if path is None:
                continue
            previous = writable_paths.get(path)
            if previous is not None:
                raise ManifestError(
                    f"group write paths conflict: {previous} and {group.config.group_id}"
                )
            writable_paths[path] = f"{group.config.group_id}:{role}"
    return AnnotationProject(
        config=config,
        manifest_path=manifest_path.resolve(),
        root=root,
        output_path=output_path,
        rasters=rasters,
        overlays=overlays,
        expressions=expressions,
        groups=groups,
        transcripts=tuple(
            ResolvedTranscripts(
                layer,
                _resolve_confined(root, layer.index_path, f"transcripts {layer.layer_id!r}"),
            )
            for layer in config.transcripts
        ),
        cells=tuple(
            ResolvedCells(
                layer,
                _resolve_confined(root, layer.index_path, f"cells {layer.layer_id!r}"),
                {t.types_id: _resolve_confined(root, t.path,
                                               f"cells {layer.layer_id!r} types {t.types_id!r}")
                 for t in layer.types},
                {e.embedding_id: _resolve_confined(
                    root, e.path, f"cells {layer.layer_id!r} embedding {e.embedding_id!r}")
                 for e in layer.embeddings},
                (_resolve_confined(root, layer.matrix_path, f"cells {layer.layer_id!r} matrix")
                 if layer.matrix_path else None),
            )
            for layer in config.cells
        ),
    )


def _resolve_group(root: Path, output: Path, config: VectorGroupConfig) -> ResolvedVectorGroup:
    draft = (
        _resolve_confined(root, config.draft_path, f"group {config.group_id!r} draft_path")
        if config.draft_path
        else None
    )
    reviewed = (
        _resolve_confined(root, config.reviewed_path, f"group {config.group_id!r} reviewed_path")
        if config.reviewed_path
        else None
    )
    export = (
        _resolve_confined(root, config.export_path, f"group {config.group_id!r} export_path")
        if config.export_path
        else None
    )
    initial = (
        _resolve_confined(
            root,
            config.generated_initial_path,
            f"group {config.group_id!r} generated_initial_path",
        )
        if config.generated_initial_path
        else None
    )
    if draft is not None and not draft.is_relative_to(output):
        raise ManifestError(f"group {config.group_id!r} draft_path must be below output_path")
    if initial is not None and not initial.is_relative_to(output):
        raise ManifestError(
            f"group {config.group_id!r} generated_initial_path must be below output_path"
        )
    for role, path in (
        ("draft_path", draft),
        ("reviewed_path", reviewed),
        ("export_path", export),
        ("generated_initial_path", initial),
    ):
        if path is not None and path.suffix.lower() not in {".geojson", ".json"}:
            raise ManifestError(f"group {config.group_id!r} {role} must be GeoJSON")
    return ResolvedVectorGroup(config, draft, reviewed, export, initial)


def _resolve_confined(
    root: Path,
    value: str,
    role: str,
    *,
    must_exist: bool = False,
) -> Path:
    if value.startswith("output://"):
        path = _resolve_output_uri(value, role)
        if must_exist and not path.exists():
            raise ManifestError(f"{role} does not exist: {path}")
        return path
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ManifestError(f"{role} must be a root-relative confined path")
    path = root.joinpath(candidate)
    _reject_symlink_path(root, path, role)
    resolved = path.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ManifestError(f"{role} escapes the manifest root")
    if must_exist and not resolved.exists():
        raise ManifestError(f"{role} does not exist: {resolved}")
    return resolved


def _resolve_output_uri(value: str, role: str) -> Path:
    relative = Path(value.removeprefix("output://"))
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ManifestError(f"{role} contains an invalid output URI")
    output_root = os.environ.get("IOMIX_OUTPUT_ROOT")
    if not output_root:
        raise ManifestError(f"{role} uses an output URI but IOMIX_OUTPUT_ROOT is not configured")
    root = Path(output_root).expanduser().resolve()
    path = root.joinpath(relative)
    _reject_symlink_path(root, path, role)
    resolved = path.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ManifestError(f"{role} escapes the output root")
    return resolved


def _reject_symlink_path(root: Path, path: Path, role: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise ManifestError(f"{role} escapes its declared root") from error
    current = root.absolute()
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ManifestError(f"{role} must not traverse a symlink: {current}")


__all__ = [
    "AnnotationProject",
    "BruegelManifest",
    "ManifestError",
    "ProjectCatalog",
    "discover_annotation_projects",
    "load_manifest",
    "project_from_config",
    "zone_choices",
]
