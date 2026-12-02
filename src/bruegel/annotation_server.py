from __future__ import annotations

import fcntl
import hashlib
import io
import json
import math
import os
import re
import secrets
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal
from urllib.parse import quote, urlencode, urlsplit

import numpy as np
from fastapi import FastAPI, Header, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from shapely import intersects_xy, union_all
from shapely.errors import ShapelyError
from shapely.geometry import MultiPolygon, Polygon, box, shape
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.concurrency import run_in_threadpool

from . import _stores as stores
from . import raster_channels
from ._shared_files import open_shared
from ._tile_cache import TileCache
from .drawing import channel_values as _channel_values
from .drawing import draw_points
from .drawing import expression_grid as _expression_grid
from .drawing import expression_lattice as _expression_lattice
from .drawing import expression_sites as _expression_sites
from .drawing import genes_layer as _genes_layer
from .drawing import lattice as _lattice
from .drawing import values_rgba
from .expression_cache import read_expression_cache
from .view import overlay_values
from .annotation_assistance import register_annotation_assistance_routes
from .annotation_panels import PanelHost, register_panel_routes
from .annotation_profiles import (
    CellNucleusDiagnostic,
    reconcile_cell_nucleus_annotations,
    upgrade_legacy_cell_nucleus_annotations,
    validate_cell_nucleus_annotations,
)
from .annotation_projects import (
    AnnotationProject,
    ComparisonConfig,
    ManifestError,
    ProjectCatalog,
    ResolvedExpression,
    ResolvedOverlay,
    ResolvedVectorGroup,
    discover_annotation_projects,
    zone_choices,
)
from .annotation_zones import ZoneIndex, build_zone_index
from .annotations import (
    VectorAnnotation,
    annotations_to_geojson,
    normalize_polygon_annotations,
    validate_annotations_geojson,
    write_annotations_geojson,
)
from .depth import DepthAxis, DepthRange
from .direct_view import DirectViewError, resolve_direct_view
from .project_management import register_project_management_routes
from .typing_comparison import compare_type_areas, compare_typings

EMPTY_GEOJSON: dict[str, Any] = {"type": "FeatureCollection", "features": []}
MAX_REQUEST_BYTES = 12 * 1024 * 1024
TILE_SIZE = 512
RASTER_RENDERER_VERSION = "jpeg-raster-v3"
# Full-resolution colour (4:4:4) keeps thin coloured lines and nucleus edges crisp.
RASTER_JPEG_QUALITY = 95
_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_GROUP_COLORS = ("#ef8354", "#38bdf8", "#a78bfa", "#2dd4bf", "#facc15", "#fb7185")
_OVERLAY_RENDERER_VERSION = 7  # 7: a minimum the config says hides the bins at or below it
_EXPRESSION_RENDERER_VERSION = 8  # 7: sites on no grid as Voronoi cells; 8: their size
_POINT_OVERZOOM_LEVELS = 3
_OVERLAY_CACHE_SIZE = 8
_CATEGORY_INDEX_CACHE_SIZE = 8
_CATEGORY_SELECTION_CACHE_SIZE = 16
_TRANSCRIPT_OVERLAY_CACHE_SIZE = 4
_FEATURE_CACHE_SIZE = 32
_RENDERED_TILE_CACHE_BYTES = 64 * 1024 * 1024
_MAX_SELECTED_CATEGORIES = 128
_MAX_STYLE_CATEGORIES = 512
_CATEGORY_STYLE_CACHE_SIZE = 256
_ZONE_CACHE_SIZE = 16
_MAX_NUCLEUS_PROPOSAL_SELECTION = 10_000
_NUCLEUS_PROPOSAL_OVERLAP_FRACTION = 0.5
_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


def _substantially_overlaps(left: BaseGeometry, right: BaseGeometry) -> bool:
    smaller_area = min(left.area, right.area)
    return (
        smaller_area > 0
        and left.intersection(right).area / smaller_area >= _NUCLEUS_PROPOSAL_OVERLAP_FRACTION
    )


class ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ErrorBody(ApiModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(ApiModel):
    error: ErrorBody


class EvaluationView(ApiModel):
    project_id: str
    dataset_id: str
    title: str
    href: str


class EvaluationViews(ApiModel):
    schema_id: Literal["bruegel.evaluation_views"] = "bruegel.evaluation_views"
    schema_version: Literal[1] = 1
    evaluation_id: str
    views: list[EvaluationView]


class AnnotationProgress(ApiModel):
    """How far a cell-and-nucleus field has been annotated, for the project overview."""

    cells: int
    typed_cells: int
    nuclei: int
    nuclei_without_cell: int
    empty_regions: int
    type_regions: int
    # Share of the field's area inside cells or empty regions.
    area_fraction: float
    # Cellpose nucleus proposals whose centre lies inside a drawn cell, when proposals exist.
    proposals: int | None
    proposals_in_cells: int | None
    # Cell-type vocabulary in display order, so the overview colours types as the editor does.
    cell_types: list[str]
    type_counts: dict[str, int]
    edited_at: float | None


class ProjectSummary(ApiModel):
    project_id: str
    title: str
    description: str
    dataset_id: str
    raster_count: int
    overlay_count: int
    expression_count: int
    group_count: int
    progress: AnnotationProgress | None
    href: str


class DashboardResponse(ApiModel):
    projects: list[ProjectSummary]
    csrf_token: str
    restart_available: bool


class RasterChannelDescriptor(ApiModel):
    index: int
    name: str
    color: str
    vmin: float
    vmax: float
    visible: bool


class RasterDescriptor(ApiModel):
    #: a fluorescence image's channels, each in its colour over its range (empty: an RGB
    #: picture); the tile's address then takes channel=<index>:<rrggbb>:<low>:<high> each
    channel_display: list[RasterChannelDescriptor] = Field(default_factory=list)
    #: a channel's histogram over the whole slide: {channel}
    channel_histogram_url: str = ""
    depth: bool = False
    raster_id: str
    label: str
    available: bool
    width: int
    height: int
    level_count: int
    level_shapes_cyx: list[list[int]]
    channels: list[int]
    visible: bool
    opacity: float
    tile_size: int
    tile_url: str


class OverlayDescriptor(ApiModel):
    depth: bool = False
    overlay_id: str
    label: str
    format: Literal["parquet", "npz", "transcript_index"]
    available: bool
    visible: bool
    opacity: float
    tile_url: str
    category_column: str | None = None
    category_scaling_required: bool = False
    category_search_url: str | None = None
    category_tile_url: str | None = None
    # POST a per-zone colour style here and fetch category tiles with ?style=<digest>.
    category_style_url: str | None = None
    transcript_enrichment_url: str | None = None
    cell_density_url: str | None = None


class OverlayCategory(ApiModel):
    name: str
    count: int
    scaling_count: int | None = None


class OverlayCategorySearchResponse(ApiModel):
    overlay_id: str
    query: str
    categories: list[OverlayCategory]


class CategoryStyleEntry(ApiModel):
    gene: str
    color: str
    size: float


class CategoryStyleRequest(ApiModel):
    """Gene colours outside every zone (fallback) and inside each named zone."""

    fallback: list[CategoryStyleEntry] = Field(
        default_factory=list, max_length=_MAX_SELECTED_CATEGORIES
    )
    zones: dict[
        str, Annotated[list[CategoryStyleEntry], Field(max_length=_MAX_SELECTED_CATEGORIES)]
    ] = Field(default_factory=dict, max_length=100)


class CategoryStyleResponse(ApiModel):
    style: str


class AnnotationRegion(ApiModel):
    annotation_id: str = Field(min_length=1, max_length=512)
    geometry: dict[str, Any]


class TranscriptEnrichmentRequest(ApiModel):
    target: AnnotationRegion
    reference_mode: Literal["annotated_cells", "field", "annotation"]
    references: list[AnnotationRegion] = Field(default_factory=list, max_length=10_000)
    limit: int = Field(default=200, ge=1, le=1_000)


class TranscriptEnrichmentFeature(ApiModel):
    feature: str
    target_count: int
    reference_count: int
    target_fraction: float
    reference_fraction: float
    log2_enrichment: float
    p_value: float
    adjusted_p_value: float


class TranscriptEnrichmentResponse(ApiModel):
    depth: DepthRange | None = None
    overlay_id: str
    target_annotation_id: str
    reference_mode: Literal["annotated_cells", "field", "annotation"]
    reference_annotation_ids: list[str]
    target_total: int
    reference_total: int
    tested_feature_count: int
    features: list[TranscriptEnrichmentFeature]
    warning: str


class CellTranscriptDensityRequest(ApiModel):
    feature: str = Field(min_length=1, max_length=256)
    cells: list[AnnotationRegion] = Field(min_length=1, max_length=10_000)


class CellTranscriptDensityValue(ApiModel):
    annotation_id: str
    count: int
    area: float
    density: float


class CellTranscriptDensityResponse(ApiModel):
    depth: DepthRange | None = None
    overlay_id: str
    feature: str
    area_unit: str
    area_scale: float
    cells: list[CellTranscriptDensityValue]


class FieldDescriptor(ApiModel):
    name: str
    value_type: Literal["str", "int", "float", "bool"]
    default: Any = None
    choices: list[Any]
    required: bool
    multiple: bool
    minimum: int | float | None = None
    maximum: int | float | None = None


class GroupDescriptor(ApiModel):
    group_id: str
    label: str
    geometry_types: list[Literal["polygon", "point", "path"]]
    editable: bool
    fields: list[FieldDescriptor]
    fixed_properties: dict[str, Any]
    reviewed_field: str | None
    reviewed_value: Any = None
    visible: bool
    opacity: float
    color: str
    url: str
    export_url: str | None
    import_initial_url: str | None
    normalize_polygons_url: str | None
    initial_available: bool
    initial_revision: str | None
    draft_exists: bool
    comparison: ComparisonConfig | None = None
    comparison_url: str | None = None


class ExpressionNormalization(ApiModel):
    #: log1p(count / library size * target sum), or log1p(count) (bins of a few counts, 2 um)
    method: Literal["log1p_library_size", "log1p_count"] = "log1p_library_size"
    layer: str
    target_sum: float | None = None


class ExpressionFeature(ApiModel):
    feature_index: int
    feature_id: str
    feature_symbol: str | None = None
    nonzero_count: int
    default_vmin: float = 0.0
    default_vmax: float


class ExpressionStartSet(ApiModel):
    name: str
    features: list[ExpressionFeature]


class ExpressionStartGene(ApiModel):
    """A gene the layer starts with, as its project's config names it; of a marker set its
    first gene, and ``set`` its genes."""

    feature: ExpressionFeature
    color: str
    vmin: float
    vmax: float
    set: ExpressionStartSet | None = None
    size: float | None = None
    visible: bool = True


class ExpressionDescriptor(ApiModel):
    expression_id: str
    label: str
    available: bool
    diagnostics: list[str]
    visible: bool
    opacity: float
    normalization: ExpressionNormalization | None
    search_url: str
    tile_url: str
    #: several genes at once: {z}/{x}/{y}, then ?gene=<index>:<rrggbb>:<low>:<high> per gene
    genes_tile_url: str = ""
    #: a gene's histogram: {feature_index}
    histogram_url: str = ""
    #: a marker set's histogram: {features}, its genes' indices joined by "+"
    set_histogram_url: str = ""
    #: the genes named in a list (symbols or ids): ?names=<a,b,c>
    resolve_url: str = ""
    #: the slide's capture area, image pixels (x, y): the outline where the data can be
    outline: list[list[float]] | None = None
    #: the genes the layer starts with (its config's), the first on top; a name that is no
    #: gene of the layer is left out and said in diagnostics
    genes: list[ExpressionStartGene] = Field(default_factory=list)


class ExpressionSearchResponse(ApiModel):
    expression_id: str
    query: str
    features: list[ExpressionFeature]


class TranscriptGene(ApiModel):
    index: int
    name: str
    #: its transcripts in the whole section
    total: int


class TranscriptStartGene(ApiModel):
    gene: TranscriptGene
    color: str
    size: float


class CellTypesDescriptor(ApiModel):
    """A table of the cells' types: each cell's type at ``url`` (binary: a JSON header with the
    types and their counts, then a uint16 a cell, by the cell's number; 65535: none)."""

    types_id: str
    label: str
    url: str
    #: a type's colour as the project names it (others: the viewer's palette, in turn)
    colors: dict[str, str] = Field(default_factory=dict)


class CellEmbeddingDescriptor(ApiModel):
    """An embedding of the cells (a UMAP): each cell's position at ``url`` (binary: a JSON
    header with how many it places and their extent, then x and y as float32, by the cell's
    number; NaN for the cells it leaves out)."""

    embedding_id: str
    label: str
    url: str


class CellLayerDescriptor(ApiModel):
    """A segmentation's cells (cell_index.py): the browser asks for a tile's cells, outlines on
    the finest ``outline_levels`` levels and a dot at each cell's centre on the coarser ones,
    and colours them by a table of their types or in the layer's colour."""

    layer_id: str
    label: str
    available: bool
    visible: bool
    opacity: float
    color: str = "#ffffff"
    fill_opacity: float = 0.35
    #: {level}/{x}/{y}: little-endian binary: a JSON header's length (4 bytes), the header
    #: (mode, n, points, rings), the cells' numbers (uint32), for outlines the rings' starts
    #: (uint32), x and y (float32), for outlines a byte a ring (1: its outside)
    tile_url: str = ""
    #: the cell under a point: ?x=&y= (project units)
    at_url: str = ""
    tile_size: int = 512
    levels: int = 0
    #: levels 0 .. outline_levels - 1 send outlines, the coarser ones dots
    outline_levels: int = 0
    cells: int = 0
    #: outlines repaired (they were invalid) and cells left out (no outline)
    repaired: int = 0
    dropped: int = 0
    #: of a segmentation with an outline a plane: the plane shown
    plane: int | None = None
    types: list[CellTypesDescriptor] = Field(default_factory=list)
    color_by: str | None = None
    #: its embeddings, shown beside the map
    embeddings: list[CellEmbeddingDescriptor] = Field(default_factory=list)
    #: each cell's centre (binary: a JSON header, then x and y as float32, by the cell's
    #: number): to select cells by drawing around them, and to find one on the map
    centres_url: str = ""
    #: with counts by gene: genes by their name (?q=), and a gene's count in each cell
    #: (?name=; binary: a JSON header with its highest value, then a float32 a cell)
    gene_search_url: str = ""
    gene_url: str = ""
    diagnostics: list[str] = Field(default_factory=list)


class TranscriptCertainty(ApiModel):
    """A certainty to choose: transcripts at or above ``score`` (None: all of them), the share
    of the genes' transcripts that keeps, and the share of those likely misidentified (from the
    blank barcodes; None without them)."""

    score: float | None = None
    kept: float = 1.0
    misidentified: float | None = None
    #: a quality's step it is (Q ≥ 20), when the scores are a quality
    label: str | None = None


#: a region's whole field, for its top genes in a section (a transcript index overlay): this
#: many project pixels a side around it (about 200 µm at 0.2125 µm a pixel, a manual field)
ENRICHMENT_FIELD = 1024


class TranscriptLayerDescriptor(ApiModel):
    """Transcripts as puncta (transcript_index.py): the browser asks for a tile's transcripts
    of the genes shown and draws each a dot."""

    layer_id: str
    label: str
    available: bool
    visible: bool
    opacity: float
    #: {level}/{x}/{y}: then ?genes=<i,j,...> (or all=1), and zmin, zmax, smin; little-endian
    #: binary: a JSON header's length (4 bytes), the header, x, y, z (float32), gene (uint16)
    tile_url: str = ""
    #: genes by name: ?q=<start of a name>
    search_url: str = ""
    #: genes named in a list: ?names=<a,b,c>
    resolve_url: str = ""
    #: every gene's name, by its number (to say which gene a dot is)
    names_url: str = ""
    #: a tile at level 0 in project units; a tile of level n is 2**n of them a side
    tile_size: int = 512
    levels: int = 0
    transcripts: int = 0
    genes_count: int = 0
    #: the planes the transcripts are in (when few), else None; z's range
    planes: list[float] | None = None
    z_range: list[float] = Field(default_factory=list)
    #: zoomed out: at most this many of a gene a tile; of all transcripts
    gene_cap: int = 0
    all_cap: int = 0
    #: the certainties to choose from (smin), the first all transcripts; empty without scores
    certainty: list[TranscriptCertainty] = Field(default_factory=list)
    genes: list[TranscriptStartGene] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)


class ExpressionResolveResponse(ApiModel):
    #: the genes named, in the list's order (each once)
    features: list[ExpressionFeature]
    #: the names that are no gene of this layer
    missing: list[str]


class AnnotationProfileDescriptor(ApiModel):
    type: Literal["cell_nucleus"]
    group_id: str
    nucleus_proposal_group_id: str | None = None
    zone_group_id: str | None = None
    accept_nucleus_proposals_url: str | None = None


class ProjectDescriptor(ApiModel):
    depth_axis: DepthAxis | None = None
    schema_version: Literal[1] = 1
    project_id: str
    title: str
    description: str
    dataset_id: str
    coordinate_system: str
    coordinate_extent: list[float]
    axis_convention: Literal["x_y"]
    units: str
    csrf_token: str
    restart_available: bool
    annotation_profile: AnnotationProfileDescriptor | None
    rasters: list[RasterDescriptor]
    overlays: list[OverlayDescriptor]
    expressions: list[ExpressionDescriptor]
    #: transcripts as puncta
    transcripts: list[TranscriptLayerDescriptor] = Field(default_factory=list)
    #: segmentations: their cells
    cells: list[CellLayerDescriptor] = Field(default_factory=list)
    #: the layers' order the config gives, top first (keys as the viewer's layer list has them)
    layer_order: list[str] = Field(default_factory=list)
    groups: list[GroupDescriptor]
    #: the mode a project opens in the first time (a host's choice); else annotation when a
    #: group can be edited
    default_mode: Literal["annotation", "exploration"] | None = None
    #: what the button that exports a reviewed group says (a host's word; ALN: "Save to
    #: experiment"); else "Export reviewed"
    export_label: str | None = None


class GroupPutRequest(ApiModel):
    geojson: dict[str, Any]


class GroupChangesRequest(ApiModel):
    upsert: list[dict[str, Any]] = Field(default_factory=list)
    delete: list[Annotated[str, Field(min_length=1)]] = Field(default_factory=list)


class AnnotationDiagnostic(ApiModel):
    code: Literal["multiple_containing_cells"]
    nucleus_id: str
    parent_cell_id: str
    containing_cell_ids: list[str]


class GroupResponse(ApiModel):
    group_id: str
    editable: bool
    origin: Literal["draft", "reviewed", "generated_initial", "empty"]
    revision: str
    initial_available: bool
    initial_revision: str | None
    draft_exists: bool
    geojson: dict[str, Any]
    diagnostics: list[AnnotationDiagnostic]


class GroupWriteResponse(ApiModel):
    group_id: str
    revision: str
    geojson: dict[str, Any]
    diagnostics: list[AnnotationDiagnostic]


class GroupChangesResponse(ApiModel):
    """The saved revision and every feature it added, changed or removed, sorted by ID."""

    group_id: str
    revision: str
    changed: list[dict[str, Any]]
    deleted: list[str]
    diagnostics: list[AnnotationDiagnostic]


class NucleusProposalAcceptRequest(ApiModel):
    proposal_revision: str = Field(min_length=1)
    viewport_extent: list[float] = Field(min_length=4, max_length=4)
    proposal_instance_ids: list[Annotated[str, Field(min_length=1)]] | None = Field(
        default=None, max_length=_MAX_NUCLEUS_PROPOSAL_SELECTION
    )

    @field_validator("proposal_instance_ids")
    @classmethod
    def validate_unique_proposal_instance_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(value) != len(set(value)):
            raise ValueError("proposal_instance_ids must be unique")
        return value


class NucleusProposalAcceptResponse(GroupWriteResponse):
    added: int
    skipped_occupied: int
    skipped_overlap: int
    skipped_empty: int
    skipped_outside_viewport: int


class PolygonNormalizationResponse(GroupWriteResponse):
    changed_feature_ids: list[str]


class ExportResponse(ApiModel):
    group_id: str
    source_revision: str
    export_revision: str
    exported_features: int


class BackendError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.details = details or {}


@dataclass(frozen=True)
class _CurrentGroup:
    payload: dict[str, Any]
    origin: Literal["draft", "reviewed", "generated_initial", "empty"]
    revision: str
    diagnostics: tuple[CellNucleusDiagnostic, ...] = ()


@dataclass(frozen=True)
class _NormalizedGroup:
    payload: dict[str, Any]
    annotations: tuple[VectorAnnotation, ...]
    diagnostics: tuple[CellNucleusDiagnostic, ...] = ()


@dataclass(frozen=True)
class _ExpressionCache:
    identity: str
    completion: dict[str, Any]
    coordinates_yx: Any
    data: Any
    indices: Any
    indptr: Any
    features: tuple[ExpressionFeature, ...]


class FilesystemGroupStore:
    """Bruegel-owned, optimistic and project-locked GeoJSON persistence."""

    def __init__(self) -> None:
        # Normalized group files, reused while the file and its group config are unchanged.
        self._normalized_files: dict[Path, tuple[tuple[int, ...], Any, _CurrentGroup]] = {}

    def current(self, project: AnnotationProject, group: ResolvedVectorGroup) -> _CurrentGroup:
        for origin, path in (
            ("draft", group.draft_path),
            ("reviewed", group.reviewed_path),
            ("generated_initial", group.generated_initial_path),
        ):
            if path is not None:
                _assert_runtime_path(project, path)
            if path is not None and path.is_file():
                stamp = _file_stamp(path)
                cached = self._normalized_files.get(path)
                if cached is not None and cached[0] == stamp and cached[1] == group:
                    return replace(cached[2], origin=origin)
                payload = _read_json_object(path)
                normalized = self._normalize(project, group, payload, require_complete=False)
                current = _CurrentGroup(
                    normalized.payload,
                    origin,
                    canonical_revision(normalized.payload),
                    normalized.diagnostics,
                )
                self._normalized_files[path] = (stamp, group, current)
                return current
        normalized = self._normalize(project, group, EMPTY_GEOJSON, require_complete=False)
        return _CurrentGroup(
            normalized.payload,
            "empty",
            canonical_revision(normalized.payload),
            normalized.diagnostics,
        )

    def save(
        self,
        project: AnnotationProject,
        group: ResolvedVectorGroup,
        payload: dict[str, Any],
        expected_revision: str,
    ) -> _CurrentGroup:
        if not group.config.editable or group.draft_path is None:
            raise BackendError(
                "annotation_group_read_only",
                f"Annotation group {group.config.group_id!r} is read-only.",
                status_code=409,
            )
        with self._project_lock(project):
            current = self.current(project, group)
            self._check_revision(group, expected_revision, current.revision)
            return self._write_draft(project, group, payload)

    def apply_changes(
        self,
        project: AnnotationProject,
        group: ResolvedVectorGroup,
        upsert: list[dict[str, Any]],
        delete: list[str],
        expected_revision: str,
    ) -> tuple[_CurrentGroup, list[dict[str, Any]], list[str]]:
        """Save added, changed and removed features by ID; return the resulting feature delta."""

        if not group.config.editable or group.draft_path is None:
            raise BackendError(
                "annotation_group_read_only",
                f"Annotation group {group.config.group_id!r} is read-only.",
                status_code=409,
            )
        with self._project_lock(project):
            current = self.current(project, group)
            self._check_revision(group, expected_revision, current.revision)
            features = {feature["id"]: feature for feature in current.payload["features"]}
            previous = dict(features)
            unknown = [identifier for identifier in delete if identifier not in features]
            if unknown:
                raise BackendError(
                    "annotation_invalid",
                    f"Cannot remove unknown annotations: {', '.join(map(repr, unknown))}",
                    status_code=422,
                )
            for identifier in delete:
                del features[identifier]
            for index, feature in enumerate(upsert):
                properties = feature.get("properties")
                identifier = feature.get("id")
                if identifier is None and isinstance(properties, dict):
                    identifier = properties.get("instance_id")
                if not isinstance(identifier, str) or not identifier.strip():
                    raise BackendError(
                        "annotation_invalid",
                        f"Changed feature {index} has no non-empty instance_id",
                        status_code=422,
                    )
                features[identifier] = feature
            saved = self._write_draft(
                project, group, {**current.payload, "features": list(features.values())}
            )
            changed = [
                feature
                for feature in saved.payload["features"]
                if previous.get(feature["id"]) != feature
            ]
            kept = {feature["id"] for feature in saved.payload["features"]}
            removed = [identifier for identifier in previous if identifier not in kept]
            return saved, changed, removed

    def _write_draft(
        self, project: AnnotationProject, group: ResolvedVectorGroup, payload: dict[str, Any]
    ) -> _CurrentGroup:
        assert group.draft_path is not None
        try:
            normalized = self._polygon_normalized(project, group, payload, disjoint=False)
            _assert_runtime_path(project, group.draft_path)
            write_annotations_geojson(
                normalized.annotations,
                group.draft_path,
                fields=group.fields,
                fixed_properties=group.config.fixed_properties,
                require_complete=False,
                geometry_types=group.config.geometry_types,
            )
        except (TypeError, ValueError, OSError, ShapelyError) as error:
            raise BackendError("annotation_invalid", str(error), status_code=422) from error
        # Normalizing is idempotent, so the written file reads back as this payload.
        saved = _CurrentGroup(
            normalized.payload,
            "draft",
            canonical_revision(normalized.payload),
            normalized.diagnostics,
        )
        self._normalized_files[group.draft_path] = (_file_stamp(group.draft_path), group, saved)
        return saved

    def normalize_polygons(
        self,
        project: AnnotationProject,
        group: ResolvedVectorGroup,
        expected_revision: str,
    ) -> tuple[_CurrentGroup, tuple[str, ...]]:
        destination = group.draft_path
        if (
            not group.config.editable
            or destination is None
            or "polygon" not in group.config.geometry_types
        ):
            raise BackendError(
                "annotation_polygon_normalization_unavailable",
                f"Annotation group {group.config.group_id!r} cannot normalize polygons.",
                status_code=409,
            )
        with self._project_lock(project):
            current = self.current(project, group)
            self._check_revision(group, expected_revision, current.revision)
            try:
                normalized = self._normalize(
                    project, group, current.payload, require_complete=False
                )
                result = normalize_polygon_annotations(
                    normalized.payload, project.annotation_extent
                )
                if not result.changed_feature_ids:
                    return current, ()
                validated = self._normalize(project, group, result.geojson, require_complete=False)
                _assert_runtime_path(project, destination)
                destination.parent.mkdir(parents=True, exist_ok=True)
                staging = destination.with_name(
                    f".{destination.name}.{secrets.token_hex(8)}.normalized"
                )
                try:
                    write_annotations_geojson(
                        validated.annotations,
                        staging,
                        fields=group.fields,
                        fixed_properties=group.config.fixed_properties,
                        require_complete=False,
                        geometry_types=group.config.geometry_types,
                    )
                    if destination.is_file():
                        archive = (
                            destination.parent
                            / "archive"
                            / f"{destination.stem}.{current.revision}{destination.suffix}"
                        )
                        _assert_runtime_path(project, archive)
                        archive.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            os.link(destination, archive)
                        except FileExistsError:
                            pass
                    os.replace(staging, destination)
                finally:
                    staging.unlink(missing_ok=True)
            except BackendError:
                raise
            except (TypeError, ValueError, OSError, ShapelyError) as error:
                raise BackendError("annotation_invalid", str(error), status_code=422) from error
            return self.current(project, group), result.changed_feature_ids

    def accept_nucleus_proposals(
        self,
        project: AnnotationProject,
        group: ResolvedVectorGroup,
        proposals: ResolvedVectorGroup,
        *,
        expected_revision: str,
        proposal_revision: str,
        viewport_extent: list[float],
        proposal_instance_ids: list[str] | None = None,
    ) -> tuple[_CurrentGroup, dict[str, int]]:
        if not group.config.editable or group.draft_path is None:
            raise BackendError(
                "annotation_group_read_only",
                f"Annotation group {group.config.group_id!r} is read-only.",
                status_code=409,
            )
        xmin, ymin, xmax, ymax = viewport_extent
        if (
            not all(math.isfinite(value) for value in viewport_extent)
            or xmin >= xmax
            or ymin >= ymax
        ):
            raise BackendError(
                "viewport_invalid",
                "Viewport extent must contain finite [xmin, ymin, xmax, ymax] bounds.",
                status_code=422,
            )
        project_xmin, project_ymin, project_xmax, project_ymax = project.config.coordinate_extent
        clipped = (
            max(xmin, project_xmin),
            max(ymin, project_ymin),
            min(xmax, project_xmax),
            min(ymax, project_ymax),
        )
        if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
            raise BackendError(
                "viewport_invalid", "Viewport does not intersect the project.", status_code=422
            )
        viewport = box(*clipped)

        with self._project_lock(project):
            current = self.current(project, group)
            proposal_group = self.current(project, proposals)
            self._check_revision(group, expected_revision, current.revision)
            self._check_revision(proposals, proposal_revision, proposal_group.revision)
            normalized = self._normalize(project, group, current.payload, require_complete=False)
            proposal_annotations = self._normalize(
                project, proposals, proposal_group.payload, require_complete=False
            ).annotations
            if proposal_instance_ids is not None:
                proposals_by_id = {
                    proposal.instance_id: proposal for proposal in proposal_annotations
                }
                unknown_ids = sorted(set(proposal_instance_ids).difference(proposals_by_id))
                if unknown_ids:
                    raise BackendError(
                        "nucleus_proposal_ids_unknown",
                        "Unknown nucleus proposal instance IDs were requested.",
                        status_code=422,
                        details={"unknown_proposal_instance_ids": unknown_ids},
                    )
                proposal_annotations = tuple(
                    proposals_by_id[identifier] for identifier in proposal_instance_ids
                )
            cells = tuple(
                annotation
                for annotation in normalized.annotations
                if annotation.properties.get("annotation_kind") == "Cell"
            )
            nuclei = tuple(
                annotation
                for annotation in normalized.annotations
                if annotation.properties.get("annotation_kind") == "Nucleus"
            )
            empty_regions = tuple(
                annotation
                for annotation in normalized.annotations
                if annotation.properties.get("annotation_kind") == "Empty"
            )
            cell_tree = STRtree([item.geometry for item in cells]) if cells else None
            nucleus_tree = STRtree([item.geometry for item in nuclei]) if nuclei else None
            empty_tree = (
                STRtree([item.geometry for item in empty_regions]) if empty_regions else None
            )
            added_nuclei: list[VectorAnnotation] = []
            occupied = {
                str(annotation.properties["parent_cell_id"])
                for annotation in nuclei
                if annotation.properties.get("parent_cell_id")
            }
            accepted = list(normalized.annotations)
            counts = {
                "added": 0,
                "skipped_occupied": 0,
                "skipped_overlap": 0,
                "skipped_empty": 0,
                "skipped_outside_viewport": 0,
            }
            for proposal in sorted(proposal_annotations, key=lambda item: item.instance_id):
                if not viewport.covers(proposal.geometry):
                    counts["skipped_outside_viewport"] += 1
                    continue
                existing_nucleus_indexes = (
                    nucleus_tree.query(proposal.geometry) if nucleus_tree is not None else []
                )
                if any(
                    _substantially_overlaps(proposal.geometry, nuclei[int(index)].geometry)
                    for index in existing_nucleus_indexes
                ) or any(
                    _substantially_overlaps(proposal.geometry, nucleus.geometry)
                    for nucleus in added_nuclei
                ):
                    counts["skipped_overlap"] += 1
                    continue
                if (
                    empty_tree is not None
                    and empty_tree.query(proposal.geometry, predicate="intersects").size > 0
                ):
                    counts["skipped_empty"] += 1
                    continue
                containing = sorted(
                    (
                        cells[int(index)]
                        for index in (
                            cell_tree.query(proposal.geometry) if cell_tree is not None else []
                        )
                        if cells[int(index)].geometry.covers(proposal.geometry)
                    ),
                    key=lambda cell: (cell.geometry.area, cell.instance_id),
                )
                parent_id = containing[0].instance_id if containing else None
                if parent_id is not None and parent_id in occupied:
                    counts["skipped_occupied"] += 1
                    continue
                identifier = f"annotation-{secrets.token_hex(16)}"
                candidate = VectorAnnotation(
                    proposal.geometry,
                    identifier,
                    {
                        "annotation_kind": "Nucleus",
                        "cell_type": None,
                        "cell_type_candidates": [],
                        "parent_cell_id": parent_id,
                    },
                )
                accepted.append(candidate)
                added_nuclei.append(candidate)
                if parent_id is not None:
                    occupied.add(parent_id)
                counts["added"] += 1

            if counts["added"] == 0:
                return current, counts
            try:
                payload = annotations_to_geojson(
                    reconcile_cell_nucleus_annotations(accepted).annotations,
                    fields=group.fields,
                    fixed_properties=group.config.fixed_properties,
                    require_complete=False,
                    geometry_types=group.config.geometry_types,
                )
            except (TypeError, ValueError) as error:
                raise BackendError("annotation_invalid", str(error), status_code=422) from error
            return self._write_draft(project, group, payload), counts

    def import_initial(
        self,
        project: AnnotationProject,
        group: ResolvedVectorGroup,
        expected_revision: str,
    ) -> _CurrentGroup:
        initial = group.generated_initial_path
        destination = group.draft_path
        if not group.config.editable or initial is None or destination is None:
            raise BackendError(
                "annotation_initial_unavailable",
                f"Annotation group {group.config.group_id!r} has no generated initial draft.",
                status_code=409,
            )
        with self._project_lock(project):
            _assert_runtime_path(project, initial)
            _assert_runtime_path(project, destination)
            if not initial.is_file():
                raise BackendError(
                    "annotation_initial_unavailable",
                    f"Generated initial draft is unavailable for {group.config.group_id!r}.",
                    status_code=409,
                )
            current_revision = _sha256_file(initial)
            replacing_draft = destination.exists()
            if replacing_draft:
                current = self.current(project, group)
                self._check_revision(group, expected_revision, current.revision)
            elif current_revision != expected_revision:
                raise BackendError(
                    "annotation_initial_revision_conflict",
                    f"Generated initial draft for {group.config.group_id!r} changed.",
                    status_code=412,
                    details={
                        "group_id": group.config.group_id,
                        "expected_revision": expected_revision,
                        "current_revision": current_revision,
                    },
                )
            try:
                payload = _read_json_object(initial)
                require_complete = not _is_cell_nucleus_group(project, group)
                normalized = self._polygon_normalized(
                    project, group, payload, disjoint=False, require_complete=require_complete
                )
                destination.parent.mkdir(parents=True, exist_ok=True)
                staging = destination.with_name(
                    f".{destination.name}.{secrets.token_hex(8)}.initial"
                )
                try:
                    write_annotations_geojson(
                        normalized.annotations,
                        staging,
                        fields=group.fields,
                        fixed_properties=group.config.fixed_properties,
                        require_complete=require_complete,
                        geometry_types=group.config.geometry_types,
                    )
                    if replacing_draft:
                        archive = (
                            destination.parent
                            / "archive"
                            / (f"{destination.stem}.{expected_revision}{destination.suffix}")
                        )
                        _assert_runtime_path(project, archive)
                        archive.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            os.link(destination, archive)
                        except FileExistsError:
                            pass
                        os.replace(staging, destination)
                    else:
                        try:
                            os.link(staging, destination)
                        except FileExistsError as error:
                            raise BackendError(
                                "annotation_draft_exists",
                                f"Annotation group {group.config.group_id!r} already has a draft.",
                                status_code=409,
                            ) from error
                finally:
                    if staging.exists():
                        staging.unlink()
            except BackendError:
                raise
            except (TypeError, ValueError, OSError, ShapelyError) as error:
                raise BackendError(
                    "annotation_initial_invalid", str(error), status_code=422
                ) from error
            return self.current(project, group)

    def export(
        self,
        project: AnnotationProject,
        group: ResolvedVectorGroup,
        expected_revision: str,
    ) -> ExportResponse:
        if not group.config.editable or group.export_path is None:
            raise BackendError(
                "annotation_group_read_only",
                f"Annotation group {group.config.group_id!r} cannot be exported.",
                status_code=409,
            )
        with self._project_lock(project):
            current = self.current(project, group)
            self._check_revision(group, expected_revision, current.revision)
            try:
                profile_group = _is_cell_nucleus_group(project, group)
                annotations = self._normalize(
                    project, group, current.payload, require_complete=False
                ).annotations
                if profile_group:
                    validate_cell_nucleus_annotations(annotations, final=True)
                elif group.config.reviewed_field is not None:
                    annotations = tuple(
                        annotation
                        for annotation in annotations
                        if annotation.properties.get(group.config.reviewed_field)
                        == group.config.reviewed_value
                    )
                # Only exported shapes compete for space when made disjoint.
                annotations = self._polygon_normalized(
                    project,
                    group,
                    annotations_to_geojson(
                        annotations,
                        fields=group.fields,
                        fixed_properties=group.config.fixed_properties,
                        require_complete=False,
                        geometry_types=group.config.geometry_types,
                    ),
                    disjoint=True,
                ).annotations
                if profile_group:
                    # Trimming overlaps can move a nucleus out of its cell.
                    validate_cell_nucleus_annotations(annotations, final=True)
                if not annotations and not group.config.allow_empty_export:
                    raise ValueError("reviewed export contains no accepted annotations")
                exported = annotations_to_geojson(
                    annotations,
                    fields=group.fields,
                    fixed_properties=group.config.fixed_properties,
                    require_complete=True,
                    geometry_types=group.config.geometry_types,
                )
                self._stage_export(project, group, annotations)
            except (TypeError, ValueError, OSError, ShapelyError) as error:
                raise BackendError(
                    "annotation_export_invalid", str(error), status_code=422
                ) from error
            return ExportResponse(
                group_id=group.config.group_id,
                source_revision=current.revision,
                export_revision=canonical_revision(exported),
                exported_features=len(exported["features"]),
            )

    def _normalize(
        self,
        project: AnnotationProject,
        group: ResolvedVectorGroup,
        payload: dict[str, Any],
        *,
        require_complete: bool,
    ) -> _NormalizedGroup:
        try:
            profile_group = _is_cell_nucleus_group(project, group)
            annotations = validate_annotations_geojson(
                payload,
                fields=() if profile_group else group.fields,
                fixed_properties=group.config.fixed_properties,
                require_complete=require_complete and not profile_group,
                geometry_types=group.config.geometry_types,
            )
            diagnostics: tuple[CellNucleusDiagnostic, ...] = ()
            if profile_group:
                annotations = upgrade_legacy_cell_nucleus_annotations(annotations)
                reconciled = reconcile_cell_nucleus_annotations(annotations)
                annotations = reconciled.annotations
                diagnostics = reconciled.diagnostics
                validate_cell_nucleus_annotations(annotations, final=False)
            normalized = annotations_to_geojson(
                annotations,
                fields=group.fields,
                fixed_properties=group.config.fixed_properties,
                require_complete=require_complete,
                geometry_types=group.config.geometry_types,
            )
            validated = validate_annotations_geojson(
                normalized,
                fields=group.fields,
                fixed_properties=group.config.fixed_properties,
                require_complete=require_complete,
                geometry_types=group.config.geometry_types,
            )
            return _NormalizedGroup(normalized, validated, diagnostics)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise BackendError("annotation_invalid", str(error), status_code=422) from error

    def _polygon_normalized(
        self,
        project: AnnotationProject,
        group: ResolvedVectorGroup,
        payload: dict[str, Any],
        *,
        disjoint: bool,
        require_complete: bool = False,
    ) -> _NormalizedGroup:
        """Normalize a payload with its polygons clipped inside the project's annotation extent.

        With ``disjoint``, same-kind polygons are also made disjoint.
        """
        normalized = self._normalize(project, group, payload, require_complete=require_complete)
        if "polygon" not in group.config.geometry_types:
            return normalized
        result = normalize_polygon_annotations(
            normalized.payload, project.annotation_extent, disjoint=disjoint
        )
        if not result.changed_feature_ids:
            return normalized
        return self._normalize(project, group, result.geojson, require_complete=require_complete)

    def _stage_export(
        self,
        project: AnnotationProject,
        group: ResolvedVectorGroup,
        annotations: Any,
    ) -> None:
        destination = group.export_path
        assert destination is not None
        _assert_runtime_path(project, destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.with_name(f".{destination.name}.{secrets.token_hex(8)}.staged")
        try:
            write_annotations_geojson(
                annotations,
                staging,
                fields=group.fields,
                fixed_properties=group.config.fixed_properties,
                require_complete=True,
                geometry_types=group.config.geometry_types,
            )
            _assert_runtime_path(project, destination)
            os.replace(staging, destination)
        finally:
            if staging.exists():
                staging.unlink()

    @staticmethod
    def _check_revision(
        group: ResolvedVectorGroup, expected_revision: str, current_revision: str
    ) -> None:
        if expected_revision != current_revision:
            raise BackendError(
                "annotation_revision_conflict",
                f"Annotation group {group.config.group_id!r} changed since it was loaded.",
                status_code=412,
                details={
                    "group_id": group.config.group_id,
                    "expected_revision": expected_revision,
                    "current_revision": current_revision,
                },
            )

    @contextmanager
    def _project_lock(self, project: AnnotationProject) -> Iterator[None]:
        _assert_runtime_path(project, project.output_path)
        project.output_path.mkdir(parents=True, exist_ok=True)
        lock_path = project.output_path / ".bruegel.lock"
        try:
            descriptor = open_shared(
                lock_path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            )
        except OSError as error:
            raise BackendError(
                "annotation_path_unsafe",
                f"Cannot safely open project lock {lock_path}.",
                status_code=409,
            ) from error
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise BackendError(
                    "annotation_project_busy",
                    f"Annotation project {project.project_id!r} is currently being written.",
                    status_code=409,
                ) from error
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)


def normalize_project_annotation_files(project: AnnotationProject) -> list[dict[str, Any]]:
    """Clip and make disjoint the saved polygons of every editable group, in place.

    A changed file keeps its previous content as a hardlink named by its SHA-256 digest.
    """
    results = []
    with FilesystemGroupStore()._project_lock(project):
        for group in project.groups:
            if not group.config.editable or "polygon" not in group.config.geometry_types:
                continue
            paths = dict.fromkeys(
                path for path in (group.draft_path, group.reviewed_path, group.export_path) if path
            )
            for path in paths:
                _assert_runtime_path(project, path)
                if not path.is_file():
                    continue
                raw = path.read_bytes()
                result = normalize_polygon_annotations(json.loads(raw), project.annotation_extent)
                results.append(
                    {
                        "project_id": project.project_id,
                        "group_id": group.config.group_id,
                        "path": str(path),
                        "changed_feature_count": len(result.changed_feature_ids),
                    }
                )
                if not result.changed_feature_ids:
                    continue
                digest = hashlib.sha256(raw).hexdigest()
                backup = path.with_name(f"{path.stem}.{digest}{path.suffix}")
                if not backup.exists():
                    os.link(path, backup)
                staging = path.with_name(f".{path.name}.{secrets.token_hex(8)}.normalized")
                try:
                    descriptor = open_shared(staging, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                        json.dump(result.geojson, handle, indent=2, sort_keys=True)
                        handle.write("\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(staging, path)
                finally:
                    staging.unlink(missing_ok=True)
    return results


class _ProgressSummaries:
    """Annotation progress per project, recomputed only when its groups change."""

    def __init__(self, store: FilesystemGroupStore) -> None:
        self._store = store
        self._cache: dict[str, tuple[tuple[str, ...], AnnotationProgress]] = {}

    def summarize(self, project: AnnotationProject) -> AnnotationProgress | None:
        profile = project.config.annotation_profile
        if profile is None:
            return None
        group = _group(project, profile.group_id)
        current = self._store.current(project, group)
        proposal_group = (
            _group(project, profile.nucleus_proposal_group_id)
            if profile.nucleus_proposal_group_id is not None
            else None
        )
        proposals = (
            self._store.current(project, proposal_group) if proposal_group is not None else None
        )
        key = (current.revision, proposals.revision if proposals is not None else "")
        cached = self._cache.get(project.project_id)
        if cached is None or cached[0] != key:
            cached = (key, _annotation_progress(project, group, current.payload, proposals))
            self._cache[project.project_id] = cached
        edited_at = (
            group.draft_path.stat().st_mtime
            if group.draft_path is not None and group.draft_path.is_file()
            else None
        )
        return cached[1].model_copy(update={"edited_at": edited_at})


def _annotation_progress(
    project: AnnotationProject,
    group: ResolvedVectorGroup,
    payload: dict[str, Any],
    proposals: _CurrentGroup | None,
) -> AnnotationProgress:
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for feature in payload.get("features", []):
        kind = str((feature.get("properties") or {}).get("annotation_kind"))
        by_kind.setdefault(kind, []).append(feature)
    cells = by_kind.get("Cell", [])
    nuclei = by_kind.get("Nucleus", [])
    empty = by_kind.get("Empty", [])
    type_counts: dict[str, int] = {}
    for cell in cells:
        cell_type = cell["properties"].get("cell_type")
        if cell_type is not None:
            type_counts[str(cell_type)] = type_counts.get(str(cell_type), 0) + 1
    cell_area = union_all([shape(feature["geometry"]) for feature in cells])
    covered = union_all([cell_area, *(shape(feature["geometry"]) for feature in empty)])
    xmin, ymin, xmax, ymax = project.config.coordinate_extent
    field_area = (xmax - xmin) * (ymax - ymin)
    proposal_count = proposals_in_cells = None
    if proposals is not None:
        centres = [
            shape(feature["geometry"]).representative_point()
            for feature in proposals.payload.get("features", [])
        ]
        proposal_count = len(centres)
        proposals_in_cells = (
            int(intersects_xy(cell_area, [(point.x, point.y) for point in centres]).sum())
            if centres
            else 0
        )
    cell_type_field = next(
        (field for field in group.config.fields if field.name == "cell_type"), None
    )
    return AnnotationProgress(
        cells=len(cells),
        typed_cells=sum(type_counts.values()),
        nuclei=len(nuclei),
        nuclei_without_cell=sum(
            1 for item in nuclei if not item["properties"].get("parent_cell_id")
        ),
        empty_regions=len(empty),
        type_regions=len(by_kind.get("Type region", [])),
        area_fraction=min(1.0, covered.area / field_area) if field_area > 0 else 0.0,
        proposals=proposal_count,
        proposals_in_cells=proposals_in_cells,
        cell_types=[str(choice) for choice in (cell_type_field.choices or [])]
        if cell_type_field is not None
        else [],
        type_counts=type_counts,
        edited_at=None,
    )


def _file_stamp(path: Path) -> tuple[int, ...]:
    status = path.stat()
    return (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)


def canonical_revision(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def create_annotation_app(
    roots: list[str | Path] | None = None,
    *,
    catalog: ProjectCatalog | None = None,
    max_request_bytes: int = MAX_REQUEST_BYTES,
    allowed_hosts: list[str] | None = None,
    external_origin: str | None = None,
    restart_callback: Callable[[], None] | None = None,
    proxy_prefix: str = "",
    view_roots: list[str | Path] | None = None,
    guard: Guard | None = None,
    frame_ancestors: str = "'none'",
    prefix_from_root_path: bool = False,
    store: FilesystemGroupStore | None = None,
    default_mode: Literal["annotation", "exploration"] | None = None,
    export_label: str | None = None,
    panels: PanelHost | None = None,
) -> FastAPI:
    """Bruegel's annotation server.

    A host that embeds Bruegel (ALN) passes its own ``catalog`` (anything with ``get``,
    ``refresh`` and iteration over projects, see ``project_from_config``), a ``guard`` that
    says who may read or change which project, and ``frame_ancestors`` (``"'self'"``) to be
    shown in a frame of its own pages. Without them it serves folders on disk, as for Iomix.
    ``prefix_from_root_path``: the links Bruegel writes start with each request's root path
    (where the host mounted it, behind whatever prefix the host strips) instead of
    ``proxy_prefix``.
    ``store``: where groups are read and saved (a host's subclass of ``FilesystemGroupStore``;
    ``current_request()`` tells it whose request it serves).
    ``default_mode``: the mode a project opens in the first time (ALN: exploration); one
    annotated cell by cell (its ``annotation_profile``) opens in annotation all the same.
    ``export_label``: what the export button says (ALN: "Save to experiment").
    ``panels``: where a project's marker panels are kept (a host's ``PanelHost``; else the
    ``bruegel_panels`` folders beside the manifests).
    """
    if catalog is None:
        catalog = discover_annotation_projects(list(roots or []))
    csrf_token = secrets.token_urlsafe(32)
    store = store or FilesystemGroupStore()
    progress = _ProgressSummaries(store)
    overlay_cache: OrderedDict[
        tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]
    ] = OrderedDict()
    category_index_cache: OrderedDict[tuple[Any, ...], tuple[OverlayCategory, ...]] = OrderedDict()
    grouped_category_index_cache: OrderedDict[tuple[Any, ...], dict[str, int]] = OrderedDict()
    category_selection_cache: OrderedDict[
        tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = OrderedDict()
    transcript_overlay_cache: OrderedDict[
        tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]
    ] = OrderedDict()
    transcript_overlay_cache_lock = threading.Lock()
    feature_cache: OrderedDict[
        tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]
    ] = OrderedDict()
    rendered_tiles = TileCache(_RENDERED_TILE_CACHE_BYTES)
    # Registered per-zone transcript styles by content digest; clients re-register after a restart.
    category_styles: OrderedDict[str, _CategoryStyle] = OrderedDict()
    zone_index_cache: OrderedDict[tuple[str, str], ZoneIndex] = OrderedDict()
    zone_assignment_cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()

    def current_zones(project: AnnotationProject) -> ZoneIndex | None:
        """The project's saved zones, indexed once per revision."""
        profile = project.config.annotation_profile
        if profile is None or profile.zone_group_id is None:
            return None
        current = store.current(project, _group(project, profile.zone_group_id))
        key = (project.project_id, current.revision)
        index = zone_index_cache.get(key)
        if index is None:
            index = build_zone_index(current.payload, zone_choices(project), current.revision)
            zone_index_cache[key] = index
            if len(zone_index_cache) > _ZONE_CACHE_SIZE:
                zone_index_cache.popitem(last=False)
        else:
            zone_index_cache.move_to_end(key)
        return index

    app = FastAPI(title="Bruegel annotations", version="1")
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=allowed_hosts or ["127.0.0.1", "localhost", "[::1]", "testserver"],
    )
    app.state.csrf_token = csrf_token
    app.state.catalog = catalog
    app.state.external_origin = _normalize_external_origin(external_origin)
    app.state.view_roots = tuple(Path(root).resolve() for root in (view_roots or roots or []))
    normalized_prefix = "/" + proxy_prefix.strip("/") if proxy_prefix.strip("/") else ""

    def prefix_of(request: Request) -> str:
        if prefix_from_root_path:
            return request.scope.get("root_path", "").rstrip("/")
        return normalized_prefix

    def secure(response: Response) -> Response:
        return _secure_response(response, frame_ancestors)

    @app.middleware("http")
    async def request_guards(request: Request, call_next):
        # seen by the catalog and the store of the request (copied into its worker thread)
        _REQUEST.set(request)
        if guard is not None:
            project_id, action = guarded_request(request)
            # a host's guard may read its database: not on the event loop
            if not await run_in_threadpool(guard, request, project_id, action):
                return secure(
                    _error_response(
                        BackendError(
                            "forbidden",
                            "You may not read this."
                            if action == "read"
                            else "You may not change this.",
                            status_code=403,
                        )
                    )
                )
        length = request.headers.get("content-length")
        if length is not None:
            try:
                too_large = int(length) > max_request_bytes
            except ValueError:
                too_large = True
            if too_large:
                return secure(
                    _error_response(
                        BackendError(
                            "request_too_large",
                            f"Request bodies are limited to {max_request_bytes} bytes.",
                            status_code=413,
                        )
                    )
                )
        if request.method in _MUTATING_METHODS:
            if request.headers.get("X-Bruegel-CSRF") != csrf_token:
                return secure(
                    _error_response(
                        BackendError(
                            "csrf_invalid", "Missing or invalid CSRF token.", status_code=403
                        )
                    )
                )
            origin = request.headers.get("origin")
            if origin is not None and not _same_origin(
                request, origin, external_origin=app.state.external_origin
            ):
                return secure(
                    _error_response(
                        BackendError(
                            "origin_invalid",
                            "Cross-origin annotation writes are not allowed.",
                            status_code=403,
                        )
                    )
                )
            chunks = bytearray()
            async for chunk in request.stream():
                chunks.extend(chunk)
                if len(chunks) > max_request_bytes:
                    return secure(
                        _error_response(
                            BackendError(
                                "request_too_large",
                                f"Request bodies are limited to {max_request_bytes} bytes.",
                                status_code=413,
                            )
                        )
                    )
            request._body = bytes(chunks)
        response = await call_next(request)
        return secure(response)

    @app.exception_handler(BackendError)
    async def backend_error_handler(_request: Request, error: BackendError):
        return _error_response(error)

    @app.exception_handler(ManifestError)
    async def manifest_error_handler(_request: Request, error: ManifestError):
        return _error_response(BackendError("manifest_invalid", str(error), status_code=500))

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(_request: Request, error: RequestValidationError):
        return _error_response(
            BackendError(
                "request_invalid",
                "The request does not match the API schema.",
                status_code=422,
                details={"errors": jsonable_encoder(error.errors())},
            )
        )

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/v1/restart")
    def restart() -> dict[str, bool]:
        if restart_callback is None:
            raise BackendError("restart_disabled", "Server restart is disabled.", status_code=409)
        restart_callback()
        return {"restarting": True}

    @app.get("/api/v1/annotations", response_model=DashboardResponse)
    def dashboard(request: Request) -> DashboardResponse:
        catalog.refresh()
        rows = [
            ProjectSummary(
                project_id=project.project_id,
                title=project.config.title,
                description=project.config.description,
                dataset_id=project.config.dataset_id,
                raster_count=len(project.rasters),
                overlay_count=len(project.overlays),
                expression_count=len(project.expressions),
                group_count=len(project.groups),
                progress=progress.summarize(project),
                href=f"{prefix_of(request)}/annotations/{project.project_id}/",
            )
            for project in catalog
            if guard is None or guard(request, project.project_id, "read")
        ]
        return DashboardResponse(
            projects=rows,
            csrf_token=csrf_token,
            restart_available=restart_callback is not None,
        )

    @app.get("/api/v1/annotations/{project_id}", response_model=ProjectDescriptor)
    def project_descriptor(project_id: str, request: Request) -> Response:
        project = _project(catalog, project_id)
        descriptor = _describe_project(
            project,
            csrf_token,
            restart_available=restart_callback is not None,
            proxy_prefix=prefix_of(request),
        )
        # a project annotated cell by cell opens in annotation: its tools, panels and
        # suggestions are only there (the host gives a profile only to who may edit)
        mode = ("annotation" if default_mode is not None
                and descriptor.annotation_profile is not None else default_mode)
        host_words = {"default_mode": mode, "export_label": export_label}
        if any(value is not None for value in host_words.values()):
            descriptor = descriptor.model_copy(
                update={key: value for key, value in host_words.items() if value is not None}
            )
        etag = canonical_revision(descriptor.model_dump(mode="json"))
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        return JSONResponse(
            descriptor.model_dump(mode="json"),
            headers={"ETag": f'"{etag}"', "Cache-Control": "no-store"},
        )

    @app.get("/api/v1/evaluations/{evaluation_id}/views", response_model=EvaluationViews)
    def evaluation_views(
        evaluation_id: str, request: Request, dataset_id: str | None = None
    ) -> EvaluationViews:
        views = []
        for entry in catalog:
            project = catalog.get(entry.project_id)
            for group in project.groups:
                comparison = group.config.comparison
                if not comparison or group.config.editable:
                    continue
                provenance = comparison.provenance
                if provenance.get("evaluation_id") != evaluation_id:
                    continue
                recorded_dataset = str(provenance.get("dataset_id") or project.config.dataset_id)
                if dataset_id is not None and recorded_dataset != dataset_id:
                    continue
                query = urlencode({"mode": "comparison", "candidate": group.config.group_id})
                views.append(
                    EvaluationView(
                        project_id=project.project_id,
                        dataset_id=recorded_dataset,
                        title=f"{project.config.title} · {group.config.label or group.config.group_id}",
                        href=f"{prefix_of(request)}/annotations/{quote(project.project_id, safe='')}/?{query}",
                    )
                )
        return EvaluationViews(evaluation_id=evaluation_id, views=views)

    @app.get("/api/v1/view", response_model=ProjectDescriptor)
    def direct_view_descriptor(descriptor: str, request: Request) -> Response:
        project = _direct_project(descriptor, app.state.view_roots)
        query = f"?descriptor={quote(descriptor, safe='')}"
        payload = _describe_project(
            project,
            csrf_token,
            restart_available=False,
            proxy_prefix=prefix_of(request),
            api_root=f"{prefix_of(request)}/api/v1/view",
            query_suffix=query,
        )
        etag = canonical_revision(payload.model_dump(mode="json"))
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        return JSONResponse(
            payload.model_dump(mode="json"),
            headers={"ETag": f'"{etag}"', "Cache-Control": "no-store"},
        )

    @app.get(
        "/api/v1/annotations/{project_id}/groups/{group_id}",
        response_model=GroupResponse,
    )
    def get_group(project_id: str, group_id: str, request: Request) -> Response:
        project = _project(catalog, project_id)
        group = _group(project, group_id)
        current = store.current(project, group)
        initial_revision = _initial_revision(project, group)
        if _etag_matches(request, current.revision):
            return Response(status_code=304, headers={"ETag": f'"{current.revision}"'})
        payload = GroupResponse(
            group_id=group_id,
            editable=group.config.editable,
            origin=current.origin,
            revision=current.revision,
            initial_available=initial_revision is not None,
            initial_revision=initial_revision,
            draft_exists=bool(group.draft_path and group.draft_path.is_file()),
            geojson=current.payload,
            diagnostics=_diagnostic_descriptors(current.diagnostics),
        )
        return JSONResponse(
            payload.model_dump(mode="json"),
            headers={"ETag": f'"{current.revision}"', "Cache-Control": "no-store"},
        )

    @app.get("/api/v1/annotations/{project_id}/groups/{group_id}/typing-comparison")
    def typing_comparison(
        project_id: str, group_id: str, view: Literal["cells", "areas"] = "cells"
    ) -> Response:
        project = _project(catalog, project_id)
        group = _group(project, group_id)
        config = group.config.comparison
        if config is None:
            raise BackendError(
                "comparison_unavailable", "This layer has no comparison reference.", status_code=404
            )
        reference = store.current(project, _group(project, config.reference_group_id))
        prediction = store.current(project, group)
        try:
            if view == "areas":
                result = compare_type_areas(
                    reference.payload, prediction.payload, config.type_mapping
                )
            else:
                result = compare_typings(reference.payload, prediction.payload, config.type_mapping)
        except ValueError as error:
            raise BackendError("comparison_invalid", str(error), status_code=422) from error
        return JSONResponse(
            {
                **result,
                "reference_group_id": config.reference_group_id,
                "prediction_group_id": group_id,
                "reference_revision": reference.revision,
                "prediction_revision": prediction.revision,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.put(
        "/api/v1/annotations/{project_id}/groups/{group_id}",
        response_model=GroupWriteResponse,
    )
    def put_group(
        project_id: str,
        group_id: str,
        body: GroupPutRequest,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> Response:
        project = _project(catalog, project_id)
        group = _group(project, group_id)
        saved = store.save(project, group, body.geojson, _expected_revision(if_match))
        payload = GroupWriteResponse(
            group_id=group_id,
            revision=saved.revision,
            geojson=saved.payload,
            diagnostics=_diagnostic_descriptors(saved.diagnostics),
        )
        return JSONResponse(
            payload.model_dump(mode="json"),
            headers={"ETag": f'"{saved.revision}"', "Cache-Control": "no-store"},
        )

    @app.patch(
        "/api/v1/annotations/{project_id}/groups/{group_id}",
        response_model=GroupChangesResponse,
    )
    def patch_group(
        project_id: str,
        group_id: str,
        body: GroupChangesRequest,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> Response:
        project = _project(catalog, project_id)
        group = _group(project, group_id)
        saved, changed, deleted = store.apply_changes(
            project, group, body.upsert, body.delete, _expected_revision(if_match)
        )
        payload = GroupChangesResponse(
            group_id=group_id,
            revision=saved.revision,
            changed=changed,
            deleted=deleted,
            diagnostics=_diagnostic_descriptors(saved.diagnostics),
        )
        return JSONResponse(
            payload.model_dump(mode="json"),
            headers={"ETag": f'"{saved.revision}"', "Cache-Control": "no-store"},
        )

    @app.post(
        "/api/v1/annotations/{project_id}/groups/{group_id}/nucleus-proposals/accept",
        response_model=NucleusProposalAcceptResponse,
    )
    def accept_nucleus_proposals(
        project_id: str,
        group_id: str,
        body: NucleusProposalAcceptRequest,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> Response:
        project = _project(catalog, project_id)
        profile = project.config.annotation_profile
        if (
            profile is None
            or profile.group_id != group_id
            or profile.nucleus_proposal_group_id is None
        ):
            raise BackendError(
                "nucleus_proposals_unavailable",
                "This annotation group has no nucleus proposal source.",
                status_code=409,
            )
        group = _group(project, group_id)
        proposals = _group(project, profile.nucleus_proposal_group_id)
        saved, counts = store.accept_nucleus_proposals(
            project,
            group,
            proposals,
            expected_revision=_expected_revision(if_match),
            proposal_revision=body.proposal_revision,
            viewport_extent=body.viewport_extent,
            proposal_instance_ids=body.proposal_instance_ids,
        )
        payload = NucleusProposalAcceptResponse(
            group_id=group_id,
            revision=saved.revision,
            geojson=saved.payload,
            diagnostics=_diagnostic_descriptors(saved.diagnostics),
            **counts,
        )
        return JSONResponse(
            payload.model_dump(mode="json"),
            headers={"ETag": f'"{saved.revision}"', "Cache-Control": "no-store"},
        )

    @app.post(
        "/api/v1/annotations/{project_id}/groups/{group_id}/draft/import-initial",
        response_model=GroupWriteResponse,
    )
    def import_initial_group(
        project_id: str,
        group_id: str,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> Response:
        project = _project(catalog, project_id)
        group = _group(project, group_id)
        saved = store.import_initial(project, group, _expected_revision(if_match))
        payload = GroupWriteResponse(
            group_id=group_id,
            revision=saved.revision,
            geojson=saved.payload,
            diagnostics=_diagnostic_descriptors(saved.diagnostics),
        )
        return JSONResponse(
            payload.model_dump(mode="json"),
            headers={"ETag": f'"{saved.revision}"', "Cache-Control": "no-store"},
        )

    @app.post(
        "/api/v1/annotations/{project_id}/groups/{group_id}/draft/normalize-polygons",
        response_model=PolygonNormalizationResponse,
    )
    def normalize_group_polygons(
        project_id: str,
        group_id: str,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> Response:
        project = _project(catalog, project_id)
        group = _group(project, group_id)
        saved, changed_feature_ids = store.normalize_polygons(
            project, group, _expected_revision(if_match)
        )
        payload = PolygonNormalizationResponse(
            group_id=group_id,
            revision=saved.revision,
            geojson=saved.payload,
            diagnostics=_diagnostic_descriptors(saved.diagnostics),
            changed_feature_ids=list(changed_feature_ids),
        )
        return JSONResponse(
            payload.model_dump(mode="json"),
            headers={"ETag": f'"{saved.revision}"', "Cache-Control": "no-store"},
        )

    @app.post(
        "/api/v1/annotations/{project_id}/groups/{group_id}/export",
        response_model=ExportResponse,
    )
    def export_group(
        project_id: str,
        group_id: str,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> Response:
        project = _project(catalog, project_id)
        group = _group(project, group_id)
        result = store.export(project, group, _expected_revision(if_match))
        return JSONResponse(
            result.model_dump(mode="json"),
            headers={"ETag": f'"{result.export_revision}"', "Cache-Control": "no-store"},
        )

    @app.get("/api/v1/annotations/{project_id}/rasters/{raster_id}/{z}/{x}/{y}.jpg")
    def raster_tile(
        project_id: str, raster_id: str, z: int, x: int, y: int, request: Request,
        channel: list[str] | None = Query(
            default=None,
            description="a fluorescence raster's channels: <index>:<rrggbb>:<low>:<high> each "
            "(none: the ones its config shows)"),
    ) -> Response:
        project = _project(catalog, project_id)
        try:
            raster = project.raster(raster_id)
        except KeyError as error:
            raise BackendError(
                "annotation_raster_not_found", "Unknown raster.", status_code=404
            ) from error
        _assert_runtime_path(project, raster.path)
        depth = _request_depth(project, raster.config.depth, request)
        if not stores.available(raster.path):
            raise BackendError(
                "annotation_raster_unavailable", "Raster is unavailable.", status_code=404
            )
        display = _raster_display(raster, channel)
        etag = _asset_etag(
            raster.path,
            {
                "renderer": RASTER_RENDERER_VERSION,
                "tile_size": TILE_SIZE,
                "quality": RASTER_JPEG_QUALITY,
                "channels": raster.config.channels,
                "display": display,
                "tile": [z, x, y],
                "depth": depth.model_dump() if depth else None,
            },
        )
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        tile = rendered_tiles.get_or_render(
            (project.project_id, etag),
            lambda: _read_raster_tile(
                raster.path, raster.config.channels, z=z, x=x, y=y, depth=depth,
                display=display,
            ),
        )
        if tile is None:
            raise BackendError("annotation_tile_not_found", "Unknown tile.", status_code=404)
        return Response(
            tile,
            media_type="image/jpeg",
            headers={"ETag": f'"{etag}"', "Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/v1/annotations/{project_id}/rasters/{raster_id}/channels/{channel}/histogram")
    def raster_channel_histogram(project_id: str, raster_id: str, channel: int) -> dict[str, Any]:
        """A fluorescence channel's values over the whole slide (its smallest level, zeros left
        out): ``counts`` in equal steps from 0 to ``max``, and its default range."""
        project = _project(catalog, project_id)
        try:
            raster = project.raster(raster_id)
        except KeyError as error:
            raise BackendError(
                "annotation_raster_not_found", "Unknown raster.", status_code=404
            ) from error
        _assert_runtime_path(project, raster.path)
        if not stores.available(raster.path):
            raise BackendError(
                "annotation_raster_unavailable", "Raster is unavailable.", status_code=404
            )
        if channel not in [c.index for c in raster.config.channel_display]:
            raise BackendError("annotation_raster_channel_unknown",
                               "Not a channel of this raster.", status_code=404)
        found = raster_channels.stats(raster.path, channel)
        return {"max": found["max"], "counts": found["counts"], "nonzero": found["nonzero"],
                "default_vmin": found["floor"], "default_vmax": found["top"]}

    @app.get("/api/v1/view/rasters/{raster_id}/{z}/{x}/{y}.jpg")
    def direct_raster_tile(
        raster_id: str,
        z: int,
        x: int,
        y: int,
        request: Request,
        descriptor: str,
        channel: list[str] | None = Query(default=None),
    ) -> Response:
        project = _direct_project(descriptor, app.state.view_roots)
        try:
            raster = project.raster(raster_id)
        except KeyError as error:
            raise BackendError(
                "annotation_raster_not_found", "Unknown raster.", status_code=404
            ) from error
        _assert_runtime_path(project, raster.path)
        depth = _request_depth(project, raster.config.depth, request)
        display = _raster_display(raster, channel)
        etag = _asset_etag(
            raster.path,
            {
                "renderer": RASTER_RENDERER_VERSION,
                "tile_size": TILE_SIZE,
                "quality": RASTER_JPEG_QUALITY,
                "channels": raster.config.channels,
                "display": display,
                "tile": [z, x, y],
                "depth": depth.model_dump() if depth else None,
            },
        )
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        tile = rendered_tiles.get_or_render(
            (project.project_id, etag),
            lambda: _read_raster_tile(
                raster.path, raster.config.channels, z=z, x=x, y=y, depth=depth,
                display=display,
            ),
        )
        if tile is None:
            raise BackendError("annotation_tile_not_found", "Unknown tile.", status_code=404)
        return Response(
            tile,
            media_type="image/jpeg",
            headers={"ETag": f'"{etag}"', "Cache-Control": "public, max-age=86400"},
        )

    @app.get("/api/v1/annotations/{project_id}/overlays/{overlay_id}/{z}/{x}/{y}.png")
    def overlay_tile(
        project_id: str, overlay_id: str, z: int, x: int, y: int, request: Request
    ) -> Response:
        project = _project(catalog, project_id)
        try:
            overlay = project.overlay(overlay_id)
        except KeyError as error:
            raise BackendError(
                "annotation_overlay_not_found", "Unknown overlay.", status_code=404
            ) from error
        _assert_runtime_path(project, overlay.path)
        depth = _request_depth(project, _overlay_depth(project, overlay), request)
        depth_filters = _depth_filters(project, overlay, depth)
        if not overlay.path.is_file():
            raise BackendError(
                "annotation_overlay_unavailable", "Overlay is unavailable.", status_code=404
            )
        if overlay.index_folder is not None:  # every transcript, by its plane
            return _index_point_tile(project, overlay, z, x, y, request,
                                     _zrange(depth_filters))
        key = (*_overlay_cache_key(overlay), depth_filters)
        loaded = overlay_cache.get(key)
        if loaded is None:
            try:
                loaded = _load_overlay(overlay, depth_filters)
            except BackendError:
                raise
            except Exception as error:
                raise BackendError(
                    "annotation_overlay_invalid",
                    f"Cannot read overlay {overlay.config.overlay_id!r}: {error}",
                    status_code=422,
                ) from error
            overlay_cache[key] = loaded
            if len(overlay_cache) > _OVERLAY_CACHE_SIZE:
                overlay_cache.popitem(last=False)
        else:
            overlay_cache.move_to_end(key)
        value_range = loaded[3]
        etag = _asset_etag(
            overlay.path,
            {
                "renderer": f"point-overlay-v{_OVERLAY_RENDERER_VERSION}",
                "tile_size": TILE_SIZE,
                "selectors": _overlay_selectors(overlay),
                "configured_range": [overlay.config.minimum, overlay.config.maximum],
                "resolved_range": list(value_range),
                "depth": depth.model_dump() if depth else None,
                "depth_filters": depth_filters,
                "tile": [z, x, y],
            },
        )
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        tile = rendered_tiles.get_or_render(
            (project.project_id, etag),
            lambda: _render_overlay_tile(
                *loaded, floor=overlay.config.minimum, dimensions=_project_dimensions(project),
                z=z, x=x, y=y
            ),
        )
        if tile is None:
            raise BackendError("annotation_tile_not_found", "Unknown tile.", status_code=404)
        return Response(
            tile,
            media_type="image/png",
            headers={"ETag": f'"{etag}"', "Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/v1/view/overlays/{overlay_id}/{z}/{x}/{y}.png")
    def direct_overlay_tile(
        overlay_id: str,
        z: int,
        x: int,
        y: int,
        request: Request,
        descriptor: str,
    ) -> Response:
        project = _direct_project(descriptor, app.state.view_roots)
        try:
            overlay = project.overlay(overlay_id)
        except KeyError as error:
            raise BackendError(
                "annotation_overlay_not_found", "Unknown overlay.", status_code=404
            ) from error
        _assert_runtime_path(project, overlay.path)
        depth = _request_depth(project, _overlay_depth(project, overlay), request)
        depth_filters = _depth_filters(project, overlay, depth)
        key = (*_overlay_cache_key(overlay), depth_filters)
        loaded = overlay_cache.get(key)
        if loaded is None:
            loaded = _load_overlay(overlay, depth_filters)
            overlay_cache[key] = loaded
            if len(overlay_cache) > _OVERLAY_CACHE_SIZE:
                overlay_cache.popitem(last=False)
        else:
            overlay_cache.move_to_end(key)
        etag = _asset_etag(
            overlay.path,
            {
                "renderer": f"point-overlay-v{_OVERLAY_RENDERER_VERSION}",
                "tile_size": TILE_SIZE,
                "selectors": _overlay_selectors(overlay),
                "resolved_range": list(loaded[3]),
                "depth": depth.model_dump() if depth else None,
                "depth_filters": depth_filters,
                "tile": [z, x, y],
            },
        )
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        tile = rendered_tiles.get_or_render(
            (project.project_id, etag),
            lambda: _render_overlay_tile(
                *loaded, floor=overlay.config.minimum, dimensions=_project_dimensions(project),
                z=z, x=x, y=y
            ),
        )
        if tile is None:
            raise BackendError("annotation_tile_not_found", "Unknown tile.", status_code=404)
        return Response(
            tile,
            media_type="image/png",
            headers={"ETag": f'"{etag}"', "Cache-Control": "public, max-age=3600"},
        )

    def category_search_payload(
        project: AnnotationProject,
        overlay_id: str,
        query: str,
        limit: int,
        *,
        grouped_scaling: bool,
    ) -> OverlayCategorySearchResponse:
        overlay = _categorical_overlay(project, overlay_id)

        def cached_category_index(
            item: ResolvedOverlay, key: tuple[Any, ...]
        ) -> tuple[OverlayCategory, ...]:
            categories = category_index_cache.get(key)
            if categories is None:
                categories = _load_overlay_category_index(item)
                category_index_cache[key] = categories
                if len(category_index_cache) > _CATEGORY_INDEX_CACHE_SIZE:
                    category_index_cache.popitem(last=False)
            else:
                category_index_cache.move_to_end(key)
            return categories

        key = (*_overlay_cache_key(overlay), "category-index", overlay.config.category_column)
        categories = cached_category_index(overlay, key)
        scaling_counts: dict[str, int] | None = None
        scaling_group = overlay.config.category_scaling_group if grouped_scaling else None
        if scaling_group is not None:
            members = tuple(
                _categorical_overlay(member_project, member.config.overlay_id)
                for member_project in catalog
                for member in member_project.overlays
                if member.config.category_scaling_group == scaling_group
            )
            member_keys = tuple(
                (*_overlay_cache_key(member), "category-index", member.config.category_column)
                for member in members
            )
            group_key = ("category-scaling-group", scaling_group, member_keys)
            scaling_counts = grouped_category_index_cache.get(group_key)
            if scaling_counts is None:
                scaling_counts = {}
                for member, member_key in zip(members, member_keys, strict=True):
                    for category in cached_category_index(member, member_key):
                        scaling_counts[category.name] = (
                            scaling_counts.get(category.name, 0) + category.count
                        )
                grouped_category_index_cache[group_key] = scaling_counts
                if len(grouped_category_index_cache) > _CATEGORY_INDEX_CACHE_SIZE:
                    grouped_category_index_cache.popitem(last=False)
            else:
                grouped_category_index_cache.move_to_end(group_key)
        folded_query = query.casefold()

        def rank(item: OverlayCategory) -> tuple[int, int, str]:
            folded = item.name.casefold()
            if folded == folded_query:
                match_rank = 0
            elif folded.startswith(folded_query):
                match_rank = 1
            else:
                match_rank = 2
            return match_rank, -item.count, folded

        matches = [item for item in categories if folded_query in item.name.casefold()]
        matches.sort(key=rank)
        if scaling_counts is not None:
            matches = [
                item.model_copy(update={"scaling_count": scaling_counts[item.name]})
                for item in matches
            ]
        return OverlayCategorySearchResponse(
            overlay_id=overlay_id,
            query=query,
            categories=matches[:limit],
        )

    def category_tile_response(
        project: AnnotationProject,
        overlay_id: str,
        z: int,
        x: int,
        y: int,
        request: Request,
        style: _CategoryStyle,
        effect: Literal["dot", "ring"],
        ring_radius: float,
    ) -> Response:
        overlay = _categorical_overlay(project, overlay_id)
        depth = _request_depth(project, _overlay_depth(project, overlay), request)
        depth_filters = _depth_filters(project, overlay, depth)
        fallback, zone_styles = style
        zones = current_zones(project) if zone_styles else None
        rendering_effect = {"effect": effect}
        if effect == "ring":
            rendering_effect["ring_radius"] = ring_radius
        if zone_styles:
            rendering_effect["zone_selection"] = zone_styles
            rendering_effect["zones_revision"] = zones.revision if zones else None
        etag = _asset_etag(
            overlay.path,
            {
                "renderer": f"categorical-point-overlay-v{_OVERLAY_RENDERER_VERSION}",
                "tile_size": TILE_SIZE,
                "selectors": _overlay_selectors(overlay),
                "selection": fallback,
                "depth": depth.model_dump() if depth else None,
                "depth_filters": depth_filters,
                "tile": [z, x, y],
                **rendering_effect,
            },
        )
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})

        def render() -> bytes | None:
            selections = (fallback, *(selection for _, selection in zone_styles))
            selected_genes = tuple(
                dict.fromkeys(gene for selection in selections for gene, _, _ in selection)
            )
            key = (
                *_overlay_cache_key(overlay),
                "category-selection",
                selected_genes,
                depth_filters,
            )
            if overlay.index_folder is not None:  # a section's: the tile's own transcripts
                tile_xs, tile_ys, _, tile_genes = _index_tile(project, overlay, z, x, y,
                                                              selected_genes,
                                                              _zrange(depth_filters))
                loaded = (tile_xs, tile_ys, tile_genes)
            else:
                loaded = category_selection_cache.get(key)
                if loaded is None:
                    loaded = _load_categorical_overlay(overlay, selected_genes, depth_filters)
                    category_selection_cache[key] = loaded
                    if len(category_selection_cache) > _CATEGORY_SELECTION_CACHE_SIZE:
                        category_selection_cache.popitem(last=False)
                else:
                    category_selection_cache.move_to_end(key)
            slots = None
            if zones is not None and zones.geometries:
                # (a section's transcripts are a tile's own: their zones too)
                zone_key = (*key, "zones", zones.revision,
                            *((z, x, y) if overlay.index_folder is not None else ()))
                positions = zone_assignment_cache.get(zone_key)
                if positions is None:
                    positions = zones.zone_of_points(loaded[0], loaded[1])
                    zone_assignment_cache[zone_key] = positions
                    if len(zone_assignment_cache) > _ZONE_CACHE_SIZE:
                        zone_assignment_cache.popitem(last=False)
                else:
                    zone_assignment_cache.move_to_end(zone_key)
                # Style 0 is the fallback; zone styles follow in order.
                lookup = np.zeros(len(zones.vocabulary) + 1, dtype=np.int16)
                for slot, (zone, _) in enumerate(zone_styles, start=1):
                    lookup[zones.vocabulary.index(zone) + 1] = slot
                slots = lookup[positions + 1]
            return _render_categorical_overlay_tile(
                *loaded,
                styles=[
                    {gene: (color, size) for gene, color, size in selection}
                    for selection in selections
                ],
                slots=slots,
                effect=effect,
                ring_radius=ring_radius,
                dimensions=_project_dimensions(project),
                z=z,
                x=x,
                y=y,
            )

        tile = rendered_tiles.get_or_render((project.project_id, etag), render)
        if tile is None:
            raise BackendError("annotation_tile_not_found", "Unknown tile.", status_code=404)
        return Response(
            tile,
            media_type="image/png",
            headers={"ETag": f'"{etag}"', "Cache-Control": "public, max-age=3600"},
        )

    def cached_transcript_overlay(
        overlay: ResolvedOverlay,
        filters: tuple = (),
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cache_key = (*_overlay_cache_key(overlay), "transcript-overlay", filters)
        with transcript_overlay_cache_lock:
            loaded = transcript_overlay_cache.get(cache_key)
            if loaded is None:
                loaded = _load_transcript_overlay(overlay, filters)
                transcript_overlay_cache[cache_key] = loaded
                if len(transcript_overlay_cache) > _TRANSCRIPT_OVERLAY_CACHE_SIZE:
                    transcript_overlay_cache.popitem(last=False)
            else:
                transcript_overlay_cache.move_to_end(cache_key)
        return loaded

    @app.get(
        "/api/v1/annotations/{project_id}/overlays/{overlay_id}/categories",
        response_model=OverlayCategorySearchResponse,
        response_model_exclude_none=True,
    )
    def overlay_category_search(
        project_id: str,
        overlay_id: str,
        q: str = Query(min_length=1, max_length=256),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> OverlayCategorySearchResponse:
        return category_search_payload(
            _project(catalog, project_id), overlay_id, q, limit, grouped_scaling=True
        )

    @app.get(
        "/api/v1/view/overlays/{overlay_id}/categories",
        response_model=OverlayCategorySearchResponse,
        response_model_exclude_none=True,
    )
    def direct_overlay_category_search(
        overlay_id: str,
        descriptor: str,
        q: str = Query(min_length=1, max_length=256),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> OverlayCategorySearchResponse:
        return category_search_payload(
            _direct_project(descriptor, app.state.view_roots),
            overlay_id,
            q,
            limit,
            grouped_scaling=False,
        )

    @app.get("/api/v1/annotations/{project_id}/overlays/{overlay_id}/categories/{z}/{x}/{y}.png")
    def overlay_category_tile(
        project_id: str,
        overlay_id: str,
        z: int,
        x: int,
        y: int,
        request: Request,
        gene: Annotated[list[str] | None, Query()] = None,
        color: Annotated[list[str] | None, Query()] = None,
        size: Annotated[list[float] | None, Query()] = None,
        style: str | None = Query(default=None, max_length=64),
        effect: Literal["dot", "ring"] = "dot",
        ring_radius: float = Query(default=6, ge=2, le=20),
    ) -> Response:
        # A `zones` query parameter only keys browser caches to the zone revision.
        if style is None:
            selection = (_category_selection(gene or [], color or [], size or []), ())
        elif gene or color or size:
            raise BackendError(
                "annotation_overlay_selection_invalid",
                "Give either a registered style or genes, not both.",
                status_code=422,
            )
        else:
            registered = category_styles.get(style)
            if registered is None:
                raise BackendError(
                    "annotation_overlay_style_unknown",
                    "Unknown transcript style; register it again.",
                    status_code=404,
                )
            selection = registered
        return category_tile_response(
            _project(catalog, project_id),
            overlay_id,
            z,
            x,
            y,
            request,
            selection,
            effect,
            ring_radius,
        )

    @app.post(
        "/api/v1/annotations/{project_id}/overlays/{overlay_id}/category-styles",
        response_model=CategoryStyleResponse,
    )
    def register_category_style(
        project_id: str, overlay_id: str, payload: CategoryStyleRequest
    ) -> CategoryStyleResponse:
        project = _project(catalog, project_id)
        _categorical_overlay(project, overlay_id)
        unknown = sorted(set(payload.zones).difference(zone_choices(project)))
        if unknown:
            raise BackendError(
                "annotation_overlay_selection_invalid",
                f"Unknown zones for this project: {unknown}",
                status_code=422,
            )

        def selection(entries: list[CategoryStyleEntry]) -> tuple[tuple[str, str, float], ...]:
            if not entries:
                return ()
            return _category_selection(
                [item.gene for item in entries],
                [item.color for item in entries],
                [item.size for item in entries],
            )

        style: _CategoryStyle = (
            selection(payload.fallback),
            tuple((zone, selection(payload.zones[zone])) for zone in sorted(payload.zones)),
        )
        genes = {
            gene for item in (style[0], *(item for _, item in style[1])) for gene, _, _ in item
        }
        if not genes or len(genes) > _MAX_STYLE_CATEGORIES:
            raise BackendError(
                "annotation_overlay_selection_invalid",
                f"A style draws between 1 and {_MAX_STYLE_CATEGORIES} distinct genes.",
                status_code=422,
            )
        digest = _identity_etag({"fallback": style[0], "zones": style[1]})
        category_styles[digest] = style
        category_styles.move_to_end(digest)
        if len(category_styles) > _CATEGORY_STYLE_CACHE_SIZE:
            category_styles.popitem(last=False)
        return CategoryStyleResponse(style=digest)

    @app.post(
        "/api/v1/annotations/{project_id}/overlays/{overlay_id}/transcript-enrichment",
        response_model=TranscriptEnrichmentResponse,
    )
    def transcript_enrichment(
        project_id: str,
        overlay_id: str,
        payload: TranscriptEnrichmentRequest,
        request: Request,
    ) -> TranscriptEnrichmentResponse:
        project = _project(catalog, project_id)
        overlay = _categorical_overlay(project, overlay_id)
        if overlay.config.semantic_type != "transcripts":
            raise BackendError(
                "annotation_overlay_not_transcripts",
                "This overlay is not declared as transcript data.",
                status_code=422,
            )
        target = _annotation_region_geometry(payload.target)
        references = _enrichment_references(payload)

        depth = _request_depth(project, _overlay_depth(project, overlay), request)
        if overlay.index_folder is not None:  # a section's: those in a field around the target
            xs, ys, values = _index_region(overlay, _enrichment_bounds(
                payload.reference_mode, target, references),
                _zrange(_depth_filters(project, overlay, depth)))
        else:
            xs, ys, values = cached_transcript_overlay(
                overlay, _depth_filters(project, overlay, depth))
        target_mask = intersects_xy(target, xs, ys)
        if payload.reference_mode == "field":
            reference_mask = ~target_mask
        else:
            reference_mask = intersects_xy(union_all(references), xs, ys) & ~target_mask
        result = _transcript_enrichment_response(
            overlay_id,
            payload,
            values,
            target_mask,
            reference_mask,
        )
        return result.model_copy(update={"depth": depth})

    @app.post(
        "/api/v1/annotations/{project_id}/overlays/{overlay_id}/cell-density",
        response_model=CellTranscriptDensityResponse,
    )
    def cell_transcript_density(
        project_id: str,
        overlay_id: str,
        payload: CellTranscriptDensityRequest,
        request: Request,
    ) -> CellTranscriptDensityResponse:
        project = _project(catalog, project_id)
        overlay = _categorical_overlay(project, overlay_id)
        if overlay.config.semantic_type != "transcripts":
            raise BackendError(
                "annotation_overlay_not_transcripts",
                "This overlay is not declared as transcript data.",
                status_code=422,
            )
        depth = _request_depth(project, _overlay_depth(project, overlay), request)
        if overlay.index_folder is not None:  # a section's: those where the cells are
            if _index_of(overlay).find(payload.feature) is None:
                raise BackendError(
                    "annotation_overlay_feature_not_found",
                    f"Transcript feature {payload.feature!r} is not available.",
                    status_code=404,
                )
            xs, ys, values = _index_region(overlay, union_all(
                [_annotation_region_geometry(region) for region in payload.cells]).bounds,
                _zrange(_depth_filters(project, overlay, depth)))
        else:
            xs, ys, values = cached_transcript_overlay(
                overlay, _depth_filters(project, overlay, depth))
        selected = values == payload.feature
        if overlay.index_folder is None and not np.any(selected) and payload.feature not in set(
            cached_transcript_overlay(overlay)[2]
        ):
            raise BackendError(
                "annotation_overlay_feature_not_found",
                f"Transcript feature {payload.feature!r} is not available.",
                status_code=404,
            )
        feature_xs, feature_ys = xs[selected], ys[selected]
        cells = []
        for region in payload.cells:
            geometry = _annotation_region_geometry(region)
            count = int(np.count_nonzero(intersects_xy(geometry, feature_xs, feature_ys)))
            cells.append(
                CellTranscriptDensityValue(
                    annotation_id=region.annotation_id,
                    count=count,
                    area=float(geometry.area),
                    density=float(count * 1_000 / geometry.area),
                )
            )
        return CellTranscriptDensityResponse(
            depth=depth,
            overlay_id=overlay_id,
            feature=payload.feature,
            area_unit=project.config.units,
            area_scale=1_000.0,
            cells=cells,
        )

    @app.get("/api/v1/view/overlays/{overlay_id}/categories/{z}/{x}/{y}.png")
    def direct_overlay_category_tile(
        overlay_id: str,
        z: int,
        x: int,
        y: int,
        request: Request,
        descriptor: str,
        gene: Annotated[list[str] | None, Query()] = None,
        color: Annotated[list[str] | None, Query()] = None,
        size: Annotated[list[float] | None, Query()] = None,
        effect: Literal["dot", "ring"] = "dot",
        ring_radius: float = Query(default=6, ge=2, le=20),
    ) -> Response:
        return category_tile_response(
            _direct_project(descriptor, app.state.view_roots),
            overlay_id,
            z,
            x,
            y,
            request,
            (_category_selection(gene or [], color or [], size or []), ()),
            effect,
            ring_radius,
        )

    def _transcripts(project_id: str, layer_id: str) -> Any:
        from .transcript_index import open_index

        project = _project(catalog, project_id)
        try:
            layer = project.transcript_layer(layer_id)
        except KeyError as error:
            raise BackendError("annotation_transcripts_not_found",
                               "Unknown transcript layer.", status_code=404) from error
        _assert_runtime_path(project, layer.index_path)
        try:
            return open_index(layer.index_path)
        except (OSError, ValueError) as error:
            raise BackendError("annotation_transcripts_unavailable",
                               f"The transcripts cannot be read: {error}",
                               status_code=404) from error

    def _cells(project_id: str, layer_id: str) -> Any:
        from .cell_index import open_cell_index

        project = _project(catalog, project_id)
        try:
            layer = project.cell_layer(layer_id)
        except KeyError as error:
            raise BackendError("annotation_cells_not_found", "Unknown cell layer.",
                               status_code=404) from error
        _assert_runtime_path(project, layer.index_path)
        try:
            return project, layer, open_cell_index(layer.index_path)
        except (OSError, ValueError) as error:
            raise BackendError("annotation_cells_unavailable",
                               f"The cells cannot be read: {error}", status_code=404) from error

    def _cell_types(project: Any, layer: Any, index: Any, types_id: str) -> Any:
        from .cell_index import cell_types_of

        config = next((t for t in layer.config.types if t.types_id == types_id), None)
        if config is None:
            raise BackendError("annotation_cell_types_not_found", "Unknown cell types.",
                               status_code=404)
        path = layer.types[types_id]
        _assert_runtime_path(project, path)
        try:
            return path, cell_types_of(path, index, column=config.column,
                                       id_column=config.id_column)
        except (OSError, ValueError) as error:
            raise BackendError("annotation_cell_types_invalid",
                               f"The cell types cannot be read: {error}",
                               status_code=422) from error

    @app.get("/api/v1/annotations/{project_id}/cells/{layer_id}/{level}/{x}/{y}.bin")
    def cell_tile(project_id: str, layer_id: str, level: int, x: int, y: int,
                  request: Request) -> Response:
        """A tile's cells (those whose centre is in it): outlines zoomed in, dots zoomed out."""
        from .cell_index import OUTLINE_CAP

        _, _, index = _cells(project_id, layer_id)
        if not 0 <= level < index.levels:
            raise BackendError("annotation_cells_level", "No such level.", status_code=404)
        etag = hashlib.sha256(json.dumps(
            [str(index.folder), index.about.get("cells"), index.about.get("seconds"),
             level, x, y, OUTLINE_CAP]).encode()).hexdigest()[:32]
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        body = index.tile(level, x, y).to_bytes({"level": level, "tile": [x, y]})
        return Response(body, media_type="application/octet-stream",
                        headers={"ETag": f'"{etag}"', "Cache-Control": "private, max-age=3600"})

    @app.get("/api/v1/annotations/{project_id}/cells/{layer_id}/types/{types_id}.bin")
    def cell_types(project_id: str, layer_id: str, types_id: str,
                   request: Request) -> Response:
        """Each cell's type, from a table of them."""
        project, layer, index = _cells(project_id, layer_id)
        path, types = _cell_types(project, layer, index, types_id)
        st = path.stat()
        etag = hashlib.sha256(json.dumps(
            [str(path), st.st_mtime_ns, st.st_size, str(index.folder),
             index.about.get("seconds")]).encode()).hexdigest()[:32]
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        return Response(types.to_bytes({"types_id": types_id}),
                        media_type="application/octet-stream",
                        headers={"ETag": f'"{etag}"', "Cache-Control": "private, max-age=3600"})

    @app.get("/api/v1/annotations/{project_id}/cells/{layer_id}/embeddings/{embedding_id}.bin")
    def cell_embedding(project_id: str, layer_id: str, embedding_id: str,
                       request: Request) -> Response:
        """Each cell's position in an embedding (a UMAP), by the cell's number."""
        from .cell_index import embedding_of

        project, layer, index = _cells(project_id, layer_id)
        config = next((e for e in layer.config.embeddings if e.embedding_id == embedding_id),
                      None)
        if config is None:
            raise BackendError("annotation_cell_embedding_not_found", "Unknown embedding.",
                               status_code=404)
        path = layer.embeddings[embedding_id]
        _assert_runtime_path(project, path)
        try:
            st = path.stat()
            got = embedding_of(path, index, x=config.x, y=config.y, id_column=config.id_column)
        except (OSError, ValueError) as error:
            raise BackendError("annotation_cell_embedding_invalid",
                               f"The embedding cannot be read: {error}",
                               status_code=422) from error
        etag = hashlib.sha256(json.dumps(
            [str(path), st.st_mtime_ns, st.st_size, str(index.folder),
             index.about.get("seconds")]).encode()).hexdigest()[:32]
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        return Response(got.to_bytes({"embedding_id": embedding_id}),
                        media_type="application/octet-stream",
                        headers={"ETag": f'"{etag}"', "Cache-Control": "private, max-age=3600"})

    def _cell_matrix(project: Any, layer: Any, index: Any) -> Any:
        from .cell_index import matrix_of

        if layer.matrix is None:
            raise BackendError("annotation_cell_genes_none", "These cells have no counts by gene.",
                               status_code=404)
        _assert_runtime_path(project, layer.matrix)
        try:
            return matrix_of(layer.matrix, index)
        except (OSError, ValueError, KeyError) as error:
            raise BackendError("annotation_cell_genes_invalid",
                               f"The counts by gene cannot be read: {error}",
                               status_code=422) from error

    @app.get("/api/v1/annotations/{project_id}/cells/{layer_id}/genes")
    def cell_genes(project_id: str, layer_id: str,
                   q: str = Query(default="", max_length=100)) -> dict[str, Any]:
        """Genes of the cells' counts by their name."""
        project, layer, index = _cells(project_id, layer_id)
        matrix = _cell_matrix(project, layer, index)
        return {"genes": matrix.search(q), "count": len(matrix.genes)}

    @app.get("/api/v1/annotations/{project_id}/cells/{layer_id}/gene.bin")
    def cell_gene(project_id: str, layer_id: str, request: Request,
                  name: str = Query(min_length=1, max_length=100)) -> Response:
        """A gene's count in each cell, by the cell's number."""
        from .cell_index import gene_bytes

        project, layer, index = _cells(project_id, layer_id)
        matrix = _cell_matrix(project, layer, index)
        column = matrix.find(name)
        if column is None:
            raise BackendError("annotation_cell_gene_not_found", f"No gene {name!r}.",
                               status_code=404)
        st = matrix.path.stat()
        etag = hashlib.sha256(json.dumps(
            [str(matrix.path), st.st_mtime_ns, st.st_size, str(index.folder),
             index.about.get("seconds"), column]).encode()).hexdigest()[:32]
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        body = gene_bytes(matrix.values(column), {"gene": matrix.names[column]})
        return Response(body, media_type="application/octet-stream",
                        headers={"ETag": f'"{etag}"', "Cache-Control": "private, max-age=3600"})

    @app.get("/api/v1/annotations/{project_id}/cells/{layer_id}/centres.bin")
    def cell_centres(project_id: str, layer_id: str, request: Request) -> Response:
        """Each cell's centre, by the cell's number."""
        from .cell_index import centres_bytes

        _, _, index = _cells(project_id, layer_id)
        etag = hashlib.sha256(json.dumps(
            [str(index.folder), index.about.get("cells"),
             index.about.get("seconds")]).encode()).hexdigest()[:32]
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        return Response(centres_bytes(index), media_type="application/octet-stream",
                        headers={"ETag": f'"{etag}"', "Cache-Control": "private, max-age=3600"})

    @app.get("/api/v1/annotations/{project_id}/cells/{layer_id}/at")
    def cell_at(project_id: str, layer_id: str, x: float, y: float) -> dict[str, Any]:
        """The cell under a point (project units): its id and its type in each table."""
        from .cell_index import NO_TYPE

        project, layer, index = _cells(project_id, layer_id)
        n = index.at(x, y)
        if n is None:
            return {"cell": None}
        types: dict[str, str | None] = {}
        for t in layer.config.types:
            try:
                _, got = _cell_types(project, layer, index, t.types_id)
            except BackendError:
                continue
            code = int(got.codes[n])
            types[t.types_id] = None if code == NO_TYPE else got.categories[code]
        return {"n": n, "cell": str(index.ids[n]), "types": types}

    @app.get("/api/v1/annotations/{project_id}/transcripts/{layer_id}/{level}/{x}/{y}.bin")
    def transcript_tile(
        project_id: str, layer_id: str, level: int, x: int, y: int, request: Request,
        genes: str = Query(default="", max_length=4000,
                           description="the genes' numbers, comma-separated"),
        all: bool = Query(default=False, description="all transcripts (sampled when zoomed "
                          "out), whatever their gene"),
        zmin: float | None = None, zmax: float | None = None,
        smin: float | None = Query(default=None, ge=0, le=1, description="only transcripts "
                                   "at or above this score (certainty)"),
    ) -> Response:
        """A tile's transcripts: every one at level 0, zoomed out a share of each gene, the
        same in every tile of the level (about gene_cap of a gene in its densest tile; of all
        every n-th, about all_cap in the densest), each with its gene and plane."""
        from .transcript_index import SAMPLING

        index = _transcripts(project_id, layer_id)
        if not 0 <= level < index.levels:
            raise BackendError("annotation_transcripts_level", "No such level.",
                               status_code=404)
        try:
            wanted = None if all else [int(v) for v in genes.split(",") if v.strip()]
        except ValueError as error:
            raise BackendError("annotation_transcripts_genes",
                               "genes: numbers separated by commas", status_code=422) from error
        if wanted is not None and len(wanted) > 64:
            raise BackendError("annotation_transcripts_genes", "At most 64 genes at once.",
                               status_code=422)
        zrange = (zmin if zmin is not None else -math.inf,
                  zmax if zmax is not None else math.inf) \
            if zmin is not None or zmax is not None else None
        etag = hashlib.sha256(json.dumps(
            [str(index.folder), index.about.get("transcripts"), index.about.get("seconds"),
             level, x, y, wanted, zrange is not None and list(zrange), smin,
             SAMPLING]).encode()).hexdigest()[:32]
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        points = index.tile(level, x, y, wanted, zrange, smin)
        body = points.to_bytes({"level": level, "tile": [x, y]})
        return Response(body, media_type="application/octet-stream",
                        headers={"ETag": f'"{etag}"', "Cache-Control": "private, max-age=3600"})

    @app.get("/api/v1/annotations/{project_id}/transcripts/{layer_id}/genes",
             response_model=ExpressionSearchResponse)
    def transcript_genes(project_id: str, layer_id: str,
                         q: str = Query(default="", max_length=256),
                         limit: int = Query(default=20, ge=1, le=100)
                         ) -> ExpressionSearchResponse:
        """Genes of the layer by name (those whose name starts so first), each with its
        transcripts in the section, in the gene layers' form."""
        index = _transcripts(project_id, layer_id)
        return ExpressionSearchResponse(expression_id=layer_id, query=q, features=[
            ExpressionFeature(feature_index=i, feature_id=index.names[i],
                              feature_symbol=index.names[i],
                              nonzero_count=int(index.totals[i]), default_vmax=1.0)
            for i in index.search(q, limit)])

    @app.get("/api/v1/annotations/{project_id}/transcripts/{layer_id}/names")
    def transcript_names(project_id: str, layer_id: str) -> list[str]:
        """Every gene's name, by its number in the tiles."""
        return list(_transcripts(project_id, layer_id).names)

    @app.get("/api/v1/annotations/{project_id}/transcripts/{layer_id}/resolve",
             response_model=ExpressionResolveResponse)
    def transcript_resolve(project_id: str, layer_id: str,
                           names: str = Query(min_length=1, max_length=20_000)
                           ) -> ExpressionResolveResponse:
        """The genes named in a list (separated by commas, spaces or new lines)."""
        index = _transcripts(project_id, layer_id)
        found, missing, seen = [], [], set()
        for name in re.split(r"[\s,;]+", names.strip()):
            if not name:
                continue
            i = index.find(name)
            if i is None:
                missing.append(name)
            elif i not in seen:
                seen.add(i)
                found.append(ExpressionFeature(
                    feature_index=i, feature_id=index.names[i], feature_symbol=index.names[i],
                    nonzero_count=int(index.totals[i]), default_vmax=1.0))
        return ExpressionResolveResponse(features=found, missing=missing)

    @app.get(
        "/api/v1/annotations/{project_id}/expressions/{expression_id}/features",
        response_model=ExpressionSearchResponse,
    )
    def expression_search(
        project_id: str,
        expression_id: str,
        q: str = Query(min_length=1, max_length=256),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> ExpressionSearchResponse:
        project = _project(catalog, project_id)
        expression = _expression(project, expression_id)
        cache = _load_expression_cache(project, expression)
        query = q.casefold()
        matches: list[tuple[int, str, int, ExpressionFeature]] = []
        for feature in cache.features:
            fields = [feature.feature_id]
            if feature.feature_symbol is not None:
                fields.append(feature.feature_symbol)
            folded = [value.casefold() for value in fields]
            if query in folded:
                rank = 0
            elif any(value.startswith(query) for value in folded):
                rank = 1
            elif any(query in value for value in folded):
                rank = 2
            else:
                continue
            label = (feature.feature_symbol or feature.feature_id).casefold()
            matches.append((rank, label, feature.feature_index, feature))
        matches.sort(key=lambda item: item[:3])
        return ExpressionSearchResponse(
            expression_id=expression_id,
            query=q,
            features=[item[3] for item in matches[:limit]],
        )

    @app.get(
        "/api/v1/annotations/{project_id}/expressions/{expression_id}/features/"
        "{feature_index}/{z}/{x}/{y}.png"
    )
    def expression_tile(
        project_id: str,
        expression_id: str,
        feature_index: int,
        z: int,
        x: int,
        y: int,
        request: Request,
        vmin: float | None = Query(default=None),
        vmax: float | None = Query(default=None),
    ) -> Response:
        project = _project(catalog, project_id)
        expression = _expression(project, expression_id)
        cache = _load_expression_cache(project, expression)
        if not 0 <= feature_index < len(cache.features):
            raise BackendError(
                "annotation_expression_feature_not_found",
                "Unknown expression feature index.",
                status_code=404,
            )
        key = (cache.identity, feature_index)
        loaded = feature_cache.get(key)
        if loaded is None:
            loaded = _load_expression_column(cache, feature_index)
            feature_cache[key] = loaded
            if len(feature_cache) > _FEATURE_CACHE_SIZE:
                feature_cache.popitem(last=False)
        else:
            feature_cache.move_to_end(key)
        if (vmin is None) != (vmax is None):
            raise BackendError(
                "annotation_expression_range_invalid",
                "Expression tiles require both vmin and vmax when either is supplied.",
                status_code=422,
            )
        value_range = loaded[3]
        if vmin is not None and vmax is not None:
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
                raise BackendError(
                    "annotation_expression_range_invalid",
                    "Expression tile vmax must be finite and greater than vmin.",
                    status_code=422,
                )
            value_range = (float(vmin), float(vmax))
        rendered = (loaded[0], loaded[1], loaded[2], value_range)
        etag = _identity_etag(
            {
                "cache_identity": cache.identity,
                "renderer": f"expression-point-v{_EXPRESSION_RENDERER_VERSION}",
                "tile_size": TILE_SIZE,
                "feature_index": feature_index,
                "range": list(value_range),
                "zero_transparent": True,
                "tile": [z, x, y],
            }
        )
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        tile = _render_overlay_tile(
            *rendered,
            dimensions=_project_dimensions(project),
            z=z,
            x=x,
            y=y,
            zero_transparent=True,
            lattice=_expression_grid(cache, expression.config.voronoi),
            sites=_expression_sites(cache, expression.config.voronoi),
        )
        if tile is None:
            raise BackendError("annotation_tile_not_found", "Unknown tile.", status_code=404)
        return Response(
            tile,
            media_type="image/png",
            headers={"ETag": f'"{etag}"', "Cache-Control": "public, max-age=3600"},
        )

    def _histogram(values: np.ndarray, bins: int) -> dict[str, Any]:
        values = values[np.isfinite(values) & (values > 0)]
        top = float(values.max()) if len(values) else 1.0
        counts, _ = np.histogram(values, bins=bins, range=(0.0, top if top > 0 else 1.0))
        return {"max": top, "counts": counts.tolist(), "nonzero": int(len(values))}

    @app.get(
        "/api/v1/annotations/{project_id}/expressions/{expression_id}/features/"
        "{feature_index}/histogram"
    )
    def expression_histogram(
        project_id: str, expression_id: str, feature_index: int,
        bins: int = Query(default=96, ge=8, le=512),
    ) -> dict[str, Any]:
        """A gene's values where it was counted (the zeros left out): ``counts`` in ``bins``
        equal steps from 0 to ``max``, for the range slider."""
        project = _project(catalog, project_id)
        expression = _expression(project, expression_id)
        cache = _load_expression_cache(project, expression)
        _, values = _channel_values(cache, _feature_indices(cache, str(feature_index)))
        feature = cache.features[feature_index]
        return {**_histogram(values, bins),
                "default_vmin": feature.default_vmin, "default_vmax": feature.default_vmax}

    @app.get(
        "/api/v1/annotations/{project_id}/expressions/{expression_id}/sets/{features}/histogram"
    )
    def expression_set_histogram(
        project_id: str, expression_id: str, features: str,
        bins: int = Query(default=96, ge=8, le=512),
    ) -> dict[str, Any]:
        """A marker set's values (the mean of its genes per bin, where any was counted), as a
        gene's; its default range from 0 to the 99th percentile."""
        project = _project(catalog, project_id)
        expression = _expression(project, expression_id)
        cache = _load_expression_cache(project, expression)
        indices = _feature_indices(cache, features)
        _, values = _channel_values(cache, indices)
        return {**_histogram(values, bins), "default_vmin": 0.0,
                "default_vmax": _set_top(cache, indices)}

    @app.get(
        "/api/v1/annotations/{project_id}/expressions/{expression_id}/resolve",
        response_model=ExpressionResolveResponse,
    )
    def expression_resolve(
        project_id: str, expression_id: str,
        names: str = Query(min_length=1, max_length=20_000),
    ) -> ExpressionResolveResponse:
        """The genes of a list (a marker set typed or pasted: symbols or ids, separated by
        commas, spaces or new lines), each by its exact name whatever its case; those not
        found are said."""
        project = _project(catalog, project_id)
        expression = _expression(project, expression_id)
        cache = _load_expression_cache(project, expression)
        by_name: dict[str, ExpressionFeature] = {}
        for feature in cache.features:
            for value in (feature.feature_symbol, feature.feature_id):
                if value:
                    by_name.setdefault(value.casefold(), feature)
        found: list[ExpressionFeature] = []
        missing: list[str] = []
        seen: set[int] = set()
        for name in re.split(r"[\s,;]+", names.strip()):
            if not name:
                continue
            feature = by_name.get(name.casefold())
            if feature is None:
                missing.append(name)
            elif feature.feature_index not in seen:
                seen.add(feature.feature_index)
                found.append(feature)
        if len(found) > _MAX_SET_GENES:
            raise BackendError("annotation_expression_set_too_large",
                               f"A marker set holds at most {_MAX_SET_GENES} genes.",
                               status_code=422)
        return ExpressionResolveResponse(features=found, missing=missing)

    genes_layers: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()

    @app.get(
        "/api/v1/annotations/{project_id}/expressions/{expression_id}/genes/{z}/{x}/{y}.png"
    )
    def expression_genes_tile(
        project_id: str,
        expression_id: str,
        z: int,
        x: int,
        y: int,
        request: Request,
        gene: list[str] = Query(
            description="<feature index>:<colour rrggbb>:<low>:<high>[:<size>], once per gene, "
            "the top one first; a marker set's indices joined by '+' (its genes' mean); size: "
            "the bins' squares times this (1: as large as the bin)"
        ),
    ) -> Response:
        """Several genes at once, each in its colour, the first on top of the next: a bin is
        transparent at a gene's low end and solid at its high end, in squares as large as the
        gene's size says. A marker set is one colour, its value per bin the mean of its
        genes."""
        project = _project(catalog, project_id)
        expression = _expression(project, expression_id)
        cache = _load_expression_cache(project, expression)
        if not 1 <= len(gene) <= 12:
            raise BackendError("annotation_expression_genes_invalid",
                               "Ask for one to twelve genes.", status_code=422)
        genes = []
        for item in gene:
            parts = item.split(":")
            try:
                index, color, low, high = parts[0], parts[1], float(parts[2]), float(parts[3])
                size = float(parts[4]) if len(parts) > 4 else 1.0
            except (IndexError, ValueError) as error:
                raise BackendError("annotation_expression_genes_invalid",
                                   f"{item!r}: <index>:<rrggbb>:<low>:<high>[:<size>]",
                                   status_code=422) from error
            if len(parts) > 5 or not (np.isfinite(size) and 0.1 <= size <= 5):
                raise BackendError("annotation_expression_genes_invalid",
                                   f"{item!r}: a size from 0.1 to 5.", status_code=422)
            indices = _feature_indices(cache, index)
            if not (np.isfinite(low) and np.isfinite(high) and high > low):
                raise BackendError("annotation_expression_range_invalid",
                                   f"{item!r}: high must be above low.", status_code=422)
            genes.append((indices, _hex_rgb(color), low, high, size))
        layers = []
        for indices, rgb, low, high, _size in genes:
            key = (cache.identity, indices, rgb, low, high)
            layer = genes_layers.get(key)
            if layer is None:
                layer = _genes_layer(cache, [(indices, rgb, low, high)])
                genes_layers[key] = layer
                if len(genes_layers) > _FEATURE_CACHE_SIZE:
                    genes_layers.popitem(last=False)
            else:
                genes_layers.move_to_end(key)
            layers.append(layer)
        etag = _identity_etag(
            {
                "cache_identity": cache.identity,
                "renderer": f"expression-genes-v{_EXPRESSION_RENDERER_VERSION}",
                "tile_size": TILE_SIZE,
                "genes": [[list(g[0]), *g[1], g[2], g[3], g[4]] for g in genes],
                "tile": [z, x, y],
            }
        )
        if _etag_matches(request, etag):
            return Response(status_code=304, headers={"ETag": f'"{etag}"'})
        from PIL import Image

        lattice = _expression_grid(cache, expression.config.voronoi)
        sites = _expression_sites(cache, expression.config.voronoi)
        canvas = None
        # the last asked for at the bottom, the first on top
        for (_, _, _, _, size), (xs, ys, strength, rgba) in reversed(list(zip(genes, layers))):
            image = _overlay_tile_image(
                xs, ys, strength, (0.0, 1.0),
                dimensions=_project_dimensions(project), z=z, x=x, y=y,
                lattice=(lattice[0] * size, lattice[1]) if lattice else None, colors=rgba,
                sites=sites,
            )
            if image is None:
                canvas = None
                break
            canvas = image if canvas is None else Image.alpha_composite(canvas, image)
        tile = None
        if canvas is not None:
            output = io.BytesIO()
            canvas.save(output, format="PNG", optimize=True)
            tile = output.getvalue()
        if tile is None:
            raise BackendError("annotation_tile_not_found", "Unknown tile.", status_code=404)
        return Response(
            tile,
            media_type="image/png",
            headers={"ETag": f'"{etag}"', "Cache-Control": "public, max-age=3600"},
        )

    register_project_management_routes(app, catalog)
    register_panel_routes(app, catalog, panels)
    register_annotation_assistance_routes(app, catalog, cached_transcript_overlay, current_zones)

    @app.get("/")
    @app.get("/annotations/")
    @app.get("/annotations/{project_id}/")
    @app.get("/view/")
    @app.get("/panels/")
    def frontend(request: Request, project_id: str = "") -> HTMLResponse:
        if project_id:
            _project(catalog, project_id)
        return HTMLResponse(_frontend_html(project_id, csrf_token, prefix_of(request)))

    @app.get("/assets/{asset_path:path}")
    def frontend_asset(asset_path: str) -> FileResponse:
        relative = PurePosixPath(asset_path)
        if (
            not asset_path
            or relative.is_absolute()
            or any(part in {"", ".", ".."} for part in relative.parts)
            or "\\" in asset_path
        ):
            raise BackendError("asset_not_found", "Unknown asset.", status_code=404)
        if relative == PurePosixPath("polyptich-ui.css"):
            resource = files("polyptich.www").joinpath("static", "polyptich-ui.css")
        else:
            resource = files("bruegel.web").joinpath("assets", *relative.parts)
        if not resource.is_file():
            raise BackendError("asset_not_found", "Unknown asset.", status_code=404)
        return FileResponse(str(resource))

    return app


def _describe_project(
    project: AnnotationProject,
    csrf_token: str,
    *,
    restart_available: bool = False,
    proxy_prefix: str = "",
    api_root: str | None = None,
    query_suffix: str = "",
) -> ProjectDescriptor:
    api_root = api_root or f"{proxy_prefix}/api/v1/annotations/{project.project_id}"
    rasters = []
    for raster in project.rasters:
        _assert_runtime_path(project, raster.path)
        available = stores.available(raster.path)
        height, width, shapes = (0, 0, [])
        channels = list(raster.config.channels or [])
        if available:
            height, width, shapes = _raster_dimensions(raster.path)
            if raster.config.depth:
                _, levels = _open_ngff(raster.path)
                if any(
                    len(level.shape) != 4
                    or level.shape[1] != len(project.config.depth_axis.positions)
                    for level in levels
                ):
                    raise BackendError(
                        "annotation_raster_invalid",
                        "Image stack depth does not match the project axis.",
                        status_code=422,
                    )
            channel_count = shapes[0][0]
            channels = raster.config.channels or list(range(min(channel_count, 3)))
            if raster.config.channel_display:
                channels = [c.index for c in raster.config.channel_display]
            if max(channels) >= channel_count:
                raise BackendError(
                    "annotation_raster_invalid",
                    f"Raster {raster.config.raster_id!r} selects a missing channel.",
                    status_code=422,
                )
        raster_query_suffix = query_suffix
        if available:
            version = _asset_etag(
                raster.path,
                {
                    "renderer": RASTER_RENDERER_VERSION,
                    "tile_size": TILE_SIZE,
                    "quality": RASTER_JPEG_QUALITY,
                    "channels": channels,
                },
            )[:16]
            separator = "&" if query_suffix else "?"
            raster_query_suffix = f"{query_suffix}{separator}v={version}"
        display = (raster_channels.defaults(raster.path, raster.config.channel_display)
                   if available and raster.config.channel_display else [])
        rasters.append(
            RasterDescriptor(
                channel_display=[RasterChannelDescriptor(**c) for c in display],
                channel_histogram_url=(
                    f"{api_root}/rasters/{raster.config.raster_id}/channels/{{channel}}/"
                    f"histogram{query_suffix}" if display else ""),
                depth=raster.config.depth,
                raster_id=raster.config.raster_id,
                label=raster.config.label or raster.config.raster_id.replace("_", " ").title(),
                available=available,
                width=width,
                height=height,
                level_count=len(shapes),
                level_shapes_cyx=shapes,
                channels=channels,
                visible=raster.config.visible,
                opacity=raster.config.opacity,
                tile_size=TILE_SIZE,
                tile_url=(
                    f"{api_root}/rasters/"
                    f"{raster.config.raster_id}/{{z}}/{{x}}/{{y}}.jpg{raster_query_suffix}"
                ),
            )
        )
    overlays = []
    for overlay in project.overlays:
        _assert_runtime_path(project, overlay.path)
        separator = "&" if query_suffix else "?"
        version = (
            _asset_etag(
                overlay.path,
                {
                    "renderer": _OVERLAY_RENDERER_VERSION,
                    "selectors": _overlay_selectors(overlay),
                    "depth_axis": project.config.depth_axis.model_dump()
                    if _overlay_depth(project, overlay)
                    else None,
                },
            )[:16]
            if overlay.path.is_file()
            else str(_OVERLAY_RENDERER_VERSION)
        )
        overlay_query_suffix = f"{query_suffix}{separator}v={version}"
        overlays.append(
            OverlayDescriptor(
                depth=_overlay_depth(project, overlay),
                overlay_id=overlay.config.overlay_id,
                label=overlay.config.label or overlay.config.overlay_id.replace("_", " ").title(),
                format=overlay.config.format,
                available=overlay.path.is_file(),
                visible=overlay.config.visible,
                opacity=overlay.config.opacity,
                tile_url=(
                    f"{api_root}/overlays/"
                    f"{overlay.config.overlay_id}/{{z}}/{{x}}/{{y}}.png{overlay_query_suffix}"
                ),
                category_column=overlay.config.category_column,
                category_scaling_required=overlay.config.category_scaling_group is not None,
                category_search_url=(
                    f"{api_root}/overlays/{overlay.config.overlay_id}/categories{query_suffix}"
                    if overlay.config.category_column is not None
                    else None
                ),
                category_tile_url=(
                    f"{api_root}/overlays/{overlay.config.overlay_id}/categories/"
                    f"{{z}}/{{x}}/{{y}}.png{overlay_query_suffix}"
                    if overlay.config.category_column is not None
                    else None
                ),
                category_style_url=(
                    f"{api_root}/overlays/{overlay.config.overlay_id}/category-styles"
                    if overlay.config.category_column is not None and not query_suffix
                    else None
                ),
                transcript_enrichment_url=(
                    f"{api_root}/overlays/{overlay.config.overlay_id}/transcript-enrichment"
                    if overlay.config.semantic_type == "transcripts" and overlay.path.is_file()
                    else None
                ),
                cell_density_url=(
                    f"{api_root}/overlays/{overlay.config.overlay_id}/cell-density"
                    if overlay.config.semantic_type == "transcripts" and overlay.path.is_file()
                    else None
                ),
            )
        )
    expressions = []
    for expression in project.expressions:
        available, diagnostics, normalization = _expression_status(project, expression)
        config = expression.config
        start_genes: list[ExpressionStartGene] = []
        if available and config.genes:
            start_genes, missing = _expression_start_genes(project, expression)
            diagnostics = [*diagnostics, *(f"{name!r} is no gene of this layer"
                                           for name in missing)]
        expressions.append(
            ExpressionDescriptor(
                expression_id=config.expression_id,
                label=config.label,
                available=available,
                diagnostics=diagnostics,
                visible=config.visible,
                opacity=config.opacity,
                normalization=normalization,
                search_url=(f"{api_root}/expressions/{config.expression_id}/features"),
                tile_url=(
                    f"{api_root}/expressions/"
                    f"{config.expression_id}/features/{{feature_index}}/{{z}}/{{x}}/{{y}}.png"
                ),
                genes_tile_url=(
                    f"{api_root}/expressions/{config.expression_id}/genes/{{z}}/{{x}}/{{y}}.png"
                ),
                histogram_url=(
                    f"{api_root}/expressions/{config.expression_id}/features/"
                    "{feature_index}/histogram"
                ),
                set_histogram_url=(
                    f"{api_root}/expressions/{config.expression_id}/sets/{{features}}/histogram"
                ),
                resolve_url=f"{api_root}/expressions/{config.expression_id}/resolve",
                outline=_expression_outline(project, expression) if available else None,
                genes=start_genes,
            )
        )
    groups = []
    for index, group in enumerate(project.groups):
        config = group.config
        initial_revision = _initial_revision(project, group)
        groups.append(
            GroupDescriptor(
                group_id=config.group_id,
                label=config.label or config.group_id.replace("_", " ").title(),
                geometry_types=list(config.geometry_types),
                editable=config.editable,
                fields=[
                    FieldDescriptor(
                        name=field.name,
                        value_type=field.value_type,
                        default=field.default,
                        choices=list(field.choices),
                        required=field.required,
                        multiple=field.multiple,
                        minimum=field.minimum,
                        maximum=field.maximum,
                    )
                    for field in config.fields
                ],
                fixed_properties=dict(config.fixed_properties),
                reviewed_field=config.reviewed_field,
                reviewed_value=config.reviewed_value,
                visible=config.visible,
                opacity=config.opacity
                if config.opacity is not None
                else (0.72 if config.editable else 0.42),
                color=config.color or _GROUP_COLORS[index % len(_GROUP_COLORS)],
                url=f"{api_root}/groups/{config.group_id}",
                export_url=(
                    f"{api_root}/groups/{config.group_id}/export" if config.editable else None
                ),
                import_initial_url=(
                    f"{api_root}/groups/{config.group_id}/draft/import-initial"
                    if config.editable and group.generated_initial_path is not None
                    else None
                ),
                normalize_polygons_url=(
                    f"{api_root}/groups/{config.group_id}/draft/normalize-polygons"
                    if config.editable and "polygon" in config.geometry_types
                    else None
                ),
                initial_available=initial_revision is not None,
                initial_revision=initial_revision,
                draft_exists=bool(group.draft_path and group.draft_path.is_file()),
                comparison=config.comparison,
                comparison_url=f"{api_root}/groups/{config.group_id}/typing-comparison"
                if config.comparison and not query_suffix
                else None,
            )
        )
    config = project.config
    return ProjectDescriptor(
        depth_axis=config.depth_axis,
        project_id=config.project_id,
        title=config.title,
        description=config.description,
        dataset_id=config.dataset_id,
        coordinate_system=f"full-resolution {config.units} (x, y)",
        coordinate_extent=list(config.coordinate_extent),
        axis_convention=config.axis_convention,
        units=config.units,
        csrf_token=csrf_token,
        restart_available=restart_available,
        annotation_profile=(
            AnnotationProfileDescriptor(
                type=config.annotation_profile.type,
                group_id=config.annotation_profile.group_id,
                nucleus_proposal_group_id=config.annotation_profile.nucleus_proposal_group_id,
                zone_group_id=config.annotation_profile.zone_group_id,
                accept_nucleus_proposals_url=(
                    f"{api_root}/groups/{config.annotation_profile.group_id}/"
                    "nucleus-proposals/accept"
                    if config.annotation_profile.nucleus_proposal_group_id is not None
                    else None
                ),
            )
            if config.annotation_profile is not None
            else None
        ),
        rasters=rasters,
        overlays=overlays,
        expressions=expressions,
        transcripts=[_transcripts_descriptor(project, layer, api_root, query_suffix)
                     for layer in project.transcripts],
        cells=[_cells_descriptor(project, layer, api_root, query_suffix)
               for layer in project.cells],
        layer_order=list(project.config.layer_order),
        groups=groups,
    )


def _cells_descriptor(project: AnnotationProject, layer: Any, api_root: str,
                      query_suffix: str) -> CellLayerDescriptor:
    from .cell_index import open_cell_index

    _assert_runtime_path(project, layer.index_path)
    config = layer.config
    base = f"{api_root}/cells/{config.layer_id}"
    try:
        index = open_cell_index(layer.index_path)
    except (OSError, ValueError) as error:
        return CellLayerDescriptor(layer_id=config.layer_id, label=config.label,
                                   available=False, visible=config.visible,
                                   opacity=config.opacity, diagnostics=[str(error)])
    about = index.about
    version = f"v={about.get('cells')}-{int(about.get('seconds') or 0)}"
    suffix = f"{query_suffix}{'&' if query_suffix else '?'}{version}"
    outline_levels = next((level for level in range(index.levels)
                           if not index.outlines_at(level)), index.levels)
    diagnostics = [f"types {t.types_id!r}: no file {layer.types[t.types_id].name}"
                   for t in config.types if not layer.types[t.types_id].is_file()]
    return CellLayerDescriptor(
        layer_id=config.layer_id, label=config.label, available=True,
        visible=config.visible, opacity=config.opacity, color=config.color,
        fill_opacity=config.fill_opacity,
        tile_url=f"{base}/{{level}}/{{x}}/{{y}}.bin{suffix}",
        at_url=f"{base}/at{query_suffix}",
        tile_size=int(about["tile"]), levels=index.levels, outline_levels=outline_levels,
        cells=index.count, repaired=int(about.get("repaired") or 0),
        dropped=int(about.get("dropped") or 0), plane=about.get("plane"),
        types=[CellTypesDescriptor(types_id=t.types_id, label=t.label or t.column,
                                   url=f"{base}/types/{t.types_id}.bin{suffix}",
                                   colors=t.colors) for t in config.types],
        color_by=config.color_by,
        embeddings=[CellEmbeddingDescriptor(
            embedding_id=e.embedding_id, label=e.label or e.embedding_id,
            url=f"{base}/embeddings/{e.embedding_id}.bin{suffix}") for e in config.embeddings],
        centres_url=f"{base}/centres.bin{suffix}",
        gene_search_url=f"{base}/genes{query_suffix}" if layer.matrix else "",
        gene_url=f"{base}/gene.bin{suffix}" if layer.matrix else "",
        diagnostics=diagnostics + [
            f"embedding {e.embedding_id!r}: no file {layer.embeddings[e.embedding_id].name}"
            for e in config.embeddings if not layer.embeddings[e.embedding_id].is_file()])


def _transcripts_descriptor(project: AnnotationProject, layer: Any, api_root: str,
                            query_suffix: str) -> TranscriptLayerDescriptor:
    from .transcript_index import ALL_CAP, GENE_CAP, SAMPLING, certainty_choices, open_index

    _assert_runtime_path(project, layer.index_path)
    config = layer.config
    base = f"{api_root}/transcripts/{config.layer_id}"
    try:
        index = open_index(layer.index_path)
    except (OSError, ValueError) as error:
        return TranscriptLayerDescriptor(layer_id=config.layer_id, label=config.label,
                                         available=False, visible=config.visible,
                                         opacity=config.opacity, diagnostics=[str(error)])
    about = index.about
    version = f"v={about.get('transcripts')}-{int(about.get('seconds') or 0)}-s{SAMPLING}"
    suffix = f"{query_suffix}{'&' if query_suffix else '?'}{version}"
    start = []
    missing = []
    for gene in config.genes:
        found = index.find(gene.name)
        if found is None:
            missing.append(gene.name)
            continue
        start.append(TranscriptStartGene(
            gene=TranscriptGene(index=found, name=index.names[found],
                                total=int(index.totals[found])),
            color=gene.color, size=gene.size))
    return TranscriptLayerDescriptor(
        layer_id=config.layer_id, label=config.label, available=True,
        visible=config.visible, opacity=config.opacity,
        tile_url=f"{base}/{{level}}/{{x}}/{{y}}.bin{suffix}",
        search_url=f"{base}/genes{query_suffix}",
        resolve_url=f"{base}/resolve{query_suffix}",
        names_url=f"{base}/names{query_suffix}",
        tile_size=int(about["tile"]), levels=int(about["levels"]),
        transcripts=int(about["transcripts"]), genes_count=int(about["genes"]),
        planes=about.get("planes"), z_range=list(about.get("z") or []),
        gene_cap=GENE_CAP, all_cap=ALL_CAP,
        certainty=[TranscriptCertainty(**c) for c in certainty_choices(about)],
        genes=start,
        diagnostics=[f"no gene {name!r} in this layer" for name in missing])


def _resolve_depth(
    project: AnnotationProject, enabled: bool, depth: DepthRange | None
) -> DepthRange | None:
    if not enabled:
        if depth is not None:
            raise BackendError(
                "depth_not_supported", "This layer has no depth axis.", status_code=422
            )
        return None
    axis = project.config.depth_axis
    if axis is None:
        raise BackendError(
            "depth_not_supported", "This project has no depth axis.", status_code=422
        )
    try:
        return axis.selection(depth)
    except ValueError as error:
        raise BackendError("depth_invalid", str(error), status_code=422) from error


def _request_depth(
    project: AnnotationProject, enabled: bool, request: Request
) -> DepthRange | None:
    start, end = request.query_params.get("depth_start"), request.query_params.get("depth_end")
    try:
        selected = (
            None if start is None and end is None else DepthRange(start=int(start), end=int(end))
        )
    except (TypeError, ValueError) as error:
        raise BackendError(
            "depth_invalid", "Choose a valid slice or range.", status_code=422
        ) from error
    return _resolve_depth(project, enabled, selected)


def _overlay_depth(project: AnnotationProject, overlay: ResolvedOverlay) -> bool:
    """Whether an overlay follows the project's depth axis: a transcript table by its depth
    column; a section's transcript index by its transcripts' planes, when the project has
    an axis (its transcript edges in the planes' units)."""
    return bool(overlay.config.depth_column) or (
        overlay.index_folder is not None and project.config.depth_axis is not None)


def _depth_filters(
    project: AnnotationProject, overlay: ResolvedOverlay, depth: DepthRange | None
) -> tuple:
    """The filters of an overlay's transcripts at a depth: a table's on its depth column; a
    transcript index's ``("z", low, high)``, the planes in the selected slices' edges."""
    if depth is None:
        return ()
    if overlay.index_folder is not None:
        selected = project.config.depth_axis.selection(depth)
        edges = project.config.depth_axis.transcript_edges
        return ("z", float(edges[selected.start]), float(edges[selected.end + 1]))
    return tuple(project.config.depth_axis.filters(overlay.config.depth_column, depth))


def _zrange(filters: tuple) -> tuple[float, float] | None:
    """A transcript index's planes from its depth filters (None: every plane)."""
    return (filters[1], filters[2]) if filters and filters[0] == "z" else None


def _project(catalog: ProjectCatalog, project_id: str) -> AnnotationProject:
    try:
        return catalog.get(project_id)
    except KeyError as error:
        raise BackendError(
            "annotation_project_not_found", f"Unknown project {project_id!r}.", status_code=404
        ) from error


def _categorical_overlay(project: AnnotationProject, overlay_id: str) -> ResolvedOverlay:
    try:
        overlay = project.overlay(overlay_id)
    except KeyError as error:
        raise BackendError(
            "annotation_overlay_not_found", "Unknown overlay.", status_code=404
        ) from error
    _assert_runtime_path(project, overlay.path)
    if not overlay.path.is_file():
        raise BackendError(
            "annotation_overlay_unavailable", "Overlay is unavailable.", status_code=404
        )
    if overlay.config.format not in ("parquet", "transcript_index") \
            or overlay.config.category_column is None:
        raise BackendError(
            "annotation_overlay_categories_unavailable",
            "This overlay does not provide categories.",
            status_code=404,
        )
    return overlay


def _direct_project(descriptor: str, roots: tuple[Path, ...]) -> AnnotationProject:
    if not roots:
        raise BackendError(
            "direct_view_disabled", "Direct spatial views are not configured.", status_code=404
        )
    try:
        return resolve_direct_view(descriptor, roots)
    except DirectViewError as error:
        raise BackendError("direct_view_invalid", str(error), status_code=422) from error


def _group(project: AnnotationProject, group_id: str) -> ResolvedVectorGroup:
    try:
        return project.group(group_id)
    except KeyError as error:
        raise BackendError(
            "annotation_group_not_found", f"Unknown group {group_id!r}.", status_code=404
        ) from error


def _is_cell_nucleus_group(project: AnnotationProject, group: ResolvedVectorGroup) -> bool:
    profile = project.config.annotation_profile
    return (
        profile is not None
        and profile.type == "cell_nucleus"
        and profile.group_id == group.config.group_id
    )


def _diagnostic_descriptors(
    diagnostics: tuple[CellNucleusDiagnostic, ...],
) -> list[AnnotationDiagnostic]:
    return [
        AnnotationDiagnostic(
            code=item.code,
            nucleus_id=item.nucleus_id,
            parent_cell_id=item.parent_cell_id,
            containing_cell_ids=list(item.containing_cell_ids),
        )
        for item in diagnostics
    ]


def _expression(project: AnnotationProject, expression_id: str) -> ResolvedExpression:
    try:
        return project.expression(expression_id)
    except KeyError as error:
        raise BackendError(
            "annotation_expression_not_found", "Unknown expression layer.", status_code=404
        ) from error


def _expected_revision(value: str | None) -> str:
    if value is None:
        raise BackendError(
            "annotation_revision_required", "Annotation writes require If-Match.", status_code=428
        )
    revision = value.strip()
    if revision.startswith("W/") or revision == "*":
        raise BackendError(
            "annotation_revision_invalid",
            "If-Match must contain one strong revision.",
            status_code=400,
        )
    revision = revision.removeprefix('"').removesuffix('"')
    if len(revision) != 64 or any(character not in "0123456789abcdef" for character in revision):
        raise BackendError(
            "annotation_revision_invalid", "If-Match is not a SHA256 revision.", status_code=400
        )
    return revision


def _same_origin(request: Request, origin: str, *, external_origin: str | None) -> bool:
    parsed = urlsplit(origin)
    expected = urlsplit(external_origin or str(request.base_url))
    return (
        parsed.scheme in {"http", "https"}
        and parsed.path in {"", "/"}
        and not parsed.query
        and not parsed.fragment
        and parsed.scheme == expected.scheme
        and parsed.netloc == expected.netloc
    )


def _normalize_external_origin(value: str | None) -> str | None:
    if value is None:
        return None
    parsed = urlsplit(value.rstrip("/"))
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("external_origin must be an http(s) origin without a path")
    return f"{parsed.scheme}://{parsed.netloc}"


_REQUEST: ContextVar[Request | None] = ContextVar("bruegel_request", default=None)


def current_request() -> Request | None:
    """The request being served, for a host's catalog and store (who asks)."""
    return _REQUEST.get()


#: ``guard(request, project_id, action)``: may this request read (``"read"``) or change
#: (``"write"``) this project? ``project_id`` is ``None`` for what belongs to no project
#: (the list of projects, panels, direct views, assets).
Guard = Callable[[Request, "str | None", Literal["read", "write"]], bool]

_PROJECT_PATH = re.compile(r"^/(?:api/v1/)?annotations/([^/]+)(?:/|$)")


def guarded_request(request: Request) -> tuple[str | None, Literal["read", "write"]]:
    """Which project a request is about, and whether it changes anything.

    Writing is what changes files: a group's shapes (``/groups/...``), a panel, a restart.
    The other POSTs (assistance, enrichment, densities, category styles) compute and keep
    nothing, so they are reads.
    """
    path = request.url.path
    root = request.scope.get("root_path", "")
    if root and path.startswith(root):
        path = path[len(root):] or "/"
    match = _PROJECT_PATH.match(path)
    project_id = match.group(1) if match else None
    writes = request.method in _MUTATING_METHODS and (
        "/groups/" in path or path.startswith(("/api/v1/panels", "/api/v1/restart"))
    )
    return project_id, "write" if writes else "read"


def _error_response(error: BackendError) -> JSONResponse:
    payload = ErrorResponse(
        error=ErrorBody(code=error.code, message=str(error), details=error.details)
    )
    return JSONResponse(payload.model_dump(mode="json"), status_code=error.status_code)


def _secure_response(response: Response, frame_ancestors: str = "'none'") -> Response:
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
        f"frame-ancestors {frame_ancestors}",
    )
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    return response


def _etag_matches(request: Request, revision: str) -> bool:
    return request.headers.get("if-none-match") == f'"{revision}"'


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise BackendError(
            "annotation_invalid", f"Cannot read {path}: {error}", status_code=422
        ) from error
    if not isinstance(payload, dict):
        raise BackendError(
            "annotation_invalid", f"GeoJSON must be an object: {path}", status_code=422
        )
    return payload


def _assert_runtime_path(project: AnnotationProject, path: Path) -> None:
    resolved = path.resolve(strict=False)
    roots = (project.root.resolve(), project.output_path.resolve(strict=False))
    root = next((candidate for candidate in roots if resolved.is_relative_to(candidate)), None)
    if root is None:
        raise BackendError(
            "annotation_path_unsafe", "Annotation path escaped its root.", status_code=409
        )
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        if current.is_symlink():
            raise BackendError(
                "annotation_path_unsafe",
                "Annotation paths must not traverse symlinks.",
                status_code=409,
            )


def _initial_revision(project: AnnotationProject, group: ResolvedVectorGroup) -> str | None:
    path = group.generated_initial_path
    if path is None:
        return None
    _assert_runtime_path(project, path)
    return _sha256_file(path) if path.is_file() else None


def _expression_start_genes(
    project: AnnotationProject, expression: ResolvedExpression
) -> tuple[list[ExpressionStartGene], list[str]]:
    """The genes a layer's config starts it with, found by symbol or id whatever the case
    (as a typed list is), and the names that are no gene of it."""
    cache = _load_expression_cache(project, expression)
    by_name: dict[str, ExpressionFeature] = {}
    for feature in cache.features:
        for value in (feature.feature_symbol, feature.feature_id):
            if value:
                by_name.setdefault(value.casefold(), feature)
    found, missing = [], []
    for gene in expression.config.genes:
        if gene.genes:
            members = []
            for name in gene.genes:
                feature = by_name.get(name.strip().casefold())
                if feature is None:
                    missing.append(name)
                elif feature not in members:
                    members.append(feature)
            if not members:
                continue
            low = 0.0 if gene.minimum is None else gene.minimum
            high = (_set_top(cache, tuple(f.feature_index for f in members))
                    if gene.maximum is None else gene.maximum)
            found.append(ExpressionStartGene(
                feature=members[0], color=gene.color.lower(), vmin=low,
                vmax=max(high, low + 1e-6), size=gene.size, visible=gene.visible,
                set=ExpressionStartSet(name=gene.name, features=members)))
            continue
        feature = by_name.get(gene.name.strip().casefold())
        if feature is None:
            missing.append(gene.name)
            continue
        low = feature.default_vmin if gene.minimum is None else gene.minimum
        high = feature.default_vmax if gene.maximum is None else gene.maximum
        found.append(ExpressionStartGene(feature=feature, color=gene.color.lower(),
                                         vmin=low, vmax=max(high, low + 1e-6),
                                         size=gene.size, visible=gene.visible))
    return found, missing


def _set_top(cache: _ExpressionCache, indices: tuple[int, ...]) -> float:
    """A marker set's default top: the 99th percentile of its values where counted."""
    _, values = _channel_values(cache, indices)
    positive = values[np.isfinite(values) & (values > 0)]
    top = float(np.percentile(positive, 99)) if len(positive) else 1.0
    return top if top > 0 else 1.0


def _expression_status(
    project: AnnotationProject, expression: ResolvedExpression
) -> tuple[bool, list[str], ExpressionNormalization | None]:
    try:
        cache = _load_expression_cache(project, expression)
    except BackendError as error:
        return False, [str(error)], None
    parameters = cache.completion["parameters"]
    return (
        True,
        [],
        ExpressionNormalization(layer=parameters["layer"], target_sum=float(parameters["target_sum"]))
        if parameters["normalization"] == "log1p(count / library_size * target_sum)"
        else ExpressionNormalization(method="log1p_count", layer=parameters["layer"]),
    )


_EXPRESSION_CACHES: OrderedDict[tuple[str, str], _ExpressionCache] = OrderedDict()
_EXPRESSION_CACHES_LOCK = threading.Lock()


def _load_expression_cache(
    project: AnnotationProject, expression: ResolvedExpression
) -> _ExpressionCache:
    """An expression cache, read once while its completion stays the same: every tile asks
    for it, and its feature table read from many threads at once crashed pyarrow
    (segmentation fault)."""
    path = expression.cache_path
    _assert_runtime_path(project, path)
    completion_bytes = stores.member(path, ".complete.json")
    if completion_bytes is None:
        raise BackendError(
            "annotation_expression_unavailable",
            f"Expression cache {expression.config.expression_id!r} is missing or incomplete.",
            status_code=404,
        )
    key = (str(path.resolve()), hashlib.sha256(completion_bytes).hexdigest())
    with _EXPRESSION_CACHES_LOCK:
        cache = _EXPRESSION_CACHES.get(key)
        if cache is None:
            cache = _read_expression_cache(expression, path, completion_bytes)
            _EXPRESSION_CACHES[key] = cache
            if len(_EXPRESSION_CACHES) > 16:
                _EXPRESSION_CACHES.popitem(last=False)
        else:
            _EXPRESSION_CACHES.move_to_end(key)
        return cache


def _read_expression_cache(
    expression: ResolvedExpression, path: Path, completion_bytes: bytes
) -> _ExpressionCache:
    try:
        read = read_expression_cache(path, completion_bytes)
    except Exception as error:
        raise BackendError(
            "annotation_expression_invalid",
            f"Expression cache {expression.config.expression_id!r} is invalid: {error}",
            status_code=422,
        ) from error
    features = tuple(
        ExpressionFeature(
            feature_index=index,
            feature_id=read.feature_ids[index],
            feature_symbol=read.feature_symbols[index],
            nonzero_count=int(read.nonzero_counts[index]),
            default_vmax=float(read.positive_q99[index]),
        )
        for index in range(len(read.feature_ids))
    )
    return _ExpressionCache(
        identity=read.identity,
        completion=read.completion,
        coordinates_yx=read.coordinates_yx,
        data=read.data,
        indices=read.indices,
        indptr=read.indptr,
        features=features,
    )


def _load_expression_column(
    cache: _ExpressionCache, feature_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    start = int(cache.indptr[feature_index])
    end = int(cache.indptr[feature_index + 1])
    rows = np.asarray(cache.indices[start:end], dtype=np.int64)
    values = np.asarray(cache.data[start:end], dtype=np.float32)
    coordinates = np.asarray(cache.coordinates_yx[rows], dtype=np.float64)
    positive = np.isfinite(values) & (values > 0)
    values = values[positive]
    coordinates = coordinates[positive]
    ys = coordinates[:, 0] if len(coordinates) else np.empty(0, dtype=np.float64)
    xs = coordinates[:, 1] if len(coordinates) else np.empty(0, dtype=np.float64)
    order = np.argsort(xs, kind="stable")
    xs, ys, values = xs[order], ys[order], values[order]
    high = float(np.quantile(values, 0.99)) if len(values) else 1.0
    if not np.isfinite(high) or high <= 0:
        high = 1.0
    return xs, ys, values, (0.0, high)


def _open_ngff(path: Path):

    try:
        root = stores.open_read(path)
        # NGFF 0.4 (zarr 2) at the top of the attributes, 0.5 (zarr 3) under "ome"
        multiscale = (root.attrs.get("multiscales")
                      or (root.attrs.get("ome") or {}).get("multiscales"))[0]
        axes = [axis["name"] if isinstance(axis, dict) else axis for axis in multiscale["axes"]]
        datasets = multiscale["datasets"]
        arrays = [root[item["path"]] for item in datasets]
    except Exception as error:
        raise BackendError(
            "annotation_raster_invalid", f"Invalid OME-NGFF metadata in {path}.", status_code=422
        ) from error
    expected_dimensions = {("y", "x"): 2, ("c", "y", "x"): 3, ("c", "z", "y", "x"): 4}
    dimensions = expected_dimensions.get(tuple(axes))
    if dimensions is None or not datasets:
        raise BackendError(
            "annotation_raster_invalid",
            "Raster axes must be y, x; c, y, x; or c, z, y, x.",
            status_code=422,
        )
    if any(len(array.shape) != dimensions for array in arrays):
        raise BackendError(
            "annotation_raster_invalid",
            "Raster level dimensions do not match their axes.",
            status_code=422,
        )
    return root, arrays


def _raster_dimensions(path: Path) -> tuple[int, int, list[list[int]]]:
    root, arrays = _open_ngff(path)
    shapes = [
        (
            [1, *[int(value) for value in array.shape]]
            if len(array.shape) == 2
            else [int(array.shape[0]), *[int(value) for value in array.shape[-2:]]]
        )
        for array in arrays
    ]
    original = root.attrs.get("bruegel", {}).get("original_shape_yx")
    if original is None:
        height, width = shapes[0][1:]
    else:
        height, width = (int(value) for value in original)
    return height, width, shapes


def _project_dimensions(project: AnnotationProject) -> tuple[int, int, list[list[int]]]:
    for raster in project.rasters:
        _assert_runtime_path(project, raster.path)
        if stores.available(raster.path):
            return _raster_dimensions(raster.path)
    xmin, ymin, xmax, ymax = project.config.coordinate_extent
    height = max(1, math.ceil(ymax - min(0.0, ymin)))
    width = max(1, math.ceil(xmax - min(0.0, xmin)))
    return height, width, [[1, height, width]]


def _raster_display(raster: Any, channel: list[str] | None) -> list[Any] | None:
    """The channels a fluorescence raster's tile draws: those its address asks for, else the
    ones its config shows (None: an RGB raster)."""
    if not raster.config.channel_display:
        return None
    if not channel:
        return [list(d) for d in raster_channels.shown(
            raster_channels.defaults(raster.path, raster.config.channel_display))]
    try:
        _, _, shapes = _raster_dimensions(raster.path)
        return [list(d) for d in raster_channels.parse(channel, shapes[0][0])]
    except ValueError as error:
        raise BackendError("annotation_raster_channels_invalid", str(error),
                           status_code=422) from error


def _read_raster_tile(
    path: Path,
    channels: list[int] | None,
    *,
    z: int,
    x: int,
    y: int,
    depth: DepthRange | None = None,
    display: list[Any] | None = None,
) -> bytes | None:
    from PIL import Image

    root, arrays = _open_ngff(path)
    max_zoom = len(arrays) - 1
    if not 0 <= z <= max_zoom or x < 0 or y < 0:
        return None
    array = arrays[max_zoom - z]
    channel_count = 1 if len(array.shape) == 2 else int(array.shape[0])
    selected = channels or list(range(min(channel_count, 3)))
    if not selected or max(selected) >= channel_count:
        raise BackendError(
            "annotation_raster_invalid", "Raster channel selection is invalid.", status_code=422
        )
    x0, y0 = x * TILE_SIZE, y * TILE_SIZE
    height, width = array.shape[-2:]
    if x0 >= width or y0 >= height:
        return None
    x1, y1 = min(x0 + TILE_SIZE, width), min(y0 + TILE_SIZE, height)
    if display is not None:  # a fluorescence raster: its channels added up on black
        pixels = raster_channels.read_composite(
            array, [(int(i), tuple(rgb), float(lo), float(hi)) for i, rgb, lo, hi in display],
            slice(y0, y1), slice(x0, x1))
        canvas = np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
        canvas[: pixels.shape[0], : pixels.shape[1]] = pixels
        output = io.BytesIO()
        Image.fromarray(canvas, mode="RGB").save(
            output, format="JPEG", quality=RASTER_JPEG_QUALITY, subsampling=0, optimize=True
        )
        return output.getvalue()
    if len(array.shape) == 4:
        if depth is None or depth.end >= array.shape[1]:
            raise BackendError(
                "depth_invalid", "Image stack does not cover the selected depth.", status_code=422
            )
        pixels = np.zeros((len(selected), y1 - y0, x1 - x0), dtype=np.float64)
        for plane in range(depth.start, depth.end + 1):
            section = np.asarray(array[selected, plane, y0:y1, x0:x1])
            if not np.isfinite(section).all():
                raise BackendError(
                    "annotation_raster_invalid",
                    "Image stack contains non-finite intensities.",
                    status_code=422,
                )
            pixels += section
        pixels /= depth.end - depth.start + 1
        limits = root.attrs.get("bruegel", {}).get("display_range")
        if (
            not limits
            or len(limits) != 2
            or not all(math.isfinite(v) for v in limits)
            or limits[1] <= limits[0]
        ):
            raise BackendError(
                "annotation_raster_invalid",
                "Depth stacks require a common display intensity range.",
                status_code=422,
            )
        pixels = np.round(
            255 * np.clip((pixels - limits[0]) / (limits[1] - limits[0]), 0, 1)
        ).astype(np.uint8)
    else:
        pixels = (
            np.asarray(array[y0:y1, x0:x1])[None, :, :]
            if len(array.shape) == 2
            else np.asarray(array[selected, y0:y1, x0:x1])
        )
    pixels = _as_rgb_uint8(pixels)
    canvas = np.full((TILE_SIZE, TILE_SIZE, 3), 255, dtype=np.uint8)
    canvas[: pixels.shape[0], : pixels.shape[1]] = pixels
    output = io.BytesIO()
    Image.fromarray(canvas, mode="RGB").save(
        output, format="JPEG", quality=RASTER_JPEG_QUALITY, subsampling=0, optimize=True
    )
    return output.getvalue()


def _as_rgb_uint8(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.dtype != np.uint8:
        finite = values[np.isfinite(values)]
        if not len(finite):
            values = np.zeros(values.shape, dtype=np.uint8)
        else:
            low, high = np.quantile(finite, [0.01, 0.99])
            high = high if high > low else low + 1
            values = (np.clip((values - low) / (high - low), 0, 1) * 255).astype(np.uint8)
    if values.shape[0] == 1:
        values = np.repeat(values, 3, axis=0)
    elif values.shape[0] == 2:
        values = np.concatenate([values, values[:1]], axis=0)
    return np.moveaxis(values[:3], 0, -1)


def _annotation_region_geometry(region: AnnotationRegion) -> BaseGeometry:
    if region.geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        raise BackendError(
            "annotation_enrichment_geometry_invalid",
            f"Annotation {region.annotation_id!r} must have polygon geometry.",
            status_code=422,
        )
    try:
        geometry = shape(region.geometry)
    except (AttributeError, ShapelyError, TypeError, ValueError) as error:
        raise BackendError(
            "annotation_enrichment_geometry_invalid",
            f"Annotation {region.annotation_id!r} has invalid geometry.",
            status_code=422,
        ) from error
    if (
        not isinstance(geometry, (Polygon, MultiPolygon))
        or geometry.is_empty
        or not geometry.is_valid
        or geometry.area <= 0
        or not all(math.isfinite(value) for value in geometry.bounds)
    ):
        raise BackendError(
            "annotation_enrichment_geometry_invalid",
            f"Annotation {region.annotation_id!r} must have valid polygon geometry.",
            status_code=422,
        )
    return geometry


def _index_of(overlay: ResolvedOverlay) -> Any:
    """A transcript index overlay's index (opened once, kept)."""
    from .transcript_index import open_index

    assert overlay.index_folder is not None
    try:
        return open_index(overlay.index_folder)
    except (OSError, ValueError) as error:
        raise BackendError("annotation_overlay_unavailable",
                           f"The transcripts cannot be read: {error}", status_code=404) from error


def _index_tile(
    project: AnnotationProject, overlay: ResolvedOverlay, z: int, x: int, y: int,
    genes: tuple[str, ...] | None, zrange: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A map tile's transcripts of a transcript index overlay (of ``genes``, None: all), as
    puncta are read: zoomed out a share of each gene (of all, every n-th), at full resolution
    and closer every one. x, y, plane, gene name; sorted by x, as the tile drawings want."""
    index = _index_of(overlay)
    wanted = None if genes is None else [g for g in (index.find(n) for n in genes)
                                         if g is not None]
    level = len(_project_dimensions(project)[2]) - 1 - z
    empty = np.empty(0)
    if wanted == [] or level >= index.levels or x < 0 or y < 0:
        return empty, empty, empty, np.empty(0, dtype=object)
    score = overlay.config.certainty
    if level >= 0:
        points = index.tile(level, x, y, wanted, zrange, score)
    else:  # closer than full resolution: a part of a tile
        side = TILE_SIZE / 2 ** -level
        points = index.within((x * side, y * side, (x + 1) * side, (y + 1) * side), zrange,
                              score)
        if wanted is not None:
            keep = np.isin(points.gene, wanted)
            points = replace(points, x=points.x[keep], y=points.y[keep], z=points.z[keep],
                             gene=points.gene[keep])
    order = np.argsort(points.x, kind="stable")
    return (points.x[order].astype(np.float64), points.y[order].astype(np.float64),
            points.z[order].astype(np.float64), index.name_array()[points.gene[order]])


def _enrichment_bounds(mode: str, target: BaseGeometry, references: list[BaseGeometry]
                       ) -> tuple[float, float, float, float]:
    """Where a region's enrichment reads a section's transcripts: for the whole field, the
    square of ``ENRICHMENT_FIELD`` pixels around it (a manual field's size); else around it
    and its references."""
    if mode != "field":
        return union_all([target, *references]).bounds
    x0, y0, x1, y1 = target.bounds
    half = max(ENRICHMENT_FIELD / 2, (x1 - x0) / 2, (y1 - y0) / 2)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - half, cy - half, cx + half, cy + half


def _index_point_tile(project: AnnotationProject, overlay: ResolvedOverlay, z: int, x: int,
                      y: int, request: Request,
                      zrange: tuple[float, float] | None = None) -> Response:
    """A map tile of a section's transcripts (a transcript index overlay): every one a dot
    coloured by its plane (sampled zoomed out, as puncta are)."""
    index = _index_of(overlay)
    etag = _asset_etag(overlay.path, {
        "renderer": f"index-point-overlay-v{_OVERLAY_RENDERER_VERSION}",
        "certainty": overlay.config.certainty, "zrange": zrange, "tile": [z, x, y]})
    if _etag_matches(request, etag):
        return Response(status_code=304, headers={"ETag": f'"{etag}"'})
    xs, ys, zs, _ = _index_tile(project, overlay, z, x, y, None, zrange)
    low, high = (index.about.get("z") or [0.0, 1.0])[:2]
    tile = _render_overlay_tile(xs, ys, zs, (float(low), float(max(high, low + 1e-6))),
                                dimensions=_project_dimensions(project), z=z, x=x, y=y,
                                lattice=False)
    if tile is None:
        raise BackendError("annotation_tile_not_found", "Unknown tile.", status_code=404)
    return Response(tile, media_type="image/png",
                    headers={"ETag": f'"{etag}"', "Cache-Control": "public, max-age=3600"})


def _index_region(overlay: ResolvedOverlay, bounds: tuple[float, float, float, float],
                  zrange: tuple[float, float] | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every transcript of a transcript index overlay in a rectangle of project pixels (at
    its certainty): x, y and gene name, as a table overlay's transcripts are given."""
    index = _index_of(overlay)
    points = index.within(bounds, zrange, overlay.config.certainty)
    return (points.x.astype(np.float64), points.y.astype(np.float64),
            index.name_array()[points.gene])


def _load_transcript_overlay(
    overlay: ResolvedOverlay,
    filters: tuple = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    config = overlay.config
    assert config.coordinate_columns_yx is not None and config.category_column is not None
    y_column, x_column = config.coordinate_columns_yx
    table = pq.read_table(
        overlay.path,
        columns=[y_column, x_column, config.category_column],
        filters=list(filters) or None,
    )
    ys = np.asarray(table[y_column].to_numpy(zero_copy_only=False), dtype=np.float64)
    xs = np.asarray(table[x_column].to_numpy(zero_copy_only=False), dtype=np.float64)
    category_values = table[config.category_column].combine_chunks()
    if pa.types.is_binary(category_values.type) or pa.types.is_large_binary(category_values.type):
        category_values = pc.cast(category_values, pa.string())
    elif not (
        pa.types.is_string(category_values.type) or pa.types.is_large_string(category_values.type)
    ):
        raise BackendError(
            "annotation_overlay_invalid",
            "Transcript feature names must be strings or UTF-8 bytes.",
            status_code=422,
        )
    values = np.asarray(category_values.to_numpy(zero_copy_only=False), dtype=object)
    if config.coordinate_transform_xy is not None:
        x_scale, y_scale, x_offset, y_offset = config.coordinate_transform_xy
        xs = xs * x_scale + x_offset
        ys = ys * y_scale + y_offset
    non_null = np.fromiter((value is not None for value in values), dtype=bool, count=len(values))
    finite_rows = np.isfinite(xs) & np.isfinite(ys) & non_null
    return xs[finite_rows], ys[finite_rows], values[finite_rows]


def _enrichment_references(payload: TranscriptEnrichmentRequest) -> list[BaseGeometry]:
    """The shapes a region's transcripts are compared with: none for the whole field (all
    the others), one annotation, or the annotated cells."""
    if payload.reference_mode == "field":
        if payload.references:
            raise BackendError(
                "annotation_enrichment_reference_invalid",
                "Whole-field comparison does not accept reference annotations.",
                status_code=422,
            )
        return []
    expected = 1 if payload.reference_mode == "annotation" else None
    if not payload.references or (expected is not None and len(payload.references) != expected):
        raise BackendError(
            "annotation_enrichment_reference_invalid",
            "Choose reference annotations for this comparison.",
            status_code=422,
        )
    return [_annotation_region_geometry(item) for item in payload.references]


def _transcript_enrichment_response(
    overlay_id: str,
    payload: TranscriptEnrichmentRequest,
    values: np.ndarray,
    target_mask: np.ndarray,
    reference_mask: np.ndarray,
) -> TranscriptEnrichmentResponse:
    from scipy.stats import fisher_exact

    target_total = int(np.count_nonzero(target_mask))
    reference_total = int(np.count_nonzero(reference_mask))
    if target_total == 0 or reference_total == 0:
        missing = "target" if target_total == 0 else "reference"
        raise BackendError(
            "annotation_enrichment_empty_region",
            f"The {missing} region contains no transcript molecules.",
            status_code=422,
        )
    features, inverse = np.unique(
        values[target_mask | reference_mask].astype(str), return_inverse=True
    )
    selected_target = target_mask[target_mask | reference_mask]
    target_counts = np.bincount(inverse[selected_target], minlength=len(features))
    reference_counts = np.bincount(inverse[~selected_target], minlength=len(features))
    # Each test depends only on its count pair, and most features share a few small pairs.
    pairs, pair_index = np.unique(
        np.stack([target_counts, reference_counts], axis=1), axis=0, return_inverse=True
    )
    pair_p_values = np.asarray(
        [
            fisher_exact(
                [
                    [int(target_count), target_total - int(target_count)],
                    [int(reference_count), reference_total - int(reference_count)],
                ],
                alternative="two-sided",
            ).pvalue
            for target_count, reference_count in pairs
        ],
        dtype=np.float64,
    )
    p_values = pair_p_values[np.asarray(pair_index).reshape(-1)]
    order = np.argsort(p_values, kind="stable")
    adjusted = np.empty_like(p_values)
    ranked = p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    adjusted[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    rows = [
        TranscriptEnrichmentFeature(
            feature=str(feature),
            target_count=int(target_count),
            reference_count=int(reference_count),
            target_fraction=float(target_count / target_total),
            reference_fraction=float(reference_count / reference_total),
            log2_enrichment=float(
                math.log2(
                    ((target_count + 0.5) / (target_total + 1))
                    / ((reference_count + 0.5) / (reference_total + 1))
                )
            ),
            p_value=float(p_value),
            adjusted_p_value=float(adjusted_p_value),
        )
        for feature, target_count, reference_count, p_value, adjusted_p_value in zip(
            features,
            target_counts,
            reference_counts,
            p_values,
            adjusted,
            strict=True,
        )
    ]
    rows.sort(
        key=lambda item: (
            item.adjusted_p_value,
            item.p_value,
            -abs(item.log2_enrichment),
            item.feature.casefold(),
        )
    )
    return TranscriptEnrichmentResponse(
        overlay_id=overlay_id,
        target_annotation_id=payload.target.annotation_id,
        reference_mode=payload.reference_mode,
        reference_annotation_ids=[item.annotation_id for item in payload.references],
        target_total=target_total,
        reference_total=reference_total,
        tested_feature_count=len(rows),
        features=rows[: payload.limit],
        warning=(
            "Exploratory molecule-level transcript enrichment; molecules and spatial regions are "
            "not independent biological replicates. Polygon-boundary points are included, overlap "
            "is assigned to the target, and log2 enrichment uses a 0.5 molecule pseudocount."
        ),
    )


def _load_overlay(
    overlay: ResolvedOverlay,
    filters: tuple = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    try:
        return overlay_values(overlay, filters)
    except ValueError as error:
        raise BackendError("annotation_overlay_invalid", str(error), status_code=422) from error


def _load_overlay_category_index(overlay: ResolvedOverlay) -> tuple[OverlayCategory, ...]:
    if overlay.index_folder is not None:
        index = _index_of(overlay)
        return tuple(sorted(
            (OverlayCategory(name=name, count=int(total))
             for name, total in zip(index.names, index.totals, strict=True) if total),
            key=lambda item: (-item.count, item.name.casefold())))
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    category_column = overlay.config.category_column
    assert category_column is not None
    values = pq.read_table(overlay.path, columns=[category_column])[
        category_column
    ].combine_chunks()
    if pa.types.is_binary(values.type) or pa.types.is_large_binary(values.type):
        values = pc.cast(values, pa.string())
    elif not (pa.types.is_string(values.type) or pa.types.is_large_string(values.type)):
        raise BackendError(
            "annotation_overlay_invalid",
            "Overlay categories must be strings or UTF-8 bytes.",
            status_code=422,
        )
    counts = pc.value_counts(values)
    categories = [
        OverlayCategory(name=str(item["values"]), count=int(item["counts"]))
        for item in counts.to_pylist()
        if item["values"] is not None
    ]
    categories.sort(key=lambda item: (-item.count, item.name.casefold()))
    return tuple(categories)


def _load_categorical_overlay(
    overlay: ResolvedOverlay,
    categories: tuple[str, ...],
    filters: tuple = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not categories:
        empty = np.asarray([], dtype=np.float64)
        return empty, empty.copy(), np.asarray([], dtype=object)
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    config = overlay.config
    assert config.coordinate_columns_yx is not None and config.category_column is not None
    y_column, x_column = config.coordinate_columns_yx
    category_type = pq.read_schema(overlay.path).field(config.category_column).type
    if pa.types.is_binary(category_type) or pa.types.is_large_binary(category_type):
        filter_categories: list[str | bytes] = [category.encode("utf-8") for category in categories]
    elif pa.types.is_string(category_type) or pa.types.is_large_string(category_type):
        filter_categories = list(categories)
    else:
        raise BackendError(
            "annotation_overlay_invalid",
            "Overlay categories must be strings or UTF-8 bytes.",
            status_code=422,
        )
    table = pq.read_table(
        overlay.path,
        columns=[y_column, x_column, config.category_column],
        filters=[(config.category_column, "in", filter_categories), *filters],
    )
    ys = np.asarray(table[y_column].to_numpy(zero_copy_only=False), dtype=np.float64)
    xs = np.asarray(table[x_column].to_numpy(zero_copy_only=False), dtype=np.float64)
    category_values = table[config.category_column].combine_chunks()
    if pa.types.is_binary(category_values.type) or pa.types.is_large_binary(category_values.type):
        category_values = pc.cast(category_values, pa.string())
    values = np.asarray(category_values.to_numpy(zero_copy_only=False), dtype=object)
    if config.coordinate_transform_xy is not None:
        x_scale, y_scale, x_offset, y_offset = config.coordinate_transform_xy
        xs = xs * x_scale + x_offset
        ys = ys * y_scale + y_offset
    if xs.shape != ys.shape or xs.shape != values.shape or xs.ndim != 1:
        raise BackendError(
            "annotation_overlay_invalid",
            "Overlay coordinate and category lengths differ.",
            status_code=422,
        )
    finite_rows = np.isfinite(xs) & np.isfinite(ys)
    xs, ys, values = xs[finite_rows], ys[finite_rows], values[finite_rows]
    order = np.argsort(xs, kind="stable")
    return xs[order], ys[order], values[order]


# The fallback gene selection and the (zone, selection) pairs that replace it inside zones.
_CategoryStyle = tuple[
    tuple[tuple[str, str, float], ...],
    tuple[tuple[str, tuple[tuple[str, str, float], ...]], ...],
]


def _category_selection(
    genes: list[str], colors: list[str], sizes: list[float]
) -> tuple[tuple[str, str, float], ...]:
    if not genes or len(genes) != len(colors) or len(genes) != len(sizes):
        raise BackendError(
            "annotation_overlay_selection_invalid",
            "Provide one color and dot size for each selected gene.",
            status_code=422,
        )
    if len(genes) > _MAX_SELECTED_CATEGORIES or len(set(genes)) != len(genes):
        raise BackendError(
            "annotation_overlay_selection_invalid",
            f"Select between 1 and {_MAX_SELECTED_CATEGORIES} distinct genes.",
            status_code=422,
        )
    if (
        any(not gene or len(gene) > 256 for gene in genes)
        or any(_HEX_COLOR.fullmatch(color) is None for color in colors)
        or any(not math.isfinite(size) or not 1 <= size <= 10 for size in sizes)
    ):
        raise BackendError(
            "annotation_overlay_selection_invalid",
            "Gene names, colors, or dot sizes are invalid.",
            status_code=422,
        )
    return tuple(zip(genes, (color.lower() for color in colors), sizes, strict=True))


def _render_overlay_tile(*args: Any, **kwargs: Any) -> bytes | None:
    """``_overlay_tile_image`` as a PNG."""
    canvas = _overlay_tile_image(*args, **kwargs)
    if canvas is None:
        return None
    output = io.BytesIO()
    canvas.save(output, format="PNG", optimize=True)
    return output.getvalue()


def _overlay_tile_image(
    xs: np.ndarray,
    ys: np.ndarray,
    values: np.ndarray,
    value_range: tuple[float, float],
    *,
    dimensions: tuple[int, int, list[list[int]]],
    z: int,
    x: int,
    y: int,
    zero_transparent: bool = False,
    lattice: tuple[float, float] | None | bool = True,
    colors: np.ndarray | None = None,
    floor: float | None = None,
    sites: Any = None,
) -> Any:
    """A tile of points (``drawing.draw_points``): bins of a grid (Visium HD) as squares of
    the bin's size, turned as the grid is (``lattice``: (side in image pixels, angle in
    radians); True: found from the points themselves; None/False: dots), at every zoom;
    other points (transcripts) as dots, only close up; ``sites``: all the points of a layer on
    no grid, which close up are drawn as their Voronoi cells. ``colors``: an RGBA per point;
    else magma over ``value_range``."""
    from PIL import Image

    height, width, shapes = dimensions
    max_zoom = len(shapes) - 1
    if not 0 <= z <= max_zoom + _POINT_OVERZOOM_LEVELS or x < 0 or y < 0:
        return None
    scale = 2 ** (max_zoom - z)
    if x * TILE_SIZE * scale >= width or y * TILE_SIZE * scale >= height:
        return None
    if lattice is True:
        lattice = _lattice(xs, ys)
    if not (lattice or z >= max(0, max_zoom - 5)):
        return Image.new("RGBA", (TILE_SIZE, TILE_SIZE), (0, 0, 0, 0))
    # a table's bin at or below the minimum its config says is not drawn (bruegel.view too)
    keep = values > 0 if zero_transparent else np.ones(len(xs), bool)
    if floor is not None:
        keep &= values > floor
    rgba = (values_rgba(values, value_range) if colors is None
            else np.asarray(colors, dtype=np.uint8))
    region = (x * TILE_SIZE * scale, y * TILE_SIZE * scale,
              (x + 1) * TILE_SIZE * scale, (y + 1) * TILE_SIZE * scale)
    return draw_points(xs[keep], ys[keep], rgba[keep], region=region,
                       size=(TILE_SIZE, TILE_SIZE), grid=lattice or None,
                       dot_radius=max(1.0, 4.0 / scale), sites=sites)


def _expression_outline(project: AnnotationProject, expression: ResolvedExpression):
    """The slide's capture area, image pixels (x, y): as the cache was told it (Visium HD's
    positions list every bin of the area), else around the bins it holds, along the grid."""
    try:
        cache = _load_expression_cache(project, expression)
    except BackendError:
        return None
    area = cache.completion.get("capture_area_xy")
    if isinstance(area, list) and len(area) == 4:
        return [[float(x), float(y)] for x, y in area]
    lattice = _expression_lattice(cache)
    if not lattice:
        return None
    side, angle = lattice
    coordinates = np.asarray(cache.coordinates_yx[:], dtype=np.float64)
    if not len(coordinates):
        return None
    xy = coordinates[:, ::-1]
    cos, sin = math.cos(angle), math.sin(angle)
    # along the grid: turned back, the bins' box, turned again
    u = xy[:, 0] * cos + xy[:, 1] * sin
    v = -xy[:, 0] * sin + xy[:, 1] * cos
    half = side / 2
    box = [(u.min() - half, v.min() - half), (u.max() + half, v.min() - half),
           (u.max() + half, v.max() + half), (u.min() - half, v.max() + half)]
    return [[float(a * cos - b * sin), float(a * sin + b * cos)] for a, b in box]


def _hex_rgb(value: str) -> tuple[int, int, int]:
    value = value.strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", value):
        raise BackendError("annotation_color_invalid", f"{value!r} is no colour (rrggbb).",
                           status_code=422)
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


_MAX_SET_GENES = 500


def _feature_indices(cache: _ExpressionCache, spec: str) -> tuple[int, ...]:
    """A gene's index, or a marker set's indices joined by "+"."""
    try:
        indices = tuple(int(part) for part in spec.split("+"))
    except ValueError as error:
        raise BackendError("annotation_expression_genes_invalid",
                           f"{spec!r}: a feature index, or indices joined by '+'",
                           status_code=422) from error
    if not 1 <= len(indices) <= _MAX_SET_GENES or len(set(indices)) != len(indices):
        raise BackendError("annotation_expression_genes_invalid",
                           f"A marker set holds 1 to {_MAX_SET_GENES} different genes.",
                           status_code=422)
    if any(not 0 <= index < len(cache.features) for index in indices):
        raise BackendError("annotation_expression_feature_not_found",
                           "Unknown expression feature index.", status_code=404)
    return indices


def _render_categorical_overlay_tile(
    xs: np.ndarray,
    ys: np.ndarray,
    values: np.ndarray,
    *,
    styles: list[dict[str, tuple[str, float]]],
    slots: np.ndarray | None,
    effect: Literal["dot", "ring"],
    ring_radius: float,
    dimensions: tuple[int, int, list[list[int]]],
    z: int,
    x: int,
    y: int,
) -> bytes | None:
    """Draw each point in its style's colour and size; `slots` picks a style per point (else 0).

    A gene absent from a point's style is not drawn there.
    """
    from PIL import Image, ImageColor, ImageDraw

    height, width, shapes = dimensions
    max_zoom = len(shapes) - 1
    if not 0 <= z <= max_zoom + _POINT_OVERZOOM_LEVELS or x < 0 or y < 0:
        return None
    scale = 2 ** (max_zoom - z)
    if x * TILE_SIZE * scale >= width or y * TILE_SIZE * scale >= height:
        return None
    canvas = Image.new("RGBA", (TILE_SIZE, TILE_SIZE), (0, 0, 0, 0))
    sizes = [size for style in styles for _, size in style.values()]
    if z >= max(0, max_zoom - 5) and sizes:
        xmin, xmax = x * TILE_SIZE * scale, (x + 1) * TILE_SIZE * scale
        ymin, ymax = y * TILE_SIZE * scale, (y + 1) * TILE_SIZE * scale
        effect_margin = ring_radius * scale if effect == "ring" else 0
        margin = max(max(sizes) + effect_margin, 0.5 * scale)
        left, right = np.searchsorted(xs, [xmin - margin, xmax + margin])
        selected = (
            np.flatnonzero((ys[left:right] >= ymin - margin) & (ys[left:right] < ymax + margin))
            + left
        )
        draw = ImageDraw.Draw(canvas, "RGBA")
        rgb_styles = [
            {name: (ImageColor.getrgb(color), size) for name, (color, size) in style.items()}
            for style in styles
        ]
        for index in selected:
            entry = rgb_styles[int(slots[index]) if slots is not None else 0].get(
                str(values[index])
            )
            if entry is None:
                continue
            color, size = entry
            px = (float(xs[index]) - xmin) / scale
            py = (float(ys[index]) - ymin) / scale
            radius = max(0.5, size / scale)
            bounds = (px - radius, py - radius, px + radius, py + radius)
            if effect == "ring":
                radius += ring_radius
                bounds = (px - radius, py - radius, px + radius, py + radius)
                draw.ellipse(bounds, outline=(*color, 230), width=2)
            else:
                draw.ellipse(bounds, fill=(*color, 210))
    output = io.BytesIO()
    canvas.save(output, format="PNG", optimize=True)
    return output.getvalue()


def _overlay_selectors(overlay: ResolvedOverlay) -> dict[str, Any]:
    config = overlay.config
    return {
        "format": config.format,
        "coordinate_columns_yx": config.coordinate_columns_yx,
        "coordinates_key": config.coordinates_key,
        "value_column": config.value_column,
        "category_column": config.category_column,
        "depth_column": config.depth_column,
        "values_key": config.values_key,
        "coordinate_transform_xy": config.coordinate_transform_xy,
    }


def _overlay_cache_key(overlay: ResolvedOverlay) -> tuple[Any, ...]:
    stat = overlay.path.stat()
    config = overlay.config
    return (
        str(overlay.path),
        stat.st_mtime_ns,
        stat.st_size,
        config.format,
        tuple(config.coordinate_columns_yx or ()),
        config.coordinates_key,
        config.value_column,
        config.category_column,
        config.depth_column,
        config.values_key,
        config.minimum,
        config.maximum,
        tuple(config.coordinate_transform_xy or ()),
    )


def _asset_etag(path: Path, rendering: dict[str, Any]) -> str:
    stat = path.stat()
    metadata = []
    if path.is_dir():
        markers = [path / ".zattrs", path / ".zgroup", *sorted(path.glob("*/.zarray"))]
        for marker in markers:
            if marker.is_file():
                marker_stat = marker.stat()
                metadata.append(
                    {
                        "path": str(marker.relative_to(path)),
                        "mtime_ns": marker_stat.st_mtime_ns,
                        "size": marker_stat.st_size,
                    }
                )
    return _identity_etag(
        {
            "path": str(path),
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
            "metadata": metadata,
            "rendering": rendering,
        }
    )


def _identity_etag(identity: dict[str, Any]) -> str:
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frontend_html(project_id: str, csrf_token: str, proxy_prefix: str = "") -> str:
    asset_root = files("bruegel.web").joinpath("assets")
    for name in ("index.html", "workbench.html"):
        resource = asset_root.joinpath(name)
        if resource.is_file():
            html = (
                resource.read_text(encoding="utf-8")
                .replace("__PROJECT_ID__", project_id)
                .replace("__SOURCE_ID__", project_id)
                .replace("__CSRF_TOKEN__", csrf_token)
                .replace("__BASE_PATH__", proxy_prefix)
            )
            if proxy_prefix:
                html = html.replace('"/assets/', f'"{proxy_prefix}/assets/')
            return html
    return """<!doctype html><html><head><meta charset="utf-8"><title>Bruegel</title></head>
<body><main><h1>Bruegel annotations</h1><p>The packaged frontend has not been built.</p></main></body></html>"""


__all__ = [
    "MAX_REQUEST_BYTES",
    "FilesystemGroupStore",
    "Guard",
    "current_request",
    "guarded_request",
    "canonical_revision",
    "create_annotation_app",
]
