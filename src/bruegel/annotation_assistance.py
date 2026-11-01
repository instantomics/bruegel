from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import secrets
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from shapely import intersects_xy
from shapely.errors import ShapelyError
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from ._shared_files import open_shared
from .depth import DepthRange

ALGORITHM_ID = "bruegel-marker-evidence-v1"
DEFAULT_MINIMUM_CELL_TRANSCRIPTS = 20
DEFAULT_MINIMUM_POSITIVE_GENES = 1
DEFAULT_AMBIGUITY_MARGIN = 0.25
NUCLEUS_CELL_OVERLAP = 0.8
MAX_PANELS = 100
MAX_ENTRIES_PER_PANEL = 200
MAX_MARKERS_PER_POLARITY = 500
MAX_ANNOTATIONS = 10_000
MAX_TRANSCRIPTS = 5_000_000
MAX_SPATIAL_CANDIDATES = 20_000_000
MAX_CELL_TYPE_EVALUATIONS = 100_000
MAX_MARKER_EVIDENCE_VALUES = 2_000_000
_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class MarkerPanelEntry(_StrictModel):
    cell_type: str = Field(min_length=1, max_length=200)
    positive_genes: list[str] = Field(default_factory=list, max_length=MAX_MARKERS_PER_POLARITY)
    negative_genes: list[str] = Field(default_factory=list, max_length=MAX_MARKERS_PER_POLARITY)

    @field_validator("cell_type")
    @classmethod
    def validate_cell_type(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("cell_type cannot start or end with whitespace")
        return value

    @field_validator("positive_genes", "negative_genes")
    @classmethod
    def validate_genes(cls, value: list[str]) -> list[str]:
        if any(not gene or gene != gene.strip() or len(gene) > 256 for gene in value):
            raise ValueError("marker genes must be 1-256 characters without outer whitespace")
        if len(value) != len(set(value)):
            raise ValueError("marker genes must be unique within each polarity")
        return value

    @model_validator(mode="after")
    def validate_polarities(self) -> MarkerPanelEntry:
        overlap = set(self.positive_genes).intersection(self.negative_genes)
        if overlap:
            raise ValueError(
                f"markers cannot be both positive and negative for one cell type: {sorted(overlap)}"
            )
        return self


class MarkerPanel(_StrictModel):
    id: str = Field(pattern=_ID_PATTERN)
    name: str = Field(min_length=1, max_length=120)
    entries: list[MarkerPanelEntry] = Field(default_factory=list, max_length=MAX_ENTRIES_PER_PANEL)
    minimum_cell_transcripts: int = Field(
        default=DEFAULT_MINIMUM_CELL_TRANSCRIPTS, ge=0, le=1_000_000
    )
    minimum_positive_genes: int = Field(
        default=DEFAULT_MINIMUM_POSITIVE_GENES, ge=1, le=MAX_MARKERS_PER_POLARITY
    )
    ambiguity_margin: float = Field(default=DEFAULT_AMBIGUITY_MARGIN, ge=0, le=100)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("panel names cannot start or end with whitespace")
        return value

    @model_validator(mode="after")
    def validate_entries(self) -> MarkerPanel:
        cell_types = [entry.cell_type for entry in self.entries]
        if len(cell_types) != len(set(cell_types)):
            raise ValueError("a marker panel may contain only one entry per cell type")
        marker_count = sum(
            len(entry.positive_genes) + len(entry.negative_genes) for entry in self.entries
        )
        if marker_count > 10_000:
            raise ValueError("a marker panel may contain at most 10000 marker assignments")
        return self


class MarkerPanelLibraryUpdate(_StrictModel):
    schema_version: Literal[1] = 1
    panels: list[MarkerPanel] = Field(default_factory=list, max_length=MAX_PANELS)
    assignments: dict[str, str] = Field(default_factory=dict, max_length=10_000)

    @model_validator(mode="after")
    def validate_panels(self) -> MarkerPanelLibraryUpdate:
        identifiers = [panel.id for panel in self.panels]
        names = [panel.name.casefold() for panel in self.panels]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("marker panel IDs must be unique")
        if len(names) != len(set(names)):
            raise ValueError("marker panel names must be unique")
        return self


class MarkerPanelLibrary(MarkerPanelLibraryUpdate):
    revision: str
    csrf_token: str


class AnnotationAssistanceRequest(_StrictModel):
    depth: DepthRange | None = None
    group_id: str = Field(min_length=1, max_length=200)
    geojson: dict[str, Any]
    document_version: int = Field(default=0, ge=0)
    panel_id: str | None = Field(default=None, pattern=_ID_PATTERN)
    overlay_id: str | None = Field(default=None, min_length=1, max_length=200)
    current_view_panel: MarkerPanel | None = None

    @model_validator(mode="after")
    def validate_panel_selection(self) -> AnnotationAssistanceRequest:
        if self.current_view_panel is not None and self.panel_id is not None:
            raise ValueError("Choose current-view markers or a saved panel, not both")
        return self


class AutomaticFlag(_StrictModel):
    code: Literal[
        "invalid_geometry",
        "empty_geometry",
        "missing_cell_type",
        "multiple_containing_cells",
        "low_signal",
        "insufficient_marker_coverage",
        "ambiguous_marker_evidence",
        "assigned_type_mismatch",
    ]
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class GeneEvidence(_StrictModel):
    gene: str
    count: int
    log_normalized: float


class PolarityEvidence(_StrictModel):
    configured_markers: list[str]
    dataset_observed_markers: list[str]
    detected_in_cell: list[GeneEvidence]
    not_detected_in_cell: list[str]
    not_observed_in_dataset: list[str]
    mean_log_normalized: float | None


class CellTypeEvidence(_StrictModel):
    cell_type: str
    eligible: bool
    ineligibility_reason: str | None
    score: float | None
    positive: PolarityEvidence
    negative: PolarityEvidence


class RankedSuggestion(_StrictModel):
    cell_type: str
    score: float
    detected_positive_genes: int


class CellAssistanceResult(_StrictModel):
    annotation_id: str
    current_cell_type: str | None
    current_candidates: list[str]
    transcript_count: int | None
    flags: list[AutomaticFlag]
    suggestion_state: Literal[
        "suggested", "ambiguous", "insufficient_evidence", "no_panel", "invalid_geometry"
    ]
    best_supported_type: str | None
    score_gap: float | None
    suggestions: list[RankedSuggestion]
    marker_evidence: list[CellTypeEvidence]


class AssistanceCounts(_StrictModel):
    feature_count: int
    cell_count: int
    valid_cell_count: int
    transcript_count: int
    observed_gene_count: int


class AssistanceProvenance(_StrictModel):
    depth: DepthRange | None = None
    algorithm_id: Literal["bruegel-marker-evidence-v1"] = ALGORITHM_ID
    panel_id: str | None
    panel_name: str | None
    panel_revision: str
    panel_source: Literal["request", "project_assignment", "none", "current_view"]
    overlay_id: str | None
    score_definition: str = (
        "mean(log1p(10000 * gene_count / total_cell_transcripts)) over positive markers "
        "observed at least once in the supplied transcript dataset minus the corresponding "
        "mean over dataset-observed negative markers"
    )


class AnnotationAssistanceResponse(_StrictModel):
    project_id: str
    group_id: str
    document_version: int
    annotation_revision: str
    panel_revision: str
    supported_cell_types: list[str]
    unsupported_panel_cell_types: list[str]
    counts: AssistanceCounts
    provenance: AssistanceProvenance
    resource_limits: dict[str, int]
    results: list[CellAssistanceResult]


class AnnotationAssistanceError(Exception):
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


def marker_panels_path() -> Path:
    override = os.environ.get("BRUEGEL_MARKER_PANELS_PATH")
    if override:
        return Path(override).expanduser().resolve()
    config_home = os.environ.get("XDG_CONFIG_HOME")
    root = Path(config_home).expanduser() if config_home else Path.home() / ".config"
    return (root / "bruegel/marker_panels.json").resolve()


class MarkerPanelStore:
    """Locked, optimistic persistence for the shared marker-panel library."""

    def __init__(self, path: Path, project_ids: Callable[[], Iterable[str]]) -> None:
        self.path = path
        self._project_ids = project_ids

    @property
    def project_ids(self) -> frozenset[str]:
        """The projects currently served, which can change while the server runs."""
        return frozenset(self._project_ids())

    def current(self, csrf_token: str) -> MarkerPanelLibrary:
        payload = self._read()
        return MarkerPanelLibrary(
            **payload.model_dump(mode="json"),
            revision=_revision(payload),
            csrf_token=csrf_token,
        )

    def replace(
        self,
        payload: MarkerPanelLibraryUpdate,
        expected_revision: str,
        csrf_token: str,
    ) -> MarkerPanelLibrary:
        with self._lock():
            current = self._read()
            current_revision = _revision(current)
            if current_revision != expected_revision:
                raise AnnotationAssistanceError(
                    "marker_panels_changed",
                    "The shared marker-panel library changed. Reload it and try again.",
                    status_code=412,
                    details={"current_revision": current_revision},
                )
            allowed_project_ids = self.project_ids.union(current.assignments)
            unknown_projects = set(payload.assignments).difference(allowed_project_ids)
            if unknown_projects:
                raise ValueError(
                    f"marker assignments name unknown projects: {sorted(unknown_projects)}"
                )
            normalized = self._normalize(payload)
            self._write(normalized)
            return self.current(csrf_token)

    def _read(self) -> MarkerPanelLibraryUpdate:
        if not self.path.is_file():
            return MarkerPanelLibraryUpdate()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return self._normalize(MarkerPanelLibraryUpdate.model_validate(raw))
        except AnnotationAssistanceError:
            raise
        except (OSError, json.JSONDecodeError, TypeError, ValueError, ValidationError) as error:
            raise AnnotationAssistanceError(
                "marker_panels_invalid",
                f"Cannot read the shared marker-panel library: {error}",
                status_code=500,
            ) from error

    def _normalize(self, payload: MarkerPanelLibraryUpdate) -> MarkerPanelLibraryUpdate:
        panel_ids = {panel.id for panel in payload.panels}
        unknown_panels = set(payload.assignments.values()).difference(panel_ids)
        if unknown_panels:
            raise ValueError(f"marker assignments name unknown panels: {sorted(unknown_panels)}")
        return MarkerPanelLibraryUpdate.model_validate(payload.model_dump(mode="json"))

    @contextmanager
    def _lock(self) -> Iterator[None]:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.path.with_name(f".{self.path.name}.lock")
            descriptor = open_shared(
                lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
            )
        except OSError as error:
            raise AnnotationAssistanceError(
                "marker_panels_unavailable",
                "Cannot open the shared marker-panel lock.",
                status_code=500,
            ) from error
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _write(self, payload: MarkerPanelLibraryUpdate) -> None:
        staging = self.path.with_name(f".{self.path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
        descriptor: int | None = None
        try:
            descriptor = open_shared(
                staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                descriptor = None
                json.dump(
                    payload.model_dump(mode="json"),
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(staging, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError as error:
            if descriptor is not None:
                os.close(descriptor)
            raise AnnotationAssistanceError(
                "marker_panels_unavailable",
                "Cannot write the shared marker-panel library.",
                status_code=500,
            ) from error
        finally:
            staging.unlink(missing_ok=True)


@dataclass
class _AnnotationCell:
    identifier: str
    cell_type: str | None
    candidates: list[str]
    geometry: BaseGeometry | None
    geometry_issue: Literal["empty_geometry", "invalid_geometry"] | None


@dataclass(frozen=True)
class _AnnotationNucleus:
    identifier: str
    geometry: BaseGeometry | None


def register_annotation_assistance_routes(
    app: FastAPI,
    catalog: Any,
    load_transcripts: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """Register marker-library and read-only automatic analysis routes."""

    from .annotation_server import (
        _categorical_overlay,
        _depth_filters,
        _group,
        _project,
        _resolve_depth,
    )

    store = MarkerPanelStore(
        marker_panels_path(), lambda: {project.project_id for project in catalog}
    )
    app.state.marker_panel_store = store
    # Loaded transcript arrays are cached by identity, so their gene sets can be too.
    observed_gene_cache: dict[int, tuple[np.ndarray, set[str]]] = {}

    def observed_genes_of(genes: np.ndarray) -> set[str]:
        cached = observed_gene_cache.get(id(genes))
        if cached is None or cached[0] is not genes:
            if len(observed_gene_cache) >= 8:
                observed_gene_cache.clear()
            cached = (genes, set(genes))
            observed_gene_cache[id(genes)] = cached
        return cached[1]

    @app.exception_handler(AnnotationAssistanceError)
    async def assistance_error_handler(
        _request: Request, error: AnnotationAssistanceError
    ) -> JSONResponse:
        return JSONResponse(
            {
                "error": {
                    "code": error.code,
                    "message": str(error),
                    "details": error.details,
                }
            },
            status_code=error.status_code,
        )

    @app.get("/api/v1/marker-panels", response_model=MarkerPanelLibrary)
    def get_marker_panels(request: Request) -> Response:
        library = store.current(app.state.csrf_token)
        if request.headers.get("if-none-match") == f'"{library.revision}"':
            return Response(status_code=304, headers={"ETag": f'"{library.revision}"'})
        return JSONResponse(
            library.model_dump(mode="json"),
            headers={"ETag": f'"{library.revision}"', "Cache-Control": "no-store"},
        )

    @app.put("/api/v1/marker-panels", response_model=MarkerPanelLibrary)
    def put_marker_panels(
        body: MarkerPanelLibraryUpdate,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> Response:
        try:
            expected = _expected_revision(if_match)
            saved = store.replace(body, expected, app.state.csrf_token)
        except ValueError as error:
            raise AnnotationAssistanceError(
                "marker_panels_invalid", str(error), status_code=422
            ) from error
        return JSONResponse(
            saved.model_dump(mode="json"),
            headers={"ETag": f'"{saved.revision}"', "Cache-Control": "no-store"},
        )

    @app.post(
        "/api/v1/annotations/{project_id}/assistance",
        response_model=AnnotationAssistanceResponse,
    )
    def analyze(project_id: str, body: AnnotationAssistanceRequest) -> AnnotationAssistanceResponse:
        project = _project(catalog, project_id)
        group = _group(project, body.group_id)
        profile = project.config.annotation_profile
        if profile is None or profile.type != "cell_nucleus" or profile.group_id != body.group_id:
            raise AnnotationAssistanceError(
                "annotation_assistance_profile_required",
                "Annotation assistance requires the project's cell_nucleus profile group.",
                status_code=422,
            )
        cell_type_field = next(
            (field for field in group.config.fields if field.name == "cell_type"), None
        )
        if cell_type_field is None:
            raise AnnotationAssistanceError(
                "annotation_assistance_profile_invalid",
                "The profile group has no cell_type vocabulary.",
                status_code=422,
            )
        vocabulary = [str(value) for value in cell_type_field.choices]
        library = store.current(app.state.csrf_token)
        selected_id = (
            body.panel_id
            if "panel_id" in body.model_fields_set
            else library.assignments.get(project_id)
        )
        if body.current_view_panel is not None:
            selected_id = None
        source: Literal["request", "project_assignment", "none", "current_view"] = (
            "request" if body.panel_id else "project_assignment" if selected_id else "none"
        )
        panel = next((item for item in library.panels if item.id == selected_id), None)
        panel_revision = library.revision
        if body.current_view_panel is not None:
            panel = body.current_view_panel
            source = "current_view"
            panel_revision = hashlib.sha256(
                json.dumps(panel.model_dump(mode="json"), sort_keys=True).encode()
            ).hexdigest()
        if selected_id is not None and panel is None:
            raise AnnotationAssistanceError(
                "marker_panel_not_found", "Unknown marker panel.", status_code=404
            )

        overlay_id: str | None = None
        depth = None
        observed_genes = None
        xs = np.empty(0, dtype=np.float64)
        ys = np.empty(0, dtype=np.float64)
        genes = np.empty(0, dtype=object)
        if panel is not None:
            transcript_overlays = [
                item for item in project.overlays if item.config.semantic_type == "transcripts"
            ]
            if body.overlay_id is None:
                if len(transcript_overlays) != 1:
                    raise AnnotationAssistanceError(
                        "annotation_assistance_overlay_required",
                        "Choose a transcript overlay explicitly for marker analysis.",
                        status_code=422,
                    )
                overlay = transcript_overlays[0]
            else:
                overlay = _categorical_overlay(project, body.overlay_id)
                if overlay.config.semantic_type != "transcripts":
                    raise AnnotationAssistanceError(
                        "annotation_assistance_overlay_invalid",
                        "The chosen overlay is not declared as transcript data.",
                        status_code=422,
                    )
            overlay_id = overlay.config.overlay_id
            xs, ys, genes = load_transcripts(overlay)
            observed_genes = observed_genes_of(genes)
            depth = _resolve_depth(project, bool(overlay.config.depth_column), body.depth)
            if depth is not None:
                xs, ys, genes = load_transcripts(overlay, _depth_filters(project, overlay, depth))
            xs, ys, genes = _within_cell_bounds(body.geojson, xs, ys, genes)

        return analyze_annotations(
            project_id=project_id,
            group_id=body.group_id,
            geojson=body.geojson,
            document_version=body.document_version,
            cell_type_vocabulary=vocabulary,
            panel=panel,
            panel_revision=panel_revision,
            panel_source=source,
            overlay_id=overlay_id,
            xs=xs,
            ys=ys,
            genes=genes,
            depth=depth,
            dataset_observed_genes=observed_genes,
        )


def analyze_annotations(
    *,
    project_id: str,
    group_id: str,
    geojson: dict[str, Any],
    document_version: int,
    cell_type_vocabulary: list[str],
    panel: MarkerPanel | None,
    panel_revision: str,
    panel_source: Literal["request", "project_assignment", "none", "current_view"],
    overlay_id: str | None,
    xs: np.ndarray,
    ys: np.ndarray,
    genes: np.ndarray,
    depth: DepthRange | None = None,
    dataset_observed_genes: set[str] | None = None,
) -> AnnotationAssistanceResponse:
    """Analyze an in-memory annotation document without modifying it."""

    if len(cell_type_vocabulary) != len(set(cell_type_vocabulary)) or not all(
        isinstance(value, str) and value for value in cell_type_vocabulary
    ):
        raise AnnotationAssistanceError(
            "annotation_assistance_vocabulary_invalid",
            "The manifest cell_type vocabulary is invalid.",
            status_code=422,
        )
    cells, nuclei, feature_count = _parse_annotations(geojson, set(cell_type_vocabulary))
    xs, ys, genes = _validate_transcripts(xs, ys, genes, panel is not None)
    supported = set(cell_type_vocabulary)
    supported_entries = (
        [entry for entry in panel.entries if entry.cell_type in supported] if panel else []
    )
    unsupported = (
        [entry.cell_type for entry in panel.entries if entry.cell_type not in supported]
        if panel
        else []
    )
    evaluation_count = len(cells) * len(supported_entries)
    evidence_value_count = len(cells) * sum(
        len(entry.positive_genes) + len(entry.negative_genes) for entry in supported_entries
    )
    if (
        evaluation_count > MAX_CELL_TYPE_EVALUATIONS
        or evidence_value_count > MAX_MARKER_EVIDENCE_VALUES
    ):
        raise AnnotationAssistanceError(
            "annotation_assistance_too_expensive",
            "The cell-by-marker panel is too large for one review response.",
            status_code=413,
            details={
                "cell_type_evaluations": evaluation_count,
                "maximum_cell_type_evaluations": MAX_CELL_TYPE_EVALUATIONS,
                "marker_evidence_values": evidence_value_count,
                "maximum_marker_evidence_values": MAX_MARKER_EVIDENCE_VALUES,
            },
        )
    dataset_observed_genes = (
        set(genes) if dataset_observed_genes is None else dataset_observed_genes
    )
    containment = _ambiguous_nucleus_containment(cells, nuclei)

    if len(xs):
        order = np.argsort(xs, kind="stable")
        sorted_xs, sorted_ys, sorted_genes = xs[order], ys[order], genes[order]
    else:
        sorted_xs, sorted_ys, sorted_genes = xs, ys, genes
    candidate_total = 0
    results: list[CellAssistanceResult] = []
    for cell in cells:
        flags: list[AutomaticFlag] = []
        if cell.geometry_issue is not None:
            flags.append(
                AutomaticFlag(
                    code=cell.geometry_issue,
                    message=(
                        "Cell geometry is empty."
                        if cell.geometry_issue == "empty_geometry"
                        else "Cell geometry is not a valid non-empty polygon."
                    ),
                )
            )
        if cell.cell_type is None and not cell.candidates:
            flags.append(
                AutomaticFlag(
                    code="missing_cell_type",
                    message="Cell has neither a primary cell type nor human candidate types.",
                )
            )
        ambiguous_nuclei = containment.get(cell.identifier, [])
        if ambiguous_nuclei:
            flags.append(
                AutomaticFlag(
                    code="multiple_containing_cells",
                    message="A nucleus overlaps at least 80% with multiple cells.",
                    details={"nucleus_ids": ambiguous_nuclei},
                )
            )

        if cell.geometry is None:
            results.append(
                CellAssistanceResult(
                    annotation_id=cell.identifier,
                    current_cell_type=cell.cell_type,
                    current_candidates=cell.candidates,
                    transcript_count=None,
                    flags=flags,
                    suggestion_state="invalid_geometry",
                    best_supported_type=None,
                    score_gap=None,
                    suggestions=[],
                    marker_evidence=[],
                )
            )
            continue

        if panel is None:
            results.append(
                CellAssistanceResult(
                    annotation_id=cell.identifier,
                    current_cell_type=cell.cell_type,
                    current_candidates=cell.candidates,
                    transcript_count=None,
                    flags=flags,
                    suggestion_state="no_panel",
                    best_supported_type=None,
                    score_gap=None,
                    suggestions=[],
                    marker_evidence=[],
                )
            )
            continue

        left, _, right, _ = cell.geometry.bounds
        start = int(np.searchsorted(sorted_xs, left, side="left"))
        end = int(np.searchsorted(sorted_xs, right, side="right"))
        candidate_total += end - start
        if candidate_total > MAX_SPATIAL_CANDIDATES:
            raise AnnotationAssistanceError(
                "annotation_assistance_too_expensive",
                "Cell bounding boxes select too many transcript candidates for one analysis.",
                status_code=413,
                details={"maximum_spatial_candidates": MAX_SPATIAL_CANDIDATES},
            )
        selected = intersects_xy(cell.geometry, sorted_xs[start:end], sorted_ys[start:end])
        cell_genes = sorted_genes[start:end][selected]
        total = len(cell_genes)
        unique, gene_counts = np.unique(cell_genes, return_counts=True)
        counts = {gene: int(count) for gene, count in zip(unique, gene_counts, strict=True)}

        if total < panel.minimum_cell_transcripts:
            flags.append(
                AutomaticFlag(
                    code="low_signal",
                    message=(
                        f"Cell has {total} transcripts; the panel minimum is "
                        f"{panel.minimum_cell_transcripts}."
                    ),
                    details={
                        "transcript_count": total,
                        "minimum_cell_transcripts": panel.minimum_cell_transcripts,
                    },
                )
            )
        evidence = [
            _type_evidence(entry, counts, dataset_observed_genes, total, panel)
            for entry in supported_entries
        ]
        ranked_evidence = sorted(
            (item for item in evidence if item.eligible and item.score is not None),
            key=lambda item: (-float(item.score), item.cell_type),
        )
        suggestions = [
            RankedSuggestion(
                cell_type=item.cell_type,
                score=float(item.score),
                detected_positive_genes=len(item.positive.detected_in_cell),
            )
            for item in ranked_evidence
        ]
        best = suggestions[0].cell_type if suggestions else None
        gap = suggestions[0].score - suggestions[1].score if len(suggestions) > 1 else None
        if not suggestions:
            state: Literal[
                "suggested", "ambiguous", "insufficient_evidence", "no_panel", "invalid_geometry"
            ] = "insufficient_evidence"
            flags.append(
                AutomaticFlag(
                    code="insufficient_marker_coverage",
                    message=(
                        "No cell type meets the panel's signal, detected-positive, and positive "
                        "net marker-score requirements."
                    ),
                    details={
                        "minimum_cell_transcripts": panel.minimum_cell_transcripts,
                        "minimum_positive_genes": panel.minimum_positive_genes,
                        "requires_positive_net_score": True,
                    },
                )
            )
        elif gap is not None and gap < panel.ambiguity_margin:
            state = "ambiguous"
            flags.append(
                AutomaticFlag(
                    code="ambiguous_marker_evidence",
                    message="The top marker-evidence scores are closer than the panel margin.",
                    details={"score_gap": gap, "ambiguity_margin": panel.ambiguity_margin},
                )
            )
        else:
            state = "suggested"
            assigned_evidence = next(
                (item for item in evidence if item.cell_type == cell.cell_type), None
            )
            if (
                cell.cell_type != best
                and assigned_evidence is not None
                and assigned_evidence.positive.dataset_observed_markers
                and assigned_evidence.score is not None
                and suggestions[0].score - assigned_evidence.score >= panel.ambiguity_margin
            ):
                flags.append(
                    AutomaticFlag(
                        code="assigned_type_mismatch",
                        message="The best-supported marker type differs from the assigned type.",
                        details={"assigned_type": cell.cell_type, "best_supported_type": best},
                    )
                )
        results.append(
            CellAssistanceResult(
                annotation_id=cell.identifier,
                current_cell_type=cell.cell_type,
                current_candidates=cell.candidates,
                transcript_count=total,
                flags=flags,
                suggestion_state=state,
                best_supported_type=best,
                score_gap=gap,
                suggestions=suggestions,
                marker_evidence=evidence,
            )
        )

    return AnnotationAssistanceResponse(
        project_id=project_id,
        group_id=group_id,
        document_version=document_version,
        annotation_revision=_canonical_revision(geojson),
        panel_revision=panel_revision,
        supported_cell_types=cell_type_vocabulary,
        unsupported_panel_cell_types=unsupported,
        counts=AssistanceCounts(
            feature_count=feature_count,
            cell_count=len(cells),
            valid_cell_count=sum(cell.geometry is not None for cell in cells),
            transcript_count=len(genes),
            observed_gene_count=len(set(genes)),
        ),
        provenance=AssistanceProvenance(
            depth=depth,
            panel_id=panel.id if panel else None,
            panel_name=panel.name if panel else None,
            panel_revision=panel_revision,
            panel_source=panel_source,
            overlay_id=overlay_id,
        ),
        resource_limits={
            "maximum_annotations": MAX_ANNOTATIONS,
            "maximum_transcripts": MAX_TRANSCRIPTS,
            "maximum_spatial_candidates": MAX_SPATIAL_CANDIDATES,
            "maximum_cell_type_evaluations": MAX_CELL_TYPE_EVALUATIONS,
            "maximum_marker_evidence_values": MAX_MARKER_EVIDENCE_VALUES,
        },
        results=results,
    )


def _parse_annotations(
    geojson: dict[str, Any], vocabulary: set[str]
) -> tuple[list[_AnnotationCell], list[_AnnotationNucleus], int]:
    if not isinstance(geojson, dict) or geojson.get("type") != "FeatureCollection":
        raise AnnotationAssistanceError(
            "annotation_assistance_geojson_invalid",
            "Annotations must be a GeoJSON FeatureCollection.",
            status_code=422,
        )
    features = geojson.get("features")
    if not isinstance(features, list):
        raise AnnotationAssistanceError(
            "annotation_assistance_geojson_invalid",
            "The GeoJSON FeatureCollection must contain a features array.",
            status_code=422,
        )
    if len(features) > MAX_ANNOTATIONS:
        raise AnnotationAssistanceError(
            "annotation_assistance_too_large",
            f"Analysis accepts at most {MAX_ANNOTATIONS} annotation features.",
            status_code=413,
        )
    identifiers: set[str] = set()
    cells: list[_AnnotationCell] = []
    nuclei: list[_AnnotationNucleus] = []
    for index, feature in enumerate(features):
        if not isinstance(feature, dict) or feature.get("type") != "Feature":
            raise AnnotationAssistanceError(
                "annotation_assistance_geojson_invalid",
                f"Feature {index} is not a GeoJSON Feature.",
                status_code=422,
            )
        properties = feature.get("properties")
        if not isinstance(properties, dict):
            raise AnnotationAssistanceError(
                "annotation_assistance_geojson_invalid",
                f"Feature {index} has no properties object.",
                status_code=422,
            )
        identifier = feature.get("id", properties.get("instance_id"))
        if not isinstance(identifier, str) or not identifier or len(identifier) > 512:
            raise AnnotationAssistanceError(
                "annotation_assistance_geojson_invalid",
                f"Feature {index} requires a non-empty string ID.",
                status_code=422,
            )
        property_id = properties.get("instance_id")
        if property_id is not None and property_id != identifier:
            raise AnnotationAssistanceError(
                "annotation_assistance_geojson_invalid",
                f"Feature {identifier!r} has inconsistent IDs.",
                status_code=422,
            )
        if identifier in identifiers:
            raise AnnotationAssistanceError(
                "annotation_assistance_geojson_invalid",
                f"Duplicate annotation ID: {identifier}",
                status_code=422,
            )
        identifiers.add(identifier)
        kind = properties.get("annotation_kind")
        if kind not in {"Cell", "Nucleus", "Empty"}:
            raise AnnotationAssistanceError(
                "annotation_assistance_geojson_invalid",
                f"Annotation {identifier!r} has an unsupported annotation_kind.",
                status_code=422,
            )
        geometry, geometry_issue = _safe_polygon(feature.get("geometry"))
        if kind == "Nucleus":
            nuclei.append(_AnnotationNucleus(identifier, geometry))
            continue
        if kind != "Cell":
            continue
        cell_type = properties.get("cell_type")
        if cell_type is not None and (
            not isinstance(cell_type, str) or cell_type not in vocabulary
        ):
            raise AnnotationAssistanceError(
                "annotation_assistance_cell_type_invalid",
                f"Cell {identifier!r} has a cell_type outside the manifest vocabulary.",
                status_code=422,
            )
        candidates = properties.get("cell_type_candidates", [])
        if candidates is None:
            candidates = []
        if (
            not isinstance(candidates, list)
            or any(not isinstance(item, str) or item not in vocabulary for item in candidates)
            or len(candidates) != len(set(candidates))
            or cell_type in candidates
        ):
            raise AnnotationAssistanceError(
                "annotation_assistance_candidates_invalid",
                f"Cell {identifier!r} has invalid human cell_type_candidates.",
                status_code=422,
            )
        cells.append(
            _AnnotationCell(identifier, cell_type, list(candidates), geometry, geometry_issue)
        )
    return cells, nuclei, len(features)


def _safe_polygon(
    payload: Any,
) -> tuple[BaseGeometry | None, Literal["empty_geometry", "invalid_geometry"] | None]:
    if payload is None:
        return None, "empty_geometry"
    try:
        geometry = shape(payload)
    except (AttributeError, KeyError, ShapelyError, TypeError, ValueError):
        return None, "invalid_geometry"
    if geometry.is_empty:
        return None, "empty_geometry"
    if (
        not isinstance(geometry, (Polygon, MultiPolygon))
        or not geometry.is_valid
        or geometry.area <= 0
        or not all(math.isfinite(value) for value in geometry.bounds)
    ):
        return None, "invalid_geometry"
    return geometry, None


def _within_cell_bounds(
    geojson: dict[str, Any], xs: np.ndarray, ys: np.ndarray, genes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep only transcripts that can fall inside a requested cell.

    A single-cell request then scales with that cell, not with the whole dataset.
    """

    features = geojson.get("features") if isinstance(geojson, dict) else None
    bounds = []
    for feature in features if isinstance(features, list) else []:
        properties = feature.get("properties") if isinstance(feature, dict) else None
        if not isinstance(properties, dict) or properties.get("annotation_kind") != "Cell":
            continue
        try:
            geometry = shape(feature["geometry"])
        except (AttributeError, KeyError, ShapelyError, TypeError, ValueError):
            continue
        if not geometry.is_empty:
            bounds.append(geometry.bounds)
    if not bounds:
        return xs[:0], ys[:0], genes[:0]
    left, bottom = min(item[0] for item in bounds), min(item[1] for item in bounds)
    right, top = max(item[2] for item in bounds), max(item[3] for item in bounds)
    keep = (xs >= left) & (xs <= right) & (ys >= bottom) & (ys <= top)
    return xs[keep], ys[keep], genes[keep]


def _validate_transcripts(
    xs: np.ndarray, ys: np.ndarray, genes: np.ndarray, required: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        transcript_count = len(genes)
    except TypeError as error:
        raise AnnotationAssistanceError(
            "annotation_assistance_transcripts_invalid",
            "Transcript feature names must be a vector.",
            status_code=422,
        ) from error
    # Check the source container before any dtype conversion can copy a large string array.
    if transcript_count > MAX_TRANSCRIPTS:
        raise AnnotationAssistanceError(
            "annotation_assistance_too_large",
            f"Analysis accepts at most {MAX_TRANSCRIPTS} transcript molecules.",
            status_code=413,
        )
    raw_xs = np.asarray(xs)
    raw_ys = np.asarray(ys)
    raw_genes = np.asarray(genes)
    if (
        raw_xs.ndim != 1
        or raw_ys.ndim != 1
        or raw_genes.ndim != 1
        or not (len(raw_xs) == len(raw_ys) == len(raw_genes))
    ):
        raise AnnotationAssistanceError(
            "annotation_assistance_transcripts_invalid",
            "Transcript coordinates and feature names must be equal-length vectors.",
            status_code=422,
        )
    xs = np.asarray(raw_xs, dtype=np.float64)
    ys = np.asarray(raw_ys, dtype=np.float64)
    genes = np.asarray(raw_genes, dtype=object)
    if (
        not np.isfinite(xs).all()
        or not np.isfinite(ys).all()
        or any(not isinstance(value, str) or not value for value in genes)
    ):
        raise AnnotationAssistanceError(
            "annotation_assistance_transcripts_invalid",
            "Transcript coordinates must be finite and feature names non-empty strings.",
            status_code=422,
        )
    if required and genes.size == 0:
        # Empty observed data remain analyzable and produce explicit insufficient-evidence calls.
        return xs, ys, genes
    return xs, ys, genes


def _ambiguous_nucleus_containment(
    cells: list[_AnnotationCell], nuclei: list[_AnnotationNucleus]
) -> dict[str, list[str]]:
    valid_cells = [cell for cell in cells if cell.geometry is not None]
    if not valid_cells:
        return {}
    tree = STRtree([cell.geometry for cell in valid_cells])
    affected: dict[str, list[str]] = {}
    for nucleus in nuclei:
        if nucleus.geometry is None or nucleus.geometry.area <= 0:
            continue
        containing = []
        for index in tree.query(nucleus.geometry):
            cell = valid_cells[int(index)]
            assert cell.geometry is not None
            overlap = cell.geometry.intersection(nucleus.geometry).area / nucleus.geometry.area
            if overlap >= NUCLEUS_CELL_OVERLAP:
                containing.append(cell.identifier)
        if len(containing) > 1:
            for cell_id in containing:
                affected.setdefault(cell_id, []).append(nucleus.identifier)
    return affected


def _type_evidence(
    entry: MarkerPanelEntry,
    counts: dict[str, int],
    dataset_observed_genes: set[str],
    total: int,
    panel: MarkerPanel,
) -> CellTypeEvidence:
    positive = _polarity_evidence(entry.positive_genes, counts, dataset_observed_genes, total)
    negative = _polarity_evidence(entry.negative_genes, counts, dataset_observed_genes, total)
    positive_mean = positive.mean_log_normalized or 0.0
    negative_mean = negative.mean_log_normalized or 0.0
    score = positive_mean - negative_mean
    eligible = True
    reason = None
    if total < panel.minimum_cell_transcripts:
        eligible = False
        reason = "below_minimum_cell_transcripts"
    elif len(positive.detected_in_cell) < panel.minimum_positive_genes:
        eligible = False
        reason = "below_minimum_detected_positive_genes"
    elif score <= 0:
        eligible = False
        reason = "non_positive_net_marker_score"
    return CellTypeEvidence(
        cell_type=entry.cell_type,
        eligible=eligible,
        ineligibility_reason=reason,
        score=score,
        positive=positive,
        negative=negative,
    )


def _polarity_evidence(
    markers: list[str],
    counts: dict[str, int],
    dataset_observed_genes: set[str],
    total: int,
) -> PolarityEvidence:
    dataset_observed = [gene for gene in markers if gene in dataset_observed_genes]
    not_observed = [gene for gene in markers if gene not in dataset_observed_genes]
    detected_in_cell: list[GeneEvidence] = []
    values: list[float] = []
    not_detected_in_cell: list[str] = []
    for gene in dataset_observed:
        count = counts.get(gene, 0)
        value = math.log1p(10_000 * count / total) if total else 0.0
        values.append(value)
        if count:
            detected_in_cell.append(GeneEvidence(gene=gene, count=count, log_normalized=value))
        else:
            not_detected_in_cell.append(gene)
    return PolarityEvidence(
        configured_markers=list(markers),
        dataset_observed_markers=dataset_observed,
        detected_in_cell=detected_in_cell,
        not_detected_in_cell=not_detected_in_cell,
        not_observed_in_dataset=not_observed,
        mean_log_normalized=float(np.mean(values)) if values else None,
    )


def _revision(payload: MarkerPanelLibraryUpdate) -> str:
    return _canonical_revision(payload.model_dump(mode="json"))


def _canonical_revision(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _expected_revision(value: str | None) -> str:
    if value is None:
        raise AnnotationAssistanceError(
            "marker_panels_revision_required",
            "Marker-panel writes require If-Match.",
            status_code=428,
        )
    revision = value.strip()
    if revision.startswith("W/") or revision == "*" or "," in revision:
        raise AnnotationAssistanceError(
            "marker_panels_revision_invalid",
            "If-Match must contain one strong marker-panel revision.",
            status_code=400,
        )
    revision = revision.removeprefix('"').removesuffix('"')
    if len(revision) != 64 or any(character not in "0123456789abcdef" for character in revision):
        raise AnnotationAssistanceError(
            "marker_panels_revision_invalid",
            "If-Match is not a SHA256 marker-panel revision.",
            status_code=400,
        )
    return revision


__all__ = [
    "ALGORITHM_ID",
    "AnnotationAssistanceError",
    "AnnotationAssistanceRequest",
    "AnnotationAssistanceResponse",
    "MarkerPanel",
    "MarkerPanelEntry",
    "MarkerPanelLibrary",
    "MarkerPanelLibraryUpdate",
    "MarkerPanelStore",
    "analyze_annotations",
    "marker_panels_path",
    "register_annotation_assistance_routes",
]
