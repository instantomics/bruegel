from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from shapely import intersects_xy
from shapely.errors import ShapelyError
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from .annotation_zones import ZoneIndex
from .depth import DepthRange

ALGORITHM_ID = "bruegel-marker-evidence-v1"
DEFAULT_MINIMUM_CELL_TRANSCRIPTS = 20
DEFAULT_MINIMUM_POSITIVE_GENES = 1
DEFAULT_AMBIGUITY_MARGIN = 0.25
NUCLEUS_CELL_OVERLAP = 0.8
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


class AnnotationAssistanceRequest(_StrictModel):
    depth: DepthRange | None = None
    group_id: str = Field(min_length=1, max_length=200)
    geojson: dict[str, Any]
    document_version: int = Field(default=0, ge=0)
    overlay_id: str | None = Field(default=None, min_length=1, max_length=200)
    # The annotator's active panel; without one, cells are only checked for geometry and types.
    panel: MarkerPanel | None = None
    # Panels that replace it for cells lying in these zones of the project's saved zone group.
    zone_panels: dict[str, MarkerPanel] = Field(default_factory=dict, max_length=100)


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
    # The zone the cell lies in and the panel it was scored against.
    zone: str | None = None
    panel_id: str | None = None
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
    panel_source: Literal["request", "none"]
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
    load_zones: Callable[[Any], ZoneIndex | None] = lambda _project: None,
) -> None:
    """Register the read-only automatic analysis route."""

    from .annotation_server import (
        _categorical_overlay,
        _depth_filters,
        _group,
        _index_of,
        _index_region,
        _overlay_depth,
        _project,
        _resolve_depth,
        _zrange,
    )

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
        panel = body.panel
        zones = load_zones(project) if body.zone_panels else None
        if zones is not None:
            unknown = sorted(set(body.zone_panels).difference(zones.vocabulary))
            if unknown:
                raise AnnotationAssistanceError(
                    "annotation_assistance_zone_invalid",
                    f"Unknown zones for this project: {unknown}",
                    status_code=422,
                )
        zone_panels = body.zone_panels if zones is not None else {}
        source: Literal["request", "none"] = (
            "request" if panel is not None or zone_panels else "none"
        )
        panel_revision = hashlib.sha256(
            json.dumps(
                {
                    "panel": panel.model_dump(mode="json") if panel else None,
                    "zone_panels": {
                        zone: item.model_dump(mode="json") for zone, item in zone_panels.items()
                    },
                    "zones": zones.revision if zone_panels and zones else None,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

        overlay_id: str | None = None
        depth = None
        observed_genes = None
        xs = np.empty(0, dtype=np.float64)
        ys = np.empty(0, dtype=np.float64)
        genes = np.empty(0, dtype=object)
        if panel is not None or zone_panels:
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
            if overlay.index_folder is not None:  # a section's: read where the cells are
                depth = _resolve_depth(project, _overlay_depth(project, overlay), body.depth)
                bounds = _cell_bounds(body.geojson)
                if bounds is not None:
                    xs, ys, genes = _index_region(
                        overlay, bounds, _zrange(_depth_filters(project, overlay, depth)))
                observed_genes = _index_of(overlay).observed_genes()
            else:
                xs, ys, genes = load_transcripts(overlay)
                observed_genes = observed_genes_of(genes)
                depth = _resolve_depth(project, bool(overlay.config.depth_column), body.depth)
                if depth is not None:
                    xs, ys, genes = load_transcripts(
                        overlay, _depth_filters(project, overlay, depth))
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
            zones=zones,
            zone_panels=zone_panels,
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
    panel_source: Literal["request", "none"],
    overlay_id: str | None,
    xs: np.ndarray,
    ys: np.ndarray,
    genes: np.ndarray,
    depth: DepthRange | None = None,
    dataset_observed_genes: set[str] | None = None,
    zones: ZoneIndex | None = None,
    zone_panels: Mapping[str, MarkerPanel] | None = None,
) -> AnnotationAssistanceResponse:
    """Analyze an in-memory annotation document without modifying it.

    A cell lying in a zone with a zone panel is scored against that panel instead of `panel`.
    """

    if len(cell_type_vocabulary) != len(set(cell_type_vocabulary)) or not all(
        isinstance(value, str) and value for value in cell_type_vocabulary
    ):
        raise AnnotationAssistanceError(
            "annotation_assistance_vocabulary_invalid",
            "The manifest cell_type vocabulary is invalid.",
            status_code=422,
        )
    cells, nuclei, feature_count = _parse_annotations(geojson, set(cell_type_vocabulary))
    zone_panels = zone_panels or {}
    cell_zones = {
        cell.identifier: zones.zone_of_cell(cell.geometry) if zones and zone_panels else None
        for cell in cells
        if cell.geometry is not None
    }
    cell_panels = {
        identifier: zone_panels.get(zone, panel) if zone is not None else panel
        for identifier, zone in cell_zones.items()
    }
    used_panels = list(
        {id(item): item for item in cell_panels.values() if item is not None}.values()
    )
    xs, ys, genes = _validate_transcripts(xs, ys, genes, panel is not None or bool(zone_panels))
    supported = set(cell_type_vocabulary)
    supported_entries = {
        id(item): [entry for entry in item.entries if entry.cell_type in supported]
        for item in [*([panel] if panel else []), *zone_panels.values()]
    }
    unsupported = list(
        dict.fromkeys(
            entry.cell_type
            for item in ([panel] if panel and not used_panels else used_panels)
            for entry in item.entries
            if entry.cell_type not in supported
        )
    )
    scored = [item for item in cell_panels.values() if item is not None]
    evaluation_count = sum(len(supported_entries[id(item)]) for item in scored)
    evidence_value_count = sum(
        len(entry.positive_genes) + len(entry.negative_genes)
        for item in scored
        for entry in supported_entries[id(item)]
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

        zone = cell_zones[cell.identifier]
        cell_panel = cell_panels[cell.identifier]
        if cell_panel is None:
            results.append(
                CellAssistanceResult(
                    annotation_id=cell.identifier,
                    zone=zone,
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

        if total < cell_panel.minimum_cell_transcripts:
            flags.append(
                AutomaticFlag(
                    code="low_signal",
                    message=(
                        f"Cell has {total} transcripts; the panel minimum is "
                        f"{cell_panel.minimum_cell_transcripts}."
                    ),
                    details={
                        "transcript_count": total,
                        "minimum_cell_transcripts": cell_panel.minimum_cell_transcripts,
                    },
                )
            )
        evidence = [
            _type_evidence(entry, counts, dataset_observed_genes, total, cell_panel)
            for entry in supported_entries[id(cell_panel)]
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
                        "minimum_cell_transcripts": cell_panel.minimum_cell_transcripts,
                        "minimum_positive_genes": cell_panel.minimum_positive_genes,
                        "requires_positive_net_score": True,
                    },
                )
            )
        elif gap is not None and gap < cell_panel.ambiguity_margin:
            state = "ambiguous"
            flags.append(
                AutomaticFlag(
                    code="ambiguous_marker_evidence",
                    message="The top marker-evidence scores are closer than the panel margin.",
                    details={"score_gap": gap, "ambiguity_margin": cell_panel.ambiguity_margin},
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
                and suggestions[0].score - assigned_evidence.score >= cell_panel.ambiguity_margin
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
                zone=zone,
                panel_id=cell_panel.id,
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

    bounds = _cell_bounds(geojson)
    if bounds is None:
        return xs[:0], ys[:0], genes[:0]
    left, bottom, right, top = bounds
    keep = (xs >= left) & (xs <= right) & (ys >= bottom) & (ys <= top)
    return xs[keep], ys[keep], genes[keep]


def _cell_bounds(geojson: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """The rectangle around a request's cells (None: no cell with a shape)."""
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
        return None
    left, bottom = min(item[0] for item in bounds), min(item[1] for item in bounds)
    right, top = max(item[2] for item in bounds), max(item[3] for item in bounds)
    return left, bottom, right, top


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


def _canonical_revision(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


__all__ = [
    "ALGORITHM_ID",
    "AnnotationAssistanceError",
    "AnnotationAssistanceRequest",
    "AnnotationAssistanceResponse",
    "MarkerPanel",
    "MarkerPanelEntry",
    "analyze_annotations",
    "register_annotation_assistance_routes",
]
