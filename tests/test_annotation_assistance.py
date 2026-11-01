from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from bruegel import annotation_assistance
from bruegel.annotation_assistance import (
    AnnotationAssistanceError,
    MarkerPanel,
    MarkerPanelEntry,
    MarkerPanelLibraryUpdate,
    MarkerPanelStore,
    analyze_annotations,
    register_annotation_assistance_routes,
)
from bruegel.annotation_projects import (
    AnnotationProject,
    ProjectCatalog,
    ProjectConfig,
    ResolvedOverlay,
    ResolvedVectorGroup,
)


def _polygon(xmin: float, ymin: float, xmax: float, ymax: float) -> dict:
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [xmin, ymin],
                [xmax, ymin],
                [xmax, ymax],
                [xmin, ymax],
                [xmin, ymin],
            ]
        ],
    }


def _feature(
    identifier: str,
    kind: str,
    geometry: dict | None,
    *,
    cell_type: str | None = None,
    candidates: list[str] | None = None,
) -> dict:
    return {
        "type": "Feature",
        "id": identifier,
        "geometry": geometry,
        "properties": {
            "instance_id": identifier,
            "annotation_kind": kind,
            "cell_type": cell_type,
            "cell_type_candidates": candidates or [],
            "parent_cell_id": None,
        },
    }


def _collection(*features: dict) -> dict:
    return {"type": "FeatureCollection", "features": list(features)}


def _analyze(
    geojson: dict,
    panel: MarkerPanel | None,
    xs: list[float] | None = None,
    ys: list[float] | None = None,
    genes: list[str] | None = None,
    *,
    vocabulary: list[str] | None = None,
):
    return analyze_annotations(
        project_id="sample",
        group_id="annotations",
        geojson=geojson,
        document_version=7,
        cell_type_vocabulary=vocabulary or ["Alpha", "Beta", "Other"],
        panel=panel,
        panel_revision="a" * 64,
        panel_source="request" if panel else "none",
        overlay_id="transcripts" if panel else None,
        xs=np.asarray(xs or [], dtype=np.float64),
        ys=np.asarray(ys or [], dtype=np.float64),
        genes=np.asarray(genes or [], dtype=object),
    )


def test_positive_and_negative_markers_rank_without_mutating_annotations() -> None:
    panel = MarkerPanel(
        id="panel",
        name="Panel",
        minimum_cell_transcripts=1,
        minimum_positive_genes=1,
        ambiguity_margin=0.1,
        entries=[
            MarkerPanelEntry(
                cell_type="Alpha",
                positive_genes=["A"],
                negative_genes=["B", "OBSERVED_ELSEWHERE", "NOT_OBSERVED"],
            ),
            MarkerPanelEntry(cell_type="Beta", positive_genes=["B"], negative_genes=["A"]),
        ],
    )
    document = _collection(_feature("cell", "Cell", _polygon(0, 0, 5, 5), cell_type="Beta"))
    before = copy.deepcopy(document)
    response = _analyze(
        document,
        panel,
        xs=[0, 1, 2, 3, 4, 20],
        ys=[0, 1, 1, 1, 1, 20],
        genes=["A", "A", "A", "A", "B", "OBSERVED_ELSEWHERE"],
    )

    result = response.results[0]
    assert result.suggestion_state == "suggested"
    assert result.transcript_count == 5  # intersects_xy consistently includes the boundary point.
    assert result.best_supported_type == "Alpha"
    assert [item.cell_type for item in result.suggestions] == ["Alpha"]
    assert any(flag.code == "assigned_type_mismatch" for flag in result.flags)
    alpha = next(item for item in result.marker_evidence if item.cell_type == "Alpha")
    beta = next(item for item in result.marker_evidence if item.cell_type == "Beta")
    assert alpha.score is not None and beta.score is not None and alpha.score > beta.score
    assert [item.gene for item in alpha.positive.detected_in_cell] == ["A"]
    assert alpha.negative.detected_in_cell[0].gene == "B"
    assert alpha.negative.not_detected_in_cell == ["OBSERVED_ELSEWHERE"]
    assert alpha.negative.not_observed_in_dataset == ["NOT_OBSERVED"]
    assert response.counts.observed_gene_count == 3
    assert document == before


@pytest.mark.parametrize("assigned_type", ["Other", "Beta"])
def test_partial_panels_do_not_flag_unassessable_assigned_types(assigned_type: str) -> None:
    panel = MarkerPanel(
        id="partial",
        name="Partial panel",
        minimum_cell_transcripts=1,
        entries=[
            MarkerPanelEntry(cell_type="Alpha", positive_genes=["A"]),
            MarkerPanelEntry(cell_type="Beta", positive_genes=["NOT_OBSERVED"]),
        ],
    )
    document = _collection(_feature("cell", "Cell", _polygon(0, 0, 5, 5), cell_type=assigned_type))
    result = _analyze(document, panel, xs=[1], ys=[1], genes=["A"]).results[0]
    assert result.best_supported_type == "Alpha"
    assert not any(flag.code == "assigned_type_mismatch" for flag in result.flags)


def test_thresholds_produce_insufficient_and_ambiguous_no_calls() -> None:
    document = _collection(_feature("cell", "Cell", _polygon(0, 0, 5, 5)))
    insufficient = MarkerPanel(
        id="insufficient",
        name="Insufficient",
        minimum_cell_transcripts=10,
        minimum_positive_genes=2,
        entries=[MarkerPanelEntry(cell_type="Alpha", positive_genes=["A", "A2"])],
    )
    result = _analyze(document, insufficient, [1], [1], ["A"]).results[0]
    assert result.suggestion_state == "insufficient_evidence"
    assert {flag.code for flag in result.flags} >= {
        "low_signal",
        "insufficient_marker_coverage",
        "missing_cell_type",
    }
    assert result.suggestions == []

    ambiguous = MarkerPanel(
        id="ambiguous",
        name="Ambiguous",
        minimum_cell_transcripts=1,
        minimum_positive_genes=1,
        ambiguity_margin=0.5,
        entries=[
            MarkerPanelEntry(cell_type="Alpha", positive_genes=["A"]),
            MarkerPanelEntry(cell_type="Beta", positive_genes=["B"]),
        ],
    )
    result = _analyze(document, ambiguous, [1, 2], [1, 2], ["A", "B"]).results[0]
    assert result.suggestion_state == "ambiguous"
    assert result.score_gap == pytest.approx(0)
    assert any(flag.code == "ambiguous_marker_evidence" for flag in result.flags)


def test_negative_dominant_scores_produce_insufficient_evidence_not_least_bad_type() -> None:
    panel = MarkerPanel(
        id="contradicted",
        name="Contradicted",
        minimum_cell_transcripts=1,
        minimum_positive_genes=1,
        entries=[
            MarkerPanelEntry(cell_type="Alpha", positive_genes=["PA"], negative_genes=["NA"]),
            MarkerPanelEntry(cell_type="Beta", positive_genes=["PB"], negative_genes=["NB"]),
        ],
    )
    document = _collection(_feature("cell", "Cell", _polygon(0, 0, 10, 10)))
    result = _analyze(
        document,
        panel,
        xs=list(range(8)),
        ys=[1] * 8,
        genes=["PA", "NA", "NA", "NA", "PB", "NB", "NB", "NB"],
    ).results[0]

    assert result.suggestion_state == "insufficient_evidence"
    assert result.best_supported_type is None
    assert result.suggestions == []
    assert all(item.score is not None and item.score < 0 for item in result.marker_evidence)
    assert {item.ineligibility_reason for item in result.marker_evidence} == {
        "non_positive_net_marker_score"
    }
    assert any(flag.code == "insufficient_marker_coverage" for flag in result.flags)


def test_only_manifest_cell_types_are_scored_and_nonmatching_entries_are_reported() -> None:
    panel = MarkerPanel(
        id="mixed",
        name="Mixed",
        minimum_cell_transcripts=1,
        entries=[
            MarkerPanelEntry(cell_type="Alpha", positive_genes=["A"]),
            MarkerPanelEntry(cell_type="Alias for beta", positive_genes=["B"]),
        ],
    )
    response = _analyze(
        _collection(_feature("cell", "Cell", _polygon(0, 0, 5, 5))),
        panel,
        [1, 2],
        [1, 2],
        ["A", "B"],
        vocabulary=["Alpha", "Beta"],
    )

    assert response.unsupported_panel_cell_types == ["Alias for beta"]
    assert [item.cell_type for item in response.results[0].marker_evidence] == ["Alpha"]
    assert response.results[0].best_supported_type == "Alpha"


def test_structural_checks_cover_empty_invalid_untyped_and_ambiguous_containment() -> None:
    bowtie = {
        "type": "Polygon",
        "coordinates": [[[10, 0], [12, 2], [10, 2], [12, 0], [10, 0]]],
    }
    document = _collection(
        _feature("cell-a", "Cell", _polygon(0, 0, 5, 5)),
        _feature("cell-b", "Cell", _polygon(0, 0, 6, 6), candidates=["Beta"]),
        _feature("empty", "Cell", None),
        _feature("invalid", "Cell", bowtie),
        _feature("nucleus", "Nucleus", _polygon(1, 1, 2, 2)),
    )
    response = _analyze(document, None)
    results = {item.annotation_id: item for item in response.results}

    assert {flag.code for flag in results["cell-a"].flags} == {
        "missing_cell_type",
        "multiple_containing_cells",
    }
    assert {flag.code for flag in results["cell-b"].flags} == {"multiple_containing_cells"}
    assert {flag.code for flag in results["empty"].flags} == {
        "empty_geometry",
        "missing_cell_type",
    }
    assert results["empty"].suggestion_state == "invalid_geometry"
    assert any(flag.code == "invalid_geometry" for flag in results["invalid"].flags)
    assert all(
        item.suggestion_state in {"no_panel", "invalid_geometry"} for item in response.results
    )


def test_marker_models_reject_duplicate_and_cross_polarity_genes() -> None:
    with pytest.raises(ValidationError, match="unique within each polarity"):
        MarkerPanelEntry(cell_type="Alpha", positive_genes=["A", "A"])
    with pytest.raises(ValidationError, match="both positive and negative"):
        MarkerPanelEntry(cell_type="Alpha", positive_genes=["A"], negative_genes=["A"])


def test_transcript_limit_is_checked_before_converting_large_string_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OversizedGeneRows:
        def __len__(self) -> int:
            return 3

        def __array__(self):
            raise AssertionError("oversized gene rows must not be converted")

    monkeypatch.setattr(annotation_assistance, "MAX_TRANSCRIPTS", 2)
    with pytest.raises(AnnotationAssistanceError) as caught:
        annotation_assistance._validate_transcripts(
            np.asarray([1.0, 2.0, 3.0]),
            np.asarray([1.0, 2.0, 3.0]),
            OversizedGeneRows(),
            True,
        )
    assert caught.value.status_code == 413


def test_marker_store_persists_atomically_and_rejects_stale_revisions(tmp_path: Path) -> None:
    path = tmp_path / "config" / "marker_panels.json"
    store = MarkerPanelStore(path, lambda: {"sample"})
    initial = store.current("csrf")
    update = MarkerPanelLibraryUpdate(
        panels=[MarkerPanel(id="panel", name="Panel")], assignments={"sample": "panel"}
    )
    saved = store.replace(update, initial.revision, "csrf")

    assert path.is_file()
    assert MarkerPanelStore(path, lambda: {"sample"}).current("other").panels == update.panels
    with pytest.raises(AnnotationAssistanceError) as caught:
        store.replace(MarkerPanelLibraryUpdate(), initial.revision, "csrf")
    assert caught.value.status_code == 412
    assert caught.value.details == {"current_revision": saved.revision}


def test_dormant_marker_assignment_survives_subset_updates(tmp_path: Path) -> None:
    path = tmp_path / "marker_panels.json"
    panel = MarkerPanel(id="base", name="Base")
    full_store = MarkerPanelStore(path, lambda: {"a", "b"})
    initial = full_store.current("csrf")
    full_store.replace(
        MarkerPanelLibraryUpdate(
            panels=[panel],
            assignments={"a": panel.id, "b": panel.id},
        ),
        initial.revision,
        "csrf",
    )

    subset_store = MarkerPanelStore(path, lambda: {"a"})
    subset = subset_store.current("csrf")
    assert subset.assignments == {"a": "base", "b": "base"}
    alternative = MarkerPanel(id="alternative", name="Alternative")
    updated = subset_store.replace(
        MarkerPanelLibraryUpdate(
            panels=[panel, alternative],
            assignments={**subset.assignments, "a": alternative.id},
        ),
        subset.revision,
        "csrf",
    )
    assert updated.assignments == {"a": "alternative", "b": "base"}

    with pytest.raises(ValueError, match="unknown projects.*c"):
        subset_store.replace(
            MarkerPanelLibraryUpdate(
                panels=updated.panels,
                assignments={**updated.assignments, "c": panel.id},
            ),
            updated.revision,
            "csrf",
        )

    restored = MarkerPanelStore(path, lambda: {"a", "b"}).current("csrf")
    assert restored.assignments == {"a": "alternative", "b": "base"}


def _route_catalog(root: Path) -> ProjectCatalog:
    overlay_path = root / "transcripts.parquet"
    overlay_path.write_bytes(b"fixture")
    config = ProjectConfig.model_validate(
        {
            "project_id": "sample",
            "title": "Sample",
            "dataset_id": "dataset",
            "output_path": "output",
            "coordinate_extent": [0.0, 0.0, 20.0, 20.0],
            "rasters": [{"raster_id": "image", "path": "image.zarr"}],
            "overlays": [
                {
                    "overlay_id": "transcripts",
                    "path": "transcripts.parquet",
                    "format": "parquet",
                    "coordinate_columns_yx": ["y", "x"],
                    "value_column": "score",
                    "category_column": "gene",
                    "semantic_type": "transcripts",
                }
            ],
            "groups": [
                {
                    "group_id": "annotations",
                    "geometry_types": ["polygon"],
                    "editable": True,
                    "draft_path": "output/draft.geojson",
                    "export_path": "export.geojson",
                    "fields": [
                        {
                            "name": "annotation_kind",
                            "value_type": "str",
                            "choices": ["Cell", "Nucleus"],
                            "required": True,
                        },
                        {
                            "name": "cell_type",
                            "value_type": "str",
                            "choices": ["Alpha", "Beta"],
                        },
                        {
                            "name": "cell_type_candidates",
                            "value_type": "str",
                            "choices_from": "cell_type",
                            "multiple": True,
                        },
                        {"name": "parent_cell_id", "value_type": "str"},
                    ],
                }
            ],
            "annotation_profile": {"type": "cell_nucleus", "group_id": "annotations"},
        }
    )
    group_config = config.groups[0]
    overlay_config = config.overlays[0]
    project = AnnotationProject(
        config=config,
        manifest_path=root / "bruegel.toml",
        root=root,
        output_path=root / "output",
        rasters=(),
        overlays=(ResolvedOverlay(overlay_config, overlay_path),),
        expressions=(),
        groups=(
            ResolvedVectorGroup(
                group_config,
                root / "output/draft.geojson",
                None,
                root / "export.geojson",
                None,
            ),
        ),
    )
    return ProjectCatalog([project])


def test_routes_replace_library_and_analyze_current_unsaved_geojson(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRUEGEL_MARKER_PANELS_PATH", str(tmp_path / "shared/panels.json"))
    root = tmp_path / "project"
    root.mkdir()
    app = FastAPI()
    app.state.csrf_token = "csrf"
    register_annotation_assistance_routes(
        app,
        _route_catalog(root),
        lambda _overlay: (
            np.asarray([1.0, 2.0]),
            np.asarray([1.0, 2.0]),
            np.asarray(["A", "A"], dtype=object),
        ),
    )
    client = TestClient(app)
    initial = client.get("/api/v1/marker-panels").json()
    saved = client.put(
        "/api/v1/marker-panels",
        headers={"If-Match": initial["revision"]},
        json={
            "schema_version": 1,
            "panels": [
                {
                    "id": "panel",
                    "name": "Panel",
                    "entries": [
                        {
                            "cell_type": "Alpha",
                            "positive_genes": ["A"],
                            "negative_genes": [],
                        }
                    ],
                    "minimum_cell_transcripts": 1,
                    "minimum_positive_genes": 1,
                    "ambiguity_margin": 0.25,
                }
            ],
            "assignments": {"sample": "panel"},
        },
    )
    assert saved.status_code == 200, saved.text

    document = _collection(_feature("unsaved-cell", "Cell", _polygon(0, 0, 5, 5)))
    analyzed = client.post(
        "/api/v1/annotations/sample/assistance",
        json={
            "group_id": "annotations",
            "geojson": document,
            "document_version": 11,
            "overlay_id": "transcripts",
        },
    )
    assert analyzed.status_code == 200, analyzed.text
    body = analyzed.json()
    assert body["document_version"] == 11
    assert body["provenance"]["panel_source"] == "project_assignment"
    assert body["results"][0]["annotation_id"] == "unsaved-cell"
    assert body["results"][0]["best_supported_type"] == "Alpha"
    structural = client.post(
        "/api/v1/annotations/sample/assistance",
        json={"group_id": "annotations", "geojson": document, "panel_id": None},
    )
    assert structural.status_code == 200
    assert structural.json()["provenance"]["panel_source"] == "none"
    assert structural.json()["results"][0]["suggestion_state"] == "no_panel"
    before_library = client.get("/api/v1/marker-panels").json()
    inline_panel = {
        "id": "current-view",
        "name": "Current transcript groups",
        "minimum_cell_transcripts": 1,
        "entries": [{"cell_type": "Beta", "positive_genes": ["A"]}],
    }
    request = {
        "group_id": "annotations",
        "geojson": document,
        "current_view_panel": inline_panel,
    }
    current = client.post("/api/v1/annotations/sample/assistance", json=request)
    assert current.status_code == 200, current.text
    assert current.json()["results"][0]["best_supported_type"] == "Beta"
    assert current.json()["provenance"]["panel_source"] == "current_view"
    revision = current.json()["panel_revision"]
    assert revision != before_library["revision"]
    assert (
        client.post("/api/v1/annotations/sample/assistance", json=request).json()["panel_revision"]
        == revision
    )
    inline_panel["entries"][0]["positive_genes"] = ["B"]
    changed = client.post("/api/v1/annotations/sample/assistance", json=request)
    assert changed.json()["panel_revision"] != revision
    assert changed.json()["results"][0]["best_supported_type"] is None
    assert client.get("/api/v1/marker-panels").json() == before_library
    assert not (root / "output/draft.geojson").exists()
