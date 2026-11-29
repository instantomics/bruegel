from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import zarr
from fastapi.testclient import TestClient
from shapely.geometry import Polygon

from bruegel.annotation_profiles import (
    reconcile_cell_nucleus_annotations,
    upgrade_legacy_cell_nucleus_annotations,
    validate_cell_nucleus_annotations,
)
from bruegel.annotation_projects import ManifestError, discover_annotation_projects
from bruegel.annotation_server import create_annotation_app
from bruegel.annotations import VectorAnnotation, normalize_polygon_annotations
from bruegel._zarr import create_array, open_group_v2


def _polygon(xmin: float, ymin: float, xmax: float, ymax: float) -> Polygon:
    return Polygon([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)])


def _annotation(
    identifier: str,
    kind: str,
    geometry: Polygon,
    *,
    cell_type: str | None = None,
    candidates: list[str] | None = None,
    parent: str | None = None,
    empty_region_type: str | None = None,
) -> VectorAnnotation:
    return VectorAnnotation(
        geometry,
        identifier,
        {
            "annotation_kind": kind,
            "cell_type": cell_type,
            "cell_type_candidates": candidates or [],
            "parent_cell_id": parent,
            "empty_region_type": empty_region_type,
        },
    )


def _write_profile_project(root: Path) -> None:
    raster_path = root / "image.ome.zarr"
    raster = open_group_v2(str(raster_path))
    create_array(raster, "0", data=np.zeros((1, 16, 16), dtype=np.uint8))
    raster.attrs["multiscales"] = [
        {
            "version": "0.4",
            "axes": [
                {"name": "c", "type": "channel"},
                {"name": "y", "type": "space"},
                {"name": "x", "type": "space"},
            ],
            "datasets": [{"path": "0"}],
        }
    ]
    (root / "bruegel.toml").write_text(
        """
schema_version = 1

[[projects]]
project_id = "profile"
title = "Cell and nucleus"
dataset_id = "sample"
output_path = "output/profile"
coordinate_extent = [0.0, 0.0, 16.0, 16.0]

[projects.annotation_profile]
type = "cell_nucleus"
group_id = "annotations"
nucleus_proposal_group_id = "cellpose_nuclei"

[[projects.rasters]]
raster_id = "image"
path = "image.ome.zarr"

[[projects.groups]]
group_id = "annotations"
geometry_types = ["polygon"]
editable = true
draft_path = "output/profile/draft.geojson"
export_path = "export.geojson"
reviewed_field = "annotation_kind"
reviewed_value = "reviewed"

[[projects.groups.fields]]
name = "annotation_kind"
value_type = "str"
choices = ["Cell", "Nucleus", "Empty", "Type region"]
required = true

[[projects.groups.fields]]
name = "cell_type"
value_type = "str"
choices = ["Alpha", "Beta", "Other"]

[[projects.groups.fields]]
name = "cell_type_candidates"
value_type = "str"
multiple = true
choices_from = "cell_type"
default = []

[[projects.groups.fields]]
name = "parent_cell_id"
value_type = "str"

[[projects.groups.fields]]
name = "empty_region_type"
value_type = "str"
choices = ["Vein", "Air", "Other"]

[[projects.groups]]
group_id = "cellpose_nuclei"
geometry_types = ["polygon"]
editable = false
reviewed_path = "output/profile/cellpose-nuclei.geojson"
visible = false

[projects.groups.fixed_properties]
annotation_kind = "Nucleus"
""".strip()
        + "\n",
        encoding="utf-8",
    )


def _feature(annotation: VectorAnnotation) -> dict:
    return {
        "type": "Feature",
        "id": annotation.instance_id,
        "geometry": {
            "type": "Polygon",
            "coordinates": [list(map(list, annotation.geometry.exterior.coords))],
        },
        "properties": {"instance_id": annotation.instance_id, **annotation.properties},
    }


def test_profile_manifest_resolves_choices_and_exposes_opt_in_descriptor(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    _write_profile_project(root)
    catalog = discover_annotation_projects([root])
    group = catalog.get("profile").group("annotations")
    assert group.config.fields[2].choices == ["Alpha", "Beta", "Other"]
    assert group.fields[2].multiple is True

    descriptor = TestClient(create_annotation_app(catalog=catalog)).get(
        "/api/v1/annotations/profile"
    )
    assert descriptor.status_code == 200
    body = descriptor.json()
    assert body["annotation_profile"] == {
        "type": "cell_nucleus",
        "group_id": "annotations",
        "nucleus_proposal_group_id": "cellpose_nuclei",
        "zone_group_id": None,
        "accept_nucleus_proposals_url": (
            "/api/v1/annotations/profile/groups/annotations/nucleus-proposals/accept"
        ),
    }
    assert body["groups"][0]["fields"][2]["multiple"] is True
    assert body["groups"][0]["fields"][2]["choices"] == ["Alpha", "Beta", "Other"]


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        ('choices_from = "missing"', "unknown field"),
        ('choices_from = "cell_type_candidates"', "itself"),
        ('choices_from = "parent_cell_id"', "earlier field"),
    ],
)
def test_manifest_rejects_invalid_choices_references(tmp_path: Path, replacement, message):
    root = tmp_path / "project"
    root.mkdir()
    _write_profile_project(root)
    manifest = root / "bruegel.toml"
    manifest.write_text(
        manifest.read_text().replace('choices_from = "cell_type"', replacement),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match=message):
        discover_annotation_projects([root])


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            lambda text: text.replace(
                'name = "cell_type_candidates"\nvalue_type = "str"',
                'name = "cell_type_candidates"\nvalue_type = "int"',
            ),
            "incompatible element type",
        ),
        (
            lambda text: text.replace(
                'name = "parent_cell_id"\nvalue_type = "str"',
                'name = "parent_cell_id"\nvalue_type = "str"\n'
                'choices_from = "cell_type_candidates"',
            ).replace('choices_from = "cell_type"', 'choices_from = "parent_cell_id"'),
            "must not be cyclic",
        ),
    ],
)
def test_manifest_rejects_incompatible_and_cyclic_choices_references(tmp_path: Path, edit, message):
    root = tmp_path / "project"
    root.mkdir()
    _write_profile_project(root)
    manifest = root / "bruegel.toml"
    manifest.write_text(edit(manifest.read_text()), encoding="utf-8")
    with pytest.raises(ManifestError, match=message):
        discover_annotation_projects([root])


def test_reconciliation_uses_nucleus_overlap_smallest_parent_and_syncs_classification():
    large = _annotation("large", "Cell", _polygon(0, 0, 10, 10), cell_type="Alpha")
    small = _annotation("small", "Cell", _polygon(0, 0, 6, 6), candidates=["Beta", "Other"])
    boundary = _annotation("boundary", "Nucleus", _polygon(0, 1, 1, 2), cell_type="Other")
    second = _annotation("second", "Nucleus", _polygon(2, 2, 3, 3))
    partial = _annotation("partial", "Nucleus", _polygon(9, 9, 11, 11), cell_type="Alpha")

    result = reconcile_cell_nucleus_annotations([large, small, boundary, second, partial])
    by_id = {item.instance_id: item for item in result.annotations}
    assert by_id["boundary"].properties["parent_cell_id"] == "small"
    assert by_id["second"].properties["parent_cell_id"] == "small"
    assert by_id["boundary"].properties["cell_type"] is None
    assert by_id["boundary"].properties["cell_type_candidates"] == ["Beta", "Other"]
    assert by_id["partial"].properties["parent_cell_id"] is None
    assert by_id["partial"].properties["cell_type"] == "Alpha"
    assert [item.nucleus_id for item in result.diagnostics] == ["boundary", "second"]
    assert result.diagnostics[0].containing_cell_ids == ("small", "large")
    validate_cell_nucleus_annotations(result.annotations)

    moved = tuple(
        _annotation(
            item.instance_id,
            item.properties["annotation_kind"],
            _polygon(12, 12, 13, 13) if item.instance_id == "boundary" else item.geometry,
            cell_type=item.properties.get("cell_type"),
            candidates=item.properties.get("cell_type_candidates"),
            parent=item.properties.get("parent_cell_id"),
        )
        for item in result.annotations
    )
    unpaired = reconcile_cell_nucleus_annotations(moved).annotations
    standalone = next(item for item in unpaired if item.instance_id == "boundary")
    assert standalone.properties["parent_cell_id"] is None
    assert standalone.properties["cell_type"] is None
    assert standalone.properties["cell_type_candidates"] == ["Beta", "Other"]
    validate_cell_nucleus_annotations(unpaired, final=True)


def test_reconciliation_and_validation_require_80_percent_nucleus_overlap():
    threshold_cell = _annotation("cell-80", "Cell", _polygon(0, 0, 10, 2))
    threshold_nucleus = _annotation("nucleus-80", "Nucleus", _polygon(2, 0, 12, 1))
    below_cell = _annotation("cell-79", "Cell", _polygon(20, 0, 30, 2))
    below_nucleus = _annotation("nucleus-79", "Nucleus", _polygon(22.1, 0, 32.1, 1))

    reconciled = reconcile_cell_nucleus_annotations(
        [threshold_cell, threshold_nucleus, below_cell, below_nucleus]
    ).annotations
    by_id = {item.instance_id: item for item in reconciled}
    assert by_id["nucleus-80"].properties["parent_cell_id"] == "cell-80"
    assert by_id["nucleus-79"].properties["parent_cell_id"] is None
    validate_cell_nucleus_annotations(reconciled)

    invalid_parent = _annotation("nucleus-79", "Nucleus", below_nucleus.geometry, parent="cell-79")
    with pytest.raises(ValueError, match="overlaps less than 80%"):
        validate_cell_nucleus_annotations([below_cell, invalid_parent])


def test_empty_regions_require_a_subtype_and_cannot_imply_cell_identity():
    empty = _annotation(
        "vein",
        "Empty",
        _polygon(0, 0, 4, 4),
        cell_type="Alpha",
        candidates=["Beta"],
        parent="cell",
        empty_region_type="Vein",
    )
    reconciled = reconcile_cell_nucleus_annotations([empty]).annotations
    assert reconciled[0].properties == {
        "annotation_kind": "Empty",
        "cell_type": None,
        "cell_type_candidates": [],
        "parent_cell_id": None,
        "empty_region_type": "Vein",
    }
    validate_cell_nucleus_annotations(reconciled, final=True)

    missing_subtype = _annotation("gap", "Empty", _polygon(5, 5, 6, 6))
    with pytest.raises(ValueError, match="requires empty_region_type"):
        validate_cell_nucleus_annotations([missing_subtype])


def test_profile_invariants_reject_primary_candidate_overlap_and_tie_break_by_id():
    cell_b = _annotation("cell-b", "Cell", _polygon(0, 0, 5, 5), cell_type="Alpha")
    cell_a = _annotation("cell-a", "Cell", _polygon(0, 0, 5, 5), cell_type="Alpha")
    nucleus = _annotation("nucleus", "Nucleus", _polygon(1, 1, 2, 2))
    result = reconcile_cell_nucleus_annotations([cell_b, nucleus, cell_a])
    paired = next(item for item in result.annotations if item.instance_id == "nucleus")
    assert paired.properties["parent_cell_id"] == "cell-a"

    invalid = _annotation(
        "invalid", "Cell", _polygon(6, 6, 8, 8), cell_type="Beta", candidates=["Beta"]
    )
    with pytest.raises(ValueError, match="cannot also be a candidate"):
        validate_cell_nucleus_annotations([invalid])


def test_legacy_profile_upgrade_preserves_geometry_without_guessing_missing_roles():
    old_cell = VectorAnnotation(
        _polygon(0, 0, 5, 5),
        "cell",
        {
            "annotation_kind": "Cell without visible nucleus",
            "cell_type": "Uncertain",
            "review_status": "draft",
        },
    )
    unclassified = VectorAnnotation(
        _polygon(6, 0, 10, 5),
        "unclassified",
        {"annotation_kind": None, "cell_type": "Uncertain", "review_status": "draft"},
    )

    upgraded = upgrade_legacy_cell_nucleus_annotations([old_cell, unclassified])

    assert upgraded[0].properties == {
        "annotation_kind": "Cell",
        "cell_type": None,
        "cell_type_candidates": [],
        "parent_cell_id": None,
        "empty_region_type": None,
    }
    assert upgraded[1].properties == {
        "annotation_kind": None,
        "cell_type": None,
        "cell_type_candidates": [],
        "parent_cell_id": None,
        "empty_region_type": None,
    }

    known = VectorAnnotation(
        _polygon(11, 0, 15, 5),
        "known",
        {
            "annotation_kind": None,
            "cell_type": "Alpha",
            "cell_type_candidates": ["Beta"],
        },
    )
    reconciled = reconcile_cell_nucleus_annotations(
        upgrade_legacy_cell_nucleus_annotations([known])
    ).annotations[0]
    assert reconciled.properties["cell_type"] == "Alpha"
    assert reconciled.properties["cell_type_candidates"] == ["Beta"]


def test_profile_server_allows_drafts_enforces_final_cells_and_preserves_failed_export(
    tmp_path: Path,
):
    root = tmp_path / "project"
    root.mkdir()
    _write_profile_project(root)
    client = TestClient(create_annotation_app(catalog=discover_annotation_projects([root])))
    url = "/api/v1/annotations/profile/groups/annotations"
    current = client.get(url).json()
    csrf = client.get("/api/v1/annotations/profile").json()["csrf_token"]
    empty_export = client.post(
        url + "/export",
        headers={
            "If-Match": f'"{current["revision"]}"',
            "X-Bruegel-CSRF": csrf,
        },
    )
    assert empty_export.status_code == 422
    assert "contains no accepted annotations" in empty_export.json()["error"]["message"]
    cell = _annotation("cell", "Cell", _polygon(0, 0, 8, 8))
    outer = _annotation("outer", "Cell", _polygon(0, 0, 9, 9), cell_type="Alpha")
    nucleus = _annotation("nucleus", "Nucleus", _polygon(1, 1, 2, 2), cell_type="Other")
    standalone = _annotation("standalone", "Nucleus", _polygon(10, 10, 11, 11))
    payload = {
        "type": "FeatureCollection",
        "features": [_feature(cell), _feature(outer), _feature(nucleus), _feature(standalone)],
    }
    saved = client.put(
        url,
        json={"geojson": payload},
        headers={"If-Match": f'"{current["revision"]}"', "X-Bruegel-CSRF": csrf},
    )
    assert saved.status_code == 200
    saved_by_id = {item["id"]: item for item in saved.json()["geojson"]["features"]}
    assert saved_by_id["nucleus"]["properties"]["parent_cell_id"] == "cell"
    assert saved_by_id["nucleus"]["properties"]["cell_type"] is None
    assert saved.json()["diagnostics"] == [
        {
            "code": "multiple_containing_cells",
            "nucleus_id": "nucleus",
            "parent_cell_id": "cell",
            "containing_cell_ids": ["cell", "outer"],
        }
    ]

    destination = root / "export.geojson"
    destination.write_bytes(b'{"previous":true}\n')
    failed = client.post(
        url + "/export",
        headers={
            "If-Match": f'"{saved.json()["revision"]}"',
            "X-Bruegel-CSRF": csrf,
        },
    )
    assert failed.status_code == 422
    assert "requires a primary cell_type or candidate" in failed.json()["error"]["message"]
    assert destination.read_bytes() == b'{"previous":true}\n'

    payload = saved.json()["geojson"]
    saved_cell = next(item for item in payload["features"] if item["id"] == "cell")
    saved_cell["properties"]["cell_type_candidates"] = ["Beta"]
    # Exports make same-kind shapes disjoint, so a cell nested in another cannot be exported.
    payload["features"] = [item for item in payload["features"] if item["id"] != "outer"]
    classified = client.put(
        url,
        json={"geojson": payload},
        headers={
            "If-Match": f'"{saved.json()["revision"]}"',
            "X-Bruegel-CSRF": csrf,
        },
    )
    assert classified.status_code == 200
    exported = client.post(
        url + "/export",
        headers={
            "If-Match": f'"{classified.json()["revision"]}"',
            "X-Bruegel-CSRF": csrf,
        },
    )
    assert exported.status_code == 200
    assert exported.json()["exported_features"] == 3
    final = json.loads(destination.read_text())
    final_by_id = {item["id"]: item for item in final["features"]}
    assert final_by_id["nucleus"]["properties"]["cell_type_candidates"] == ["Beta"]
    assert final_by_id["standalone"]["properties"]["parent_cell_id"] is None


def test_type_region_roundtrip_export_and_conversion_never_claim_nuclei(tmp_path: Path):
    _write_profile_project(tmp_path)
    client = TestClient(create_annotation_app([tmp_path]))
    url = "/api/v1/annotations/profile/groups/annotations"
    csrf = client.get("/api/v1/annotations/profile").json()["csrf_token"]
    revision = client.get(url).json()["revision"]
    annotations = [
        _annotation("region", "Type region", _polygon(0, 0, 12, 12), cell_type="Alpha"),
        _annotation("region-overlap", "Type region", _polygon(1, 1, 11, 11), cell_type="Alpha"),
        _annotation("nucleus", "Nucleus", _polygon(3, 3, 4, 4), cell_type="Beta"),
    ]
    payload = {"type": "FeatureCollection", "features": [_feature(item) for item in annotations]}
    normalized = normalize_polygon_annotations(payload, [0, 0, 16, 16])
    assert not normalized.changed_feature_ids
    saved = client.put(
        url, json={"geojson": payload}, headers={"If-Match": revision, "X-Bruegel-CSRF": csrf}
    )
    assert saved.status_code == 200
    properties = {item["id"]: item["properties"] for item in saved.json()["geojson"]["features"]}
    assert properties["region"]["cell_type"] == "Alpha"
    assert properties["nucleus"]["parent_cell_id"] is None
    assert properties["nucleus"]["cell_type"] == "Beta"
    exported = client.post(
        url + "/export", headers={"If-Match": saved.json()["revision"], "X-Bruegel-CSRF": csrf}
    )
    assert exported.status_code == 200
    exported_features = json.loads((tmp_path / "export.geojson").read_text())["features"]
    assert (
        next(item for item in exported_features if item["id"] == "region")["properties"][
            "annotation_kind"
        ]
        == "Type region"
    )
    # Explicit reclassification into a cell establishes a link; changing back releases it.
    payload = saved.json()["geojson"]
    next(item for item in payload["features"] if item["id"] == "region")["properties"][
        "annotation_kind"
    ] = "Cell"
    linked = client.put(
        url,
        json={"geojson": payload},
        headers={"If-Match": saved.json()["revision"], "X-Bruegel-CSRF": csrf},
    )
    assert linked.status_code == 200
    assert (
        next(item for item in linked.json()["geojson"]["features"] if item["id"] == "nucleus")[
            "properties"
        ]["parent_cell_id"]
        == "region"
    )
    payload = linked.json()["geojson"]
    next(item for item in payload["features"] if item["id"] == "region")["properties"][
        "annotation_kind"
    ] = "Type region"
    detached = client.put(
        url,
        json={"geojson": payload},
        headers={"If-Match": linked.json()["revision"], "X-Bruegel-CSRF": csrf},
    )
    assert detached.status_code == 200
    reloaded = client.get(url).json()["geojson"]["features"]
    assert (
        next(item for item in reloaded if item["id"] == "region")["properties"]["cell_type"]
        == "Alpha"
    )
    assert (
        next(item for item in reloaded if item["id"] == "nucleus")["properties"]["parent_cell_id"]
        is None
    )


def test_profile_accepts_viewport_proposals_without_filling_occupied_cells(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    _write_profile_project(root)
    proposals = [
        _annotation("occupied", "Nucleus", _polygon(4, 4, 5, 5)),
        _annotation("overlap", "Nucleus", _polygon(1, 1, 2, 2)),
        _annotation("empty-cell", "Nucleus", _polygon(10, 1, 11, 2)),
        _annotation("standalone", "Nucleus", _polygon(6, 10, 7, 11)),
        _annotation("outside", "Nucleus", _polygon(14, 14, 15, 15)),
    ]
    proposal_path = root / "output/profile/cellpose-nuclei.geojson"
    proposal_path.parent.mkdir(parents=True)
    proposal_path.write_text(
        json.dumps(
            {"type": "FeatureCollection", "features": [_feature(item) for item in proposals]}
        ),
        encoding="utf-8",
    )

    client = TestClient(create_annotation_app(catalog=discover_annotation_projects([root])))
    url = "/api/v1/annotations/profile/groups/annotations"
    current = client.get(url).json()
    proposal_group = client.get("/api/v1/annotations/profile/groups/cellpose_nuclei").json()
    csrf = client.get("/api/v1/annotations/profile").json()["csrf_token"]
    initial = [
        _annotation("occupied-cell", "Cell", _polygon(0, 0, 8, 8), cell_type="Alpha"),
        _annotation("existing", "Nucleus", _polygon(1, 1, 2, 2)),
        _annotation("empty", "Cell", _polygon(8, 0, 13, 6), cell_type="Beta"),
        _annotation(
            "vein",
            "Empty",
            _polygon(5, 9, 8, 12),
            empty_region_type="Vein",
        ),
    ]
    saved = client.put(
        url,
        json={
            "geojson": {
                "type": "FeatureCollection",
                "features": [_feature(item) for item in initial],
            }
        },
        headers={"If-Match": current["revision"], "X-Bruegel-CSRF": csrf},
    )
    accepted = client.post(
        url + "/nucleus-proposals/accept",
        json={
            "proposal_revision": proposal_group["revision"],
            "viewport_extent": [0.0, 0.0, 14.0, 14.0],
        },
        headers={"If-Match": saved.json()["revision"], "X-Bruegel-CSRF": csrf},
    )

    assert accepted.status_code == 200, accepted.text
    assert {
        key: accepted.json()[key]
        for key in (
            "added",
            "skipped_occupied",
            "skipped_overlap",
            "skipped_empty",
            "skipped_outside_viewport",
        )
    } == {
        "added": 1,
        "skipped_occupied": 1,
        "skipped_overlap": 1,
        "skipped_empty": 1,
        "skipped_outside_viewport": 1,
    }
    nuclei = [
        item
        for item in accepted.json()["geojson"]["features"]
        if item["properties"]["annotation_kind"] == "Nucleus"
    ]
    assert len(nuclei) == 2
    assert {
        item["properties"]["parent_cell_id"] for item in nuclei if item["id"] != "existing"
    } == {"empty"}


def test_profile_accepts_only_selected_proposals_with_existing_safety_filters(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    _write_profile_project(root)
    proposals = [
        _annotation("occupied", "Nucleus", _polygon(4, 4, 5, 5)),
        _annotation("edge", "Nucleus", _polygon(14, 14, 15, 15)),
        _annotation("unselected", "Nucleus", _polygon(10, 10, 11, 11)),
    ]
    proposal_path = root / "output/profile/cellpose-nuclei.geojson"
    proposal_path.parent.mkdir(parents=True)
    proposal_path.write_text(
        json.dumps(
            {"type": "FeatureCollection", "features": [_feature(item) for item in proposals]}
        ),
        encoding="utf-8",
    )

    client = TestClient(create_annotation_app(catalog=discover_annotation_projects([root])))
    url = "/api/v1/annotations/profile/groups/annotations"
    current = client.get(url).json()
    proposal_group = client.get("/api/v1/annotations/profile/groups/cellpose_nuclei").json()
    csrf = client.get("/api/v1/annotations/profile").json()["csrf_token"]
    saved = client.put(
        url,
        json={
            "geojson": {
                "type": "FeatureCollection",
                "features": [
                    _feature(
                        _annotation(
                            "occupied-cell", "Cell", _polygon(0, 0, 8, 8), cell_type="Alpha"
                        )
                    ),
                    _feature(_annotation("existing", "Nucleus", _polygon(1, 1, 2, 2))),
                ],
            }
        },
        headers={"If-Match": current["revision"], "X-Bruegel-CSRF": csrf},
    )

    occupied = client.post(
        url + "/nucleus-proposals/accept",
        json={
            "proposal_revision": proposal_group["revision"],
            "viewport_extent": [0.0, 0.0, 8.0, 8.0],
            "proposal_instance_ids": ["occupied"],
        },
        headers={"If-Match": saved.json()["revision"], "X-Bruegel-CSRF": csrf},
    )
    assert occupied.status_code == 200, occupied.text
    assert occupied.json()["added"] == 0
    assert occupied.json()["skipped_occupied"] == 1
    assert occupied.json()["skipped_outside_viewport"] == 0

    accepted = client.post(
        url + "/nucleus-proposals/accept",
        json={
            "proposal_revision": proposal_group["revision"],
            "viewport_extent": [0.0, 0.0, 16.0, 16.0],
            "proposal_instance_ids": ["edge"],
        },
        headers={"If-Match": occupied.json()["revision"], "X-Bruegel-CSRF": csrf},
    )
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["added"] == 1
    assert accepted.json()["skipped_outside_viewport"] == 0
    nuclei = [
        item
        for item in accepted.json()["geojson"]["features"]
        if item["properties"]["annotation_kind"] == "Nucleus"
    ]
    assert len(nuclei) == 2
    added = next(item for item in nuclei if item["id"] != "existing")
    assert added["geometry"] == _feature(proposals[1])["geometry"]


def test_profile_proposal_transfer_tolerates_minor_nucleus_overlap(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    _write_profile_project(root)
    proposals = [
        _annotation("touching", "Nucleus", _polygon(2, 1, 3, 2)),
        _annotation("minor", "Nucleus", _polygon(1.95, 4, 2.95, 5)),
        _annotation("substantial", "Nucleus", _polygon(1.4, 7, 2.4, 8)),
    ]
    proposal_path = root / "output/profile/cellpose-nuclei.geojson"
    proposal_path.parent.mkdir(parents=True)
    proposal_path.write_text(
        json.dumps(
            {"type": "FeatureCollection", "features": [_feature(item) for item in proposals]}
        ),
        encoding="utf-8",
    )

    client = TestClient(create_annotation_app(catalog=discover_annotation_projects([root])))
    url = "/api/v1/annotations/profile/groups/annotations"
    current = client.get(url).json()
    proposal_group = client.get("/api/v1/annotations/profile/groups/cellpose_nuclei").json()
    csrf = client.get("/api/v1/annotations/profile").json()["csrf_token"]
    saved = client.put(
        url,
        json={
            "geojson": {
                "type": "FeatureCollection",
                "features": [
                    _feature(_annotation("existing-touch", "Nucleus", _polygon(1, 1, 2, 2))),
                    _feature(_annotation("existing-minor", "Nucleus", _polygon(1, 4, 2, 5))),
                    _feature(_annotation("existing-substantial", "Nucleus", _polygon(1, 7, 2, 8))),
                ],
            }
        },
        headers={"If-Match": current["revision"], "X-Bruegel-CSRF": csrf},
    )

    accepted = client.post(
        url + "/nucleus-proposals/accept",
        json={
            "proposal_revision": proposal_group["revision"],
            "viewport_extent": [0.0, 0.0, 16.0, 16.0],
        },
        headers={"If-Match": saved.json()["revision"], "X-Bruegel-CSRF": csrf},
    )

    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["added"] == 2
    assert accepted.json()["skipped_overlap"] == 1
    transferred_y = {
        item["geometry"]["coordinates"][0][0][1]
        for item in accepted.json()["geojson"]["features"]
        if item["id"].startswith("annotation-")
    }
    assert transferred_y == {1.0, 4.0}


def test_profile_rejects_unknown_selected_proposal_ids_atomically(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    _write_profile_project(root)
    proposal_path = root / "output/profile/cellpose-nuclei.geojson"
    proposal_path.parent.mkdir(parents=True)
    proposal_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [_feature(_annotation("known", "Nucleus", _polygon(1, 1, 2, 2)))],
            }
        ),
        encoding="utf-8",
    )
    client = TestClient(create_annotation_app(catalog=discover_annotation_projects([root])))
    url = "/api/v1/annotations/profile/groups/annotations"
    current = client.get(url).json()
    proposal_group = client.get("/api/v1/annotations/profile/groups/cellpose_nuclei").json()
    csrf = client.get("/api/v1/annotations/profile").json()["csrf_token"]

    response = client.post(
        url + "/nucleus-proposals/accept",
        json={
            "proposal_revision": proposal_group["revision"],
            "viewport_extent": [0.0, 0.0, 16.0, 16.0],
            "proposal_instance_ids": ["known", "missing"],
        },
        headers={"If-Match": current["revision"], "X-Bruegel-CSRF": csrf},
    )

    assert response.status_code == 422
    assert response.json()["error"] == {
        "code": "nucleus_proposal_ids_unknown",
        "message": "Unknown nucleus proposal instance IDs were requested.",
        "details": {"unknown_proposal_instance_ids": ["missing"]},
    }
    assert not (root / "output/profile/draft.geojson").exists()
    assert client.get(url).json()["origin"] == "empty"


def test_noop_proposal_acceptance_does_not_create_a_draft(tmp_path: Path):
    root = tmp_path / "project"
    root.mkdir()
    _write_profile_project(root)
    proposal_path = root / "output/profile/cellpose-nuclei.geojson"
    proposal_path.parent.mkdir(parents=True)
    proposal_path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [_feature(_annotation("outside", "Nucleus", _polygon(10, 10, 11, 11)))],
            }
        ),
        encoding="utf-8",
    )
    client = TestClient(create_annotation_app([root]))
    url = "/api/v1/annotations/profile/groups/annotations"
    current = client.get(url).json()
    proposal_group = client.get("/api/v1/annotations/profile/groups/cellpose_nuclei").json()
    csrf = client.get("/api/v1/annotations/profile").json()["csrf_token"]

    response = client.post(
        url + "/nucleus-proposals/accept",
        json={
            "proposal_revision": proposal_group["revision"],
            "viewport_extent": [0.0, 0.0, 2.0, 2.0],
        },
        headers={"If-Match": current["revision"], "X-Bruegel-CSRF": csrf},
    )

    assert response.status_code == 200
    assert response.json()["added"] == 0
    assert not (root / "output/profile/draft.geojson").exists()
    assert client.get(url).json()["origin"] == "empty"


def test_change_saves_apply_by_id_and_return_every_feature_the_server_changed(tmp_path: Path):
    _write_profile_project(tmp_path)
    client = TestClient(create_annotation_app([tmp_path]))
    url = "/api/v1/annotations/profile/groups/annotations"
    csrf = client.get("/api/v1/annotations/profile").json()["csrf_token"]
    annotations = [
        _annotation("cell", "Cell", _polygon(0, 0, 10, 10), cell_type="Alpha"),
        _annotation("nucleus", "Nucleus", _polygon(3, 3, 6, 6), cell_type="Alpha"),
        _annotation("other", "Cell", _polygon(11, 11, 15, 15), cell_type="Alpha"),
    ]
    saved = client.put(
        url,
        json={
            "geojson": {"type": "FeatureCollection", "features": [_feature(a) for a in annotations]}
        },
        headers={"If-Match": client.get(url).json()["revision"], "X-Bruegel-CSRF": csrf},
    ).json()
    cell = next(item for item in saved["geojson"]["features"] if item["id"] == "cell")
    retyped = {**cell, "properties": {**cell["properties"], "cell_type": "Beta"}}

    changed = client.patch(
        url,
        json={"upsert": [retyped], "delete": ["other"]},
        headers={"If-Match": saved["revision"], "X-Bruegel-CSRF": csrf},
    )
    assert changed.status_code == 200
    body = changed.json()
    # The paired nucleus follows its cell's new type, so the reply includes it.
    assert [item["id"] for item in body["changed"]] == ["cell", "nucleus"]
    assert body["changed"][1]["properties"]["cell_type"] == "Beta"
    assert body["deleted"] == ["other"]
    # A fresh server reading the file agrees on the revision the save reported.
    assert (
        TestClient(create_annotation_app([tmp_path])).get(url).json()["revision"]
        == body["revision"]
    )

    stale = client.patch(
        url,
        json={"upsert": [retyped]},
        headers={"If-Match": saved["revision"], "X-Bruegel-CSRF": csrf},
    )
    assert stale.status_code == 412
    invalid = client.patch(
        url,
        json={
            "upsert": [{**cell, "properties": {**cell["properties"], "annotation_kind": "Bogus"}}]
        },
        headers={"If-Match": body["revision"], "X-Bruegel-CSRF": csrf},
    )
    assert invalid.status_code == 422
    assert "'cell'" in invalid.json()["error"]["message"]


def test_a_project_annotated_cell_by_cell_opens_in_annotation_for_a_host(tmp_path: Path):
    """A host opening projects in exploration still opens one with a profile in annotation:
    its tools, marker panels and suggestions are only there."""
    _write_profile_project(tmp_path)
    app = create_annotation_app([tmp_path], default_mode="exploration")
    client = TestClient(app)
    assert client.get("/api/v1/annotations/profile").json()["default_mode"] == "annotation"
