from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from bruegel.annotation_server import create_annotation_app
from bruegel.project_management import (
    ProjectManagementPutRequest,
    ProjectMetadataStore,
    project_metadata_path,
    register_project_management_routes,
)


def _payload(**updates):
    payload = {
        "schema_version": 1,
        "collections": [{"id": "priority", "name": "Priority", "color": "#2463a8"}],
        "label_definitions": [
            {
                "id": "status",
                "name": "Status",
                "type": "single_choice",
                "choices": ["Ready", "Blocked"],
            },
            {"id": "score", "name": "Score", "type": "number", "choices": []},
            {"id": "reviewed", "name": "Reviewed", "type": "boolean", "choices": []},
        ],
        "assignments": {
            "sample": {
                "collection_ids": ["priority"],
                "labels": {"status": "Ready", "score": 2.5, "reviewed": True},
            }
        },
    }
    payload.update(updates)
    return payload


def _client(path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("BRUEGEL_PROJECT_METADATA_PATH", str(path))
    app = FastAPI()
    app.state.csrf_token = "csrf-token"
    catalog = [SimpleNamespace(project_id="sample"), SimpleNamespace(project_id="other")]
    register_project_management_routes(app, catalog)
    return TestClient(app)


@pytest.mark.parametrize(
    ("label", "value", "message"),
    [
        (
            {"id": "kind", "name": "Kind", "type": "single_choice", "choices": ["A"]},
            "B",
            "configured choices",
        ),
        (
            {"id": "kind", "name": "Kind", "type": "multi_choice", "choices": ["A"]},
            ["A", "A"],
            "must be unique",
        ),
        (
            {"id": "kind", "name": "Kind", "type": "number", "choices": []},
            True,
            "finite number",
        ),
        (
            {"id": "kind", "name": "Kind", "type": "boolean", "choices": []},
            "yes",
            "true or false",
        ),
        (
            {"id": "kind", "name": "Kind", "type": "text", "choices": []},
            ["not", "text"],
            "must be text",
        ),
    ],
)
def test_typed_assignment_validation(
    label: dict, value: object, message: str, tmp_path: Path
) -> None:
    payload = ProjectManagementPutRequest.model_validate(
        {
            "collections": [],
            "label_definitions": [label],
            "assignments": {"sample": {"labels": {"kind": value}}},
        }
    )
    store = ProjectMetadataStore(tmp_path / "metadata.json", lambda: {"sample"})
    with pytest.raises(ValueError, match=message):
        store.replace(payload, store.current("token").revision, "token")


def test_definition_and_project_references_are_validated(tmp_path: Path) -> None:
    store = ProjectMetadataStore(tmp_path / "metadata.json", lambda: {"sample"})
    revision = store.current("token").revision

    unknown_collection = _payload(
        assignments={"sample": {"collection_ids": ["missing"], "labels": {}}}
    )
    with pytest.raises(ValueError, match="unknown collections"):
        store.replace(
            ProjectManagementPutRequest.model_validate(unknown_collection), revision, "token"
        )

    unknown_project = _payload(assignments={"invented": {"collection_ids": [], "labels": {}}})
    with pytest.raises(ValueError, match="unknown projects"):
        store.replace(
            ProjectManagementPutRequest.model_validate(unknown_project), revision, "token"
        )

    unknown_label = _payload(assignments={"sample": {"labels": {"missing": "value"}}})
    with pytest.raises(ValueError, match="unknown labels"):
        store.replace(ProjectManagementPutRequest.model_validate(unknown_label), revision, "token")


def test_dormant_project_metadata_survives_subset_updates(tmp_path: Path) -> None:
    path = tmp_path / "metadata.json"
    full_store = ProjectMetadataStore(path, lambda: {"a", "b"})
    initial = full_store.current("token")
    first = ProjectManagementPutRequest.model_validate(
        _payload(
            assignments={
                "a": {
                    "collection_ids": ["priority"],
                    "labels": {"status": "Ready", "score": 1.0},
                },
                "b": {
                    "collection_ids": ["priority"],
                    "labels": {"status": "Blocked", "reviewed": True},
                },
            }
        )
    )
    full_store.replace(first, initial.revision, "token")

    subset_store = ProjectMetadataStore(path, lambda: {"a"})
    subset = subset_store.current("token")
    assert subset.assignments["b"].labels == {"status": "Blocked", "reviewed": True}
    update_data = subset.model_dump(exclude={"revision", "csrf_token"})
    update_data["assignments"]["a"]["labels"]["score"] = 3.5
    updated = subset_store.replace(
        ProjectManagementPutRequest.model_validate(update_data), subset.revision, "token"
    )
    assert updated.assignments["b"] == subset.assignments["b"]

    unknown_data = updated.model_dump(exclude={"revision", "csrf_token"})
    unknown_data["assignments"]["c"] = {"collection_ids": [], "labels": {}}
    with pytest.raises(ValueError, match="unknown projects.*c"):
        subset_store.replace(
            ProjectManagementPutRequest.model_validate(unknown_data), updated.revision, "token"
        )

    restored = ProjectMetadataStore(path, lambda: {"a", "b"}).current("token")
    assert restored.assignments["a"].labels["score"] == 3.5
    assert restored.assignments["b"].labels == {"status": "Blocked", "reviewed": True}


def test_routes_persist_shared_metadata_and_reject_stale_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "isolated" / "project_metadata.json"
    client = _client(path, monkeypatch)
    initial = client.get("/api/v1/project-management")
    assert initial.status_code == 200
    assert initial.json()["assignments"] == {
        "other": {"collection_ids": [], "labels": {}},
        "sample": {"collection_ids": [], "labels": {}},
    }

    missing_revision = client.put("/api/v1/project-management", json=_payload())
    assert missing_revision.status_code == 428
    assert missing_revision.json()["error"]["code"] == "project_metadata_revision_required"

    headers = {
        "If-Match": initial.json()["revision"],
        "X-Bruegel-CSRF": "csrf-token",
    }
    saved = client.put("/api/v1/project-management", headers=headers, json=_payload())
    assert saved.status_code == 200
    assert saved.json()["assignments"]["sample"]["labels"]["score"] == 2.5
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 1

    reloaded = _client(path, monkeypatch).get("/api/v1/project-management")
    assert reloaded.json()["revision"] == saved.json()["revision"]
    assert reloaded.json()["collections"][0]["id"] == "priority"

    stale = client.put("/api/v1/project-management", headers=headers, json=_payload())
    assert stale.status_code == 412
    assert stale.json()["error"]["code"] == "project_metadata_changed"
    assert stale.json()["error"]["details"]["current_revision"] == saved.json()["revision"]


def test_metadata_path_uses_isolated_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "metadata.json"
    monkeypatch.setenv("BRUEGEL_PROJECT_METADATA_PATH", str(path))
    assert project_metadata_path() == path.resolve()


def test_routes_inherit_annotation_app_csrf_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRUEGEL_PROJECT_METADATA_PATH", str(tmp_path / "metadata.json"))
    catalog = [SimpleNamespace(project_id="sample")]
    app = create_annotation_app(catalog=catalog)  # type: ignore[arg-type]
    client = TestClient(app)
    current = client.get("/api/v1/project-management").json()
    payload = {
        "schema_version": 1,
        "collections": [],
        "label_definitions": [],
        "assignments": {},
    }

    rejected = client.put(
        "/api/v1/project-management",
        headers={"If-Match": current["revision"]},
        json=payload,
    )
    assert rejected.status_code == 403
    assert rejected.json()["error"]["code"] == "csrf_invalid"

    saved = client.put(
        "/api/v1/project-management",
        headers={
            "If-Match": current["revision"],
            "X-Bruegel-CSRF": current["csrf_token"],
        },
        json=payload,
    )
    assert saved.status_code == 200
