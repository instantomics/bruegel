"""Bruegel inside a host (ALN): projects the host made, a guard, and a frame of its pages."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request
from test_annotation_backend import EMPTY, _write_project

from bruegel.annotation_projects import project_from_config
from bruegel.annotation_server import create_annotation_app, guarded_request


class _Catalog:
    """A host's catalog: the projects it made, by id."""

    def __init__(self, projects):
        self.projects = {project.project_id: project for project in projects}

    def get(self, project_id):
        return self.projects[project_id]

    def refresh(self):
        pass

    def __iter__(self):
        return iter(self.projects.values())

    def __len__(self):
        return len(self.projects)


def _host_project(root: Path, project_id: str = "sample"):
    root.mkdir(parents=True, exist_ok=True)
    _write_project(root)
    config = tomllib.loads((root / "bruegel.toml").read_text(encoding="utf-8"))["projects"][0]
    (root / "bruegel.toml").unlink()  # the host keeps no manifest on disk
    return project_from_config({**config, "project_id": project_id}, root)


def _request(method: str, path: str, root_path: str = "") -> Request:
    return Request({"type": "http", "method": method, "path": root_path + path,
                    "root_path": root_path, "headers": [], "query_string": b""})


def test_a_project_from_the_host_is_served_without_a_manifest(tmp_path: Path) -> None:
    project = _host_project(tmp_path)
    assert project.root == tmp_path.resolve()
    assert not project.manifest_path.is_file()
    client = TestClient(create_annotation_app(catalog=_Catalog([project])))
    descriptor = client.get("/api/v1/annotations/sample")
    assert descriptor.status_code == 200
    assert client.get("/api/v1/annotations/sample/rasters/histology/0/0/0.jpg").status_code == 200


def test_the_guard_decides_who_reads_which_project(tmp_path: Path) -> None:
    seen = _host_project(tmp_path / "a", "seen")
    hidden = _host_project(tmp_path / "b", "hidden")
    calls = []

    def guard(request, project_id, action):
        calls.append((project_id, action))
        return project_id != "hidden" and action == "read"

    client = TestClient(create_annotation_app(catalog=_Catalog([seen, hidden]), guard=guard))
    listed = client.get("/api/v1/annotations").json()["projects"]
    assert [row["project_id"] for row in listed] == ["seen"]
    assert client.get("/api/v1/annotations/seen").status_code == 200
    refused = client.get("/api/v1/annotations/hidden")
    assert refused.status_code == 403
    assert refused.json()["error"]["code"] == "forbidden"
    assert client.get("/api/v1/annotations/hidden/rasters/histology/0/0/0.jpg").status_code == 403
    assert client.get("/annotations/hidden/").status_code == 403

    token = client.get("/api/v1/annotations").json()["csrf_token"]
    put = client.put(
        "/api/v1/annotations/seen/groups/regions",
        json={"geojson": EMPTY},
        headers={"X-Bruegel-CSRF": token},
    )
    assert put.status_code == 403
    assert ("seen", "write") in calls


@pytest.mark.parametrize(
    ("method", "path", "expected"),
    [
        ("GET", "/api/v1/annotations", (None, "read")),
        ("GET", "/api/v1/annotations/CAW010/rasters/histology/0/0/0.jpg", ("CAW010", "read")),
        ("GET", "/annotations/CAW010/", ("CAW010", "read")),
        ("PUT", "/api/v1/annotations/CAW010/groups/islands", ("CAW010", "write")),
        ("PATCH", "/api/v1/annotations/CAW010/groups/islands", ("CAW010", "write")),
        ("POST", "/api/v1/annotations/CAW010/groups/islands/export", ("CAW010", "write")),
        ("POST", "/api/v1/annotations/CAW010/overlays/tx/transcript-enrichment",
         ("CAW010", "read")),
        ("POST", "/api/v1/annotations/CAW010/assistance", ("CAW010", "read")),
        ("PUT", "/api/v1/panels/liver", (None, "write")),
        ("POST", "/api/v1/restart", (None, "write")),
        ("GET", "/assets/bruegel.js", (None, "read")),
    ],
)
def test_requests_are_read_unless_they_change_files(method, path, expected) -> None:
    assert guarded_request(_request(method, path)) == expected
    # mounted under a host's prefix, the same
    assert guarded_request(_request(method, path, "/api/spatial/bruegel")) == expected


def test_mounted_in_a_host_the_guard_sees_the_project(tmp_path: Path) -> None:
    project = _host_project(tmp_path)
    seen = []

    def guard(request, project_id, action):
        seen.append(project_id)
        return True

    host = FastAPI()
    host.mount("/api/spatial/bruegel", create_annotation_app(
        catalog=_Catalog([project]), guard=guard, allowed_hosts=["*"],
        proxy_prefix="/api/spatial/bruegel"))
    client = TestClient(host)
    assert client.get("/api/spatial/bruegel/api/v1/annotations/sample").status_code == 200
    assert seen[-1] == "sample"


def test_a_host_may_show_bruegel_in_a_frame_of_its_own_pages(tmp_path: Path) -> None:
    project = _host_project(tmp_path)
    alone = TestClient(create_annotation_app(catalog=_Catalog([project])))
    assert "frame-ancestors 'none'" in alone.get("/healthz").headers["content-security-policy"]
    framed = TestClient(create_annotation_app(catalog=_Catalog([project]),
                                              frame_ancestors="'self'"))
    for path in ("/healthz", "/api/v1/annotations/missing"):
        assert "frame-ancestors 'self'" in framed.get(path).headers["content-security-policy"]


def test_mounted_behind_a_stripped_prefix_its_links_follow_the_root_path(tmp_path: Path) -> None:
    """A host that takes /api off (ALN) and mounts Bruegel at /spatial/bruegel: the links in
    Bruegel's page and descriptors start with /api/spatial/bruegel; without /api, without."""
    project = _host_project(tmp_path)
    inner = FastAPI()
    inner.mount("/spatial/bruegel", create_annotation_app(
        catalog=_Catalog([project]), allowed_hosts=["*"], prefix_from_root_path=True))

    async def host(scope, receive, send):  # a host behind /api (ASGI: the path keeps it)
        if scope["type"] == "http" and scope["path"].startswith("/api/"):
            scope = {**scope, "root_path": "/api"}
        await inner(scope, receive, send)

    client = TestClient(host)
    page = client.get("/api/spatial/bruegel/annotations/sample/")
    assert page.status_code == 200
    assert "__BASE_PATH__" not in page.text
    tiles = client.get("/api/spatial/bruegel/api/v1/annotations/sample").json()
    assert tiles["rasters"][0]["tile_url"].startswith("/api/spatial/bruegel/api/v1/")
    direct = TestClient(inner).get("/spatial/bruegel/api/v1/annotations/sample").json()
    assert direct["rasters"][0]["tile_url"].startswith("/spatial/bruegel/api/v1/")


def test_a_hosts_store_sees_who_exports_and_drafts_live_apart(tmp_path: Path) -> None:
    """ALN keeps each person's drafts apart from the section's cache (output_root), and
    its store makes the export a commit of that person's (current_request)."""
    (tmp_path / "read").mkdir()
    _write_project(tmp_path / "read")
    config = tomllib.loads((tmp_path / "read" / "bruegel.toml").read_text())["projects"][0]
    (tmp_path / "read" / "bruegel.toml").unlink()
    group = {**config["groups"][0], "draft_path": "drafts/regions.geojson",
             "reviewed_path": "saved/regions.geojson", "export_path": "export/regions.geojson",
             "generated_initial_path": None}
    group = {k: v for k, v in group.items() if v is not None}
    people = tmp_path / "people" / "alice"
    project = project_from_config({**config, "groups": [group]}, tmp_path / "read",
                                  output_root=people)
    assert project.root == (tmp_path / "read").resolve()
    assert project.output_path == people.resolve()
    assert project.groups[0].draft_path == people.resolve() / "drafts" / "regions.geojson"
    assert project.rasters[0].path.is_relative_to(project.root)

    from bruegel.annotation_server import FilesystemGroupStore, current_request

    exported_by = []

    class HostStore(FilesystemGroupStore):
        def _stage_export(self, project, group, annotations):
            super()._stage_export(project, group, annotations)
            exported_by.append(current_request().headers.get("x-user"))

    client = TestClient(create_annotation_app(catalog=_Catalog([project]), store=HostStore()))
    url = "/api/v1/annotations/sample/groups/regions"
    csrf = client.get("/api/v1/annotations/sample").json()["csrf_token"]
    revision = client.get(url).json()["revision"]
    feature = {"type": "Feature", "id": "p1", "geometry": {"type": "Point",
               "coordinates": [12.0, 14.0]}, "properties": {
               "instance_id": "p1", "review_status": "reviewed", "confidence": 0.8,
               "source": "dataset-1"}}
    put = client.put(url, json={"geojson": {"type": "FeatureCollection", "features": [feature]}},
                     headers={"If-Match": f'"{revision}"', "X-Bruegel-CSRF": csrf})
    assert put.status_code == 200, put.text
    assert (people / "drafts" / "regions.geojson").is_file()
    assert not (tmp_path / "read" / "drafts").exists()
    done = client.post(url + "/export", headers={
        "If-Match": f'"{put.json()["revision"]}"', "X-Bruegel-CSRF": csrf, "X-User": "alice"})
    assert done.status_code == 200, done.text
    assert exported_by == ["alice"]
    assert (people / "export" / "regions.geojson").is_file()


def test_a_host_chooses_the_mode_a_project_opens_in(tmp_path: Path) -> None:
    project = _host_project(tmp_path)
    plain = TestClient(create_annotation_app(catalog=_Catalog([project])))
    assert plain.get("/api/v1/annotations/sample").json()["default_mode"] is None
    aln = TestClient(create_annotation_app(catalog=_Catalog([project]),
                                           default_mode="exploration"))
    assert aln.get("/api/v1/annotations/sample").json()["default_mode"] == "exploration"


def test_a_host_words_the_export_button(tmp_path: Path) -> None:
    project = _host_project(tmp_path)
    plain = TestClient(create_annotation_app(catalog=_Catalog([project])))
    assert plain.get("/api/v1/annotations/sample").json()["export_label"] is None
    aln = TestClient(create_annotation_app(catalog=_Catalog([project]),
                                           export_label="Save to experiment"))
    described = aln.get("/api/v1/annotations/sample").json()
    assert described["export_label"] == "Save to experiment"
    assert described["default_mode"] is None


def test_the_stylesheets_links_follow_a_hosts_prefix() -> None:
    """A host rewrites the page's links to the assets, not those in the stylesheet: its
    fonts must be named beside it, or they are fetched outside the host's mount."""
    from importlib.resources import files

    sheets = [p for p in files("bruegel.web").joinpath("assets").iterdir() if p.name.endswith(".css")]
    assert sheets
    for sheet in sheets:
        assert "url(/" not in sheet.read_text(), sheet.name
