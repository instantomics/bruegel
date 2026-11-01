from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from bruegel.annotation_panels import register_panel_routes


class _Catalog(list):
    def refresh(self) -> None:
        pass


def _client(tmp_path: Path) -> tuple[TestClient, Path, Path]:
    kidney, liver = tmp_path / "kidney", tmp_path / "liver"
    catalog = _Catalog()
    for root, project_id in ((kidney, "kidney-field"), (liver, "liver-field")):
        root.mkdir()
        (root / "bruegel.toml").write_text("", encoding="utf-8")
        catalog.append(
            SimpleNamespace(
                project_id=project_id,
                root=root,
                manifest_path=root / "bruegel.toml",
                config=SimpleNamespace(title=project_id, annotation_profile=None),
            )
        )
    app = FastAPI()
    app.state.csrf_token = "csrf"
    register_panel_routes(app, catalog)
    return TestClient(app), kidney, liver


def test_panels_live_next_to_sources_and_reject_stale_edits(tmp_path: Path) -> None:
    client, kidney, liver = _client(tmp_path)
    panel = {
        "name": "Kidney broad",
        "projects": ["kidney-field"],
        "groups": [{"name": "T cells", "genes": ["CD3E"], "negative_genes": ["EPCAM"]}],
    }
    created = client.put("/api/v1/panels/kidney-broad", json={"panel": panel, "source": "kidney"})
    assert created.status_code == 200, created.text
    assert (kidney / "bruegel_panels/kidney-broad.toml").is_file()

    linked = client.get("/api/v1/annotations/kidney-field/panels").json()["panels"]
    assert [item["id"] for item in linked] == ["kidney-broad"]
    assert client.get("/api/v1/annotations/liver-field/panels").json()["panels"] == []

    # A second editor still holding the first revision must reload instead of overwriting.
    revision = created.json()["revision"]
    panel["groups"][0]["genes"] = ["CD3E", "TRAC"]
    edited = client.put(
        "/api/v1/panels/kidney-broad", json={"panel": panel}, headers={"If-Match": revision}
    )
    assert edited.status_code == 200, edited.text
    stale = client.put(
        "/api/v1/panels/kidney-broad", json={"panel": panel}, headers={"If-Match": revision}
    )
    assert stale.status_code == 412

    # Files edited outside Bruegel are served as they are now, without a restart.
    path = kidney / "bruegel_panels/kidney-broad.toml"
    path.write_text(path.read_text().replace('"TRAC"', '"TRBC1"'), encoding="utf-8")
    library = client.get("/api/v1/panels").json()
    assert library["panels"][0]["groups"][0]["genes"] == ["CD3E", "TRBC1"]
    assert {source["id"] for source in library["sources"]} == {"kidney", "liver"}

    # One ID must name one panel, whichever source repository it sits in.
    (liver / "bruegel_panels").mkdir()
    (liver / "bruegel_panels/kidney-broad.toml").write_text('name = "Copy"\n', encoding="utf-8")
    duplicate = client.get("/api/v1/panels")
    assert duplicate.status_code == 422
    assert duplicate.json()["error"]["code"] == "panel_duplicate"


def test_a_zone_follows_at_most_one_panel_per_project(tmp_path: Path) -> None:
    client, kidney, _ = _client(tmp_path)

    def put(panel_id: str, projects: list[str], zones: list[str]) -> object:
        panel = {"name": panel_id, "projects": projects, "zones": zones, "groups": []}
        return client.put(f"/api/v1/panels/{panel_id}", json={"panel": panel, "source": "kidney"})

    assert put("glomerulus", ["kidney-field"], ["Glomerulus"]).status_code == 200
    assert 'zones = ["Glomerulus"]' in (kidney / "bruegel_panels/glomerulus.toml").read_text()
    rejected = put("tubules", ["kidney-field"], ["Tubule", "Glomerulus"])
    assert rejected.status_code == 422
    assert rejected.json()["error"]["code"] == "panel_zone_conflict"
    # The same zone name may follow another panel in a project the first panel does not serve.
    assert put("liver-zones", ["liver-field"], ["Glomerulus"]).status_code == 200

    # A conflict written by hand blocks the project's panels and is listed for repair.
    (kidney / "bruegel_panels/tubules.toml").write_text(
        'name = "Tubules"\nprojects = ["kidney-field"]\nzones = ["Glomerulus"]\n', encoding="utf-8"
    )
    blocked = client.get("/api/v1/annotations/kidney-field/panels")
    assert blocked.status_code == 422
    assert blocked.json()["error"]["code"] == "panel_zone_conflict"
    library = client.get("/api/v1/panels").json()
    assert library["zone_conflicts"] == [
        {"project_id": "kidney-field", "zone": "Glomerulus", "panel_ids": ["glomerulus", "tubules"]}
    ]
    assert client.get("/api/v1/annotations/liver-field/panels").status_code == 200
