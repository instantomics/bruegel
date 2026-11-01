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
                config=SimpleNamespace(title=project_id),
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
