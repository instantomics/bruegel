from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zarr
from fastapi.testclient import TestClient
from PIL import Image

from bruegel.annotation_projects import discover_annotation_projects
from bruegel.annotation_server import create_annotation_app
from bruegel._zarr import create_array, open_group_v2

CSRF = {"X-Bruegel-CSRF": ""}
TILES = "/api/v1/annotations/zoned/overlays/transcripts/categories/0/0/0.png"


def _square(x0: float, y0: float, x1: float, y1: float) -> dict:
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def _zones(*zones: tuple[str, dict]) -> dict:
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": f"zone-{index}",
                "geometry": geometry,
                "properties": {"zone": zone},
            }
            for index, (zone, geometry) in enumerate(zones)
        ],
    }


def _write_project(root: Path) -> Path:
    raster = open_group_v2(str(root / "image.ome.zarr"))
    create_array(raster, "0", data=np.zeros((1, 64, 64), dtype=np.uint8))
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
    # One gene at three places: in a duct that lies inside the stroma, in stroma only, and outside.
    pq.write_table(
        pa.table(
            {
                "y": [10.0, 10.0, 50.0, 14.0],
                "x": [10.0, 30.0, 50.0, 14.0],
                "gene": ["TAGLN", "TAGLN", "TAGLN", "KRT5"],
            }
        ),
        root / "transcripts.parquet",
    )
    (root / "bruegel.toml").write_text(
        """
schema_version = 1

[[projects]]
project_id = "zoned"
title = "Zoned field"
dataset_id = "zoned"
output_path = "output"
coordinate_extent = [0.0, 0.0, 64.0, 64.0]
annotation_profile = { type = "cell_nucleus", group_id = "annotations", zone_group_id = "zones" }

[[projects.rasters]]
raster_id = "image"
path = "image.ome.zarr"

[[projects.overlays]]
overlay_id = "transcripts"
path = "transcripts.parquet"
format = "parquet"
coordinate_columns_yx = ["y", "x"]
value_column = "x"
category_column = "gene"
semantic_type = "transcripts"

[[projects.groups]]
group_id = "annotations"
geometry_types = ["polygon"]
editable = true
draft_path = "output/annotations.geojson"
export_path = "annotations.geojson"

[[projects.groups.fields]]
name = "annotation_kind"
value_type = "str"
choices = ["Cell", "Nucleus"]
required = true

[[projects.groups.fields]]
name = "cell_type"
value_type = "str"
choices = ["Myoepithelial cells", "Perivascular cells"]

[[projects.groups.fields]]
name = "cell_type_candidates"
value_type = "str"
multiple = true
choices_from = "cell_type"
default = []

[[projects.groups.fields]]
name = "parent_cell_id"
value_type = "str"

[[projects.groups]]
group_id = "zones"
geometry_types = ["polygon"]
editable = true
draft_path = "output/zones.geojson"
export_path = "zones.geojson"
generated_initial_path = "output/generated-zones.geojson"

[[projects.groups.fields]]
name = "zone"
value_type = "str"
choices = ["Duct", "Stroma"]
required = true
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return root / "output" / "zones.geojson"


def _client(tmp_path: Path) -> tuple[TestClient, Path]:
    zones = _write_project(tmp_path)
    app = create_annotation_app(catalog=discover_annotation_projects([tmp_path]))
    CSRF["X-Bruegel-CSRF"] = app.state.csrf_token
    return TestClient(app), zones


def test_each_transcript_takes_the_colour_of_its_smallest_zone(tmp_path: Path) -> None:
    client, zones = _client(tmp_path)
    zones.parent.mkdir()
    zones.write_text(
        json.dumps(_zones(("Stroma", _square(0, 0, 40, 40)), ("Duct", _square(5, 5, 15, 15)))),
        encoding="utf-8",
    )
    style = client.post(
        "/api/v1/annotations/zoned/overlays/transcripts/category-styles",
        json={
            "fallback": [{"gene": "TAGLN", "color": "#0000ff", "size": 2}],
            "zones": {
                "Duct": [{"gene": "TAGLN", "color": "#ff00ff", "size": 2}],
                # KRT5 is not in the stroma panel, so it is not drawn inside the duct either.
                "Stroma": [
                    {"gene": "TAGLN", "color": "#ff0000", "size": 2},
                    {"gene": "KRT5", "color": "#00ff00", "size": 2},
                ],
            },
        },
        headers=CSRF,
    )
    assert style.status_code == 200, style.text
    digest = style.json()["style"]

    tile = client.get(TILES, params={"style": digest})
    assert tile.status_code == 200, tile.text
    pixels = np.asarray(Image.open(io.BytesIO(tile.content)))
    assert pixels[10, 10, :3].tolist() == [255, 0, 255]
    assert pixels[10, 30, :3].tolist() == [255, 0, 0]
    assert pixels[50, 50, :3].tolist() == [0, 0, 255]
    assert pixels[14, 14, 3] == 0

    # Saved zone edits re-render without a new style.
    zones.write_text(json.dumps(_zones(("Stroma", _square(0, 0, 40, 40)))), encoding="utf-8")
    edited = client.get(TILES, params={"style": digest})
    assert edited.headers["etag"] != tile.headers["etag"]
    edited_pixels = np.asarray(Image.open(io.BytesIO(edited.content)))
    assert edited_pixels[10, 10, :3].tolist() == [255, 0, 0]
    assert edited_pixels[14, 14, :3].tolist() == [0, 255, 0]

    unknown = client.get(TILES, params={"style": "0" * 64})
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "annotation_overlay_style_unknown"


def test_cells_are_scored_against_the_panel_of_their_zone(tmp_path: Path) -> None:
    client, zones = _client(tmp_path)
    zones.parent.mkdir()
    zones.write_text(json.dumps(_zones(("Duct", _square(0, 0, 20, 20)))), encoding="utf-8")

    def panel(identifier: str, cell_type: str) -> dict:
        return {
            "id": identifier,
            "name": identifier,
            "minimum_cell_transcripts": 1,
            "entries": [{"cell_type": cell_type, "positive_genes": ["TAGLN"]}],
        }

    cells = [("duct-cell", _square(8, 8, 12, 12)), ("stroma-cell", _square(28, 8, 32, 12))]
    analyzed = client.post(
        "/api/v1/annotations/zoned/assistance",
        json={
            "group_id": "annotations",
            "geojson": {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "id": identifier,
                        "geometry": geometry,
                        "properties": {"annotation_kind": "Cell"},
                    }
                    for identifier, geometry in cells
                ],
            },
            "panel": panel("stroma-panel", "Perivascular cells"),
            "zone_panels": {"Duct": panel("duct-panel", "Myoepithelial cells")},
        },
        headers=CSRF,
    )
    assert analyzed.status_code == 200, analyzed.text
    results = {item["annotation_id"]: item for item in analyzed.json()["results"]}
    assert results["duct-cell"]["zone"] == "Duct"
    assert results["duct-cell"]["best_supported_type"] == "Myoepithelial cells"
    assert results["stroma-cell"]["zone"] is None
    assert results["stroma-cell"]["best_supported_type"] == "Perivascular cells"
