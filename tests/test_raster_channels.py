"""A fluorescence raster (``channel_display``): each channel in its colour over its range, added
up on black, the range by default from the whole slide; read from a zarr 3 / NGFF 0.5 pyramid
in a zip, as a SpatialData store's image is."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import zarr
from fastapi.testclient import TestClient
from PIL import Image

from bruegel import _stores as stores
from bruegel import view
from bruegel.annotation_projects import ManifestError, project_from_config
from bruegel.annotation_server import create_annotation_app

SIDE = 1024


def _image(folder: Path) -> Path:
    """Four uint16 channels, 1024 x 1024, three levels, NGFF 0.5 in zarr 3, packed: channel 0
    bright in the left half, channel 1 in the top half, 2 and 3 a dim background."""
    group = zarr.open_group(str(folder / "img.zarr"), mode="w", zarr_format=3)
    yy, xx = np.indices((SIDE, SIDE))
    planes = np.stack([np.where(xx < SIDE // 2, 4000, 100), np.where(yy < SIDE // 2, 8000, 100),
                       np.full((SIDE, SIDE), 50), np.full((SIDE, SIDE), 50)]).astype(np.uint16)
    datasets = []
    for level in range(3):
        f = 2 ** level
        group.create_array(f"s{level}", data=planes[:, ::f, ::f], chunks=(4, 256, 256))
        datasets.append({"path": f"s{level}", "coordinateTransformations": [
            {"type": "scale", "scale": [1.0, float(f), float(f)]}]})
    group.attrs.update({"ome": {"version": "0.5", "multiscales": [{
        "axes": [{"name": "c", "type": "channel"}, {"name": "y", "type": "space"},
                 {"name": "x", "type": "space"}], "datasets": datasets}]}})
    return stores.pack(folder / "img.zarr", folder / "img.zarr.zip")


def _project(tmp_path: Path, channels: list[dict]):
    root = tmp_path / "section"
    root.mkdir(exist_ok=True)
    _image(root)
    return project_from_config({
        "project_id": "if", "title": "IF", "dataset_id": "if", "output_path": ".",
        "coordinate_extent": [0.0, 0.0, float(SIDE), float(SIDE)],
        "rasters": [{"raster_id": "image", "path": "img.zarr.zip",
                     "channel_display": channels}],
    }, root)


def _client(project) -> TestClient:
    class Catalog:
        def get(self, project_id):
            return project

        def refresh(self):
            pass

        def __iter__(self):
            return iter([project])

    return TestClient(create_annotation_app(catalog=Catalog()))


CHANNELS = [{"index": 0, "name": "CD206", "color": "#ff0000"},
            {"index": 1, "name": "DAPI", "color": "#0000ff"},
            {"index": 3, "name": "F4/80", "color": "#00ff00", "visible": False}]


def _jpeg(response) -> np.ndarray:
    assert response.status_code == 200, response.text
    return np.asarray(Image.open(io.BytesIO(response.content)).convert("RGB")).astype(int)


def test_the_descriptor_names_each_channel_with_its_range_from_the_whole_slide(
        tmp_path: Path) -> None:
    client = _client(_project(tmp_path, CHANNELS))
    raster = client.get("/api/v1/annotations/if").json()["rasters"][0]
    shown = {c["name"]: c for c in raster["channel_display"]}
    assert list(shown) == ["CD206", "DAPI", "F4/80"]
    assert shown["CD206"]["vmin"] == 100 and shown["CD206"]["vmax"] == 4000
    assert shown["F4/80"]["visible"] is False
    assert raster["level_count"] == 3
    hist = client.get(raster["channel_histogram_url"].replace("{channel}", "1")).json()
    assert hist["default_vmax"] == 8000 and sum(hist["counts"]) == hist["nonzero"]
    assert client.get(raster["channel_histogram_url"].replace("{channel}", "2")).status_code == 404


def test_a_tile_adds_the_channels_up_in_their_colours(tmp_path: Path) -> None:
    client = _client(_project(tmp_path, CHANNELS))
    raster = client.get("/api/v1/annotations/if").json()["rasters"][0]
    url = raster["tile_url"].replace("{z}", "1").replace("{x}", "0").replace("{y}", "0")
    pixels = _jpeg(client.get(url))  # the shown channels as configured: CD206 red, DAPI blue
    assert pixels[128, 128][0] > 230 and pixels[128, 128][2] > 230  # left top: both
    assert pixels[384, 384].max() < 25  # right bottom: neither, black
    assert pixels[384, 128][0] > 230 and pixels[384, 128][2] < 25  # left bottom: CD206 only
    asked = f"{url}{'&' if '?' in url else '?'}channel=3:00ff00:0:100"
    only = _jpeg(client.get(asked))  # F4/80 asked for alone: green where it is 50 of 100
    assert 110 < only[200, 200][1] < 145 and only[200, 200][0] < 25
    bad = client.get(f"{url}{'&' if '?' in url else '?'}channel=9:00ff00:0:100")
    assert bad.status_code == 422


def test_a_view_draws_the_same_channels(tmp_path: Path) -> None:
    project = _project(tmp_path, CHANNELS)
    picture = np.asarray(view.render(project, size=256, show=["raster:image"]).image)
    left_top, right_bottom = picture[40, 40].astype(int), picture[200, 200].astype(int)
    assert left_top[0] > 230 and left_top[2] > 230
    assert right_bottom[:3].max() < 25


def test_channel_display_is_not_mixed_with_channels(tmp_path: Path) -> None:
    root = tmp_path / "section"
    root.mkdir()
    _image(root)
    with pytest.raises((ManifestError, ValueError)):
        project_from_config({
            "project_id": "if", "title": "IF", "dataset_id": "if", "output_path": ".",
            "coordinate_extent": [0.0, 0.0, 1.0, 1.0],
            "rasters": [{"raster_id": "image", "path": "img.zarr.zip", "channels": [0],
                         "channel_display": CHANNELS}],
        }, root)
