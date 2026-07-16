from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pytest
import tifffile
import zarr
from shapely.geometry import MultiPolygon, Polygon

from bruegel import (
    AnnotationField,
    AnnotationSession,
    PolygonAnnotation,
    convert_tiff_to_ome_ngff,
    geometry_to_napari_yx,
    napari_yx_to_geometry,
    read_annotations_geojson,
    validate_annotations_geojson,
)


def _downsample(image):
    if image.shape[0] % 2:
        image = np.concatenate((image, image[-1:, :, :]), axis=0)
    if image.shape[1] % 2:
        image = np.concatenate((image, image[:, -1:, :]), axis=1)
    height, width = image.shape[:2]
    summed = image.astype(np.uint16).reshape(height // 2, 2, width // 2, 2, 3).sum(
        axis=(1, 3)
    )
    return ((summed + 2) // 4).astype(np.uint8)


def test_tiled_tiff_conversion_is_exact_chunked_and_ngff(tmp_path):
    y, x = np.indices((35, 33))
    image = np.stack(((x * 7) % 256, (y * 11) % 256, (x + y * 3) % 256), axis=2).astype(
        np.uint8
    )
    source = tmp_path / "source.btf"
    tifffile.imwrite(
        source,
        image,
        bigtiff=True,
        photometric="rgb",
        tile=(16, 16),
        metadata=None,
    )
    destination = tmp_path / "image.ome.zarr"

    result = convert_tiff_to_ome_ngff(
        source,
        destination,
        chunk_shape=(7, 9),
        min_level_size=1,
        compression_level=1,
    )

    assert result == destination
    assert not (tmp_path / "image.ome.zarr.part").exists()
    root = zarr.open_group(str(destination), mode="r")
    assert [root[str(level)].shape for level in range(7)] == [
        (35, 33, 3),
        (18, 17, 3),
        (9, 9, 3),
        (5, 5, 3),
        (3, 3, 3),
        (2, 2, 3),
        (1, 1, 3),
    ]
    np.testing.assert_array_equal(root["0"][:], image)
    expected = image
    for level in range(1, 7):
        expected = _downsample(expected)
        np.testing.assert_array_equal(root[str(level)][:], expected)
    multiscale = root.attrs["multiscales"][0]
    assert multiscale["version"] == "0.4"
    assert [axis["name"] for axis in multiscale["axes"]] == ["y", "x", "c"]
    assert multiscale["datasets"][0]["coordinateTransformations"][0]["scale"] == [
        1,
        1,
        1.0,
    ]
    assert multiscale["datasets"][3]["coordinateTransformations"][0]["scale"] == [
        8,
        8,
        1.0,
    ]
    marker = json.loads((destination / ".complete.json").read_text())
    assert marker["source"]["size_bytes"] == source.stat().st_size
    assert marker["source"]["digest"]["value"] == hashlib.md5(source.read_bytes()).hexdigest()

    staging = tmp_path / "image.ome.zarr.part"
    staging.mkdir()
    (staging / "interrupted").write_text("partial")
    assert convert_tiff_to_ome_ngff(
        source,
        destination,
        chunk_shape=(7, 9),
        min_level_size=1,
        compression_level=1,
    ) == destination
    assert not staging.exists()
    with pytest.raises(ValueError, match="Completion marker does not match"):
        convert_tiff_to_ome_ngff(source, destination, chunk_shape=(8, 8))


def test_napari_coordinate_round_trip_supports_holes_and_multipolygons():
    geometry = MultiPolygon(
        [
            Polygon(
                [(10, 20), (14, 20), (14, 24), (10, 24)],
                holes=[[(11, 21), (12, 21), (12, 22), (11, 22)]],
            ),
            Polygon([(30, 40), (32, 40), (31, 42)]),
        ]
    )

    napari_parts = geometry_to_napari_yx(geometry)

    assert napari_parts[0][0][0].tolist() == [20, 10]
    reconstructed = [
        napari_yx_to_geometry(exterior, holes_yx=holes)
        for exterior, holes in napari_parts
    ]
    assert MultiPolygon(reconstructed).equals_exact(geometry, tolerance=0)


def test_generic_geojson_is_deterministic_and_rejects_duplicate_ids(tmp_path):
    polygon = Polygon([(0, 0), (2, 0), (2, 2), (0, 0)])
    annotations = [
        PolygonAnnotation(polygon, "b", {"label": "second"}),
        PolygonAnnotation(polygon, "a", {"label": "first"}),
    ]
    path = tmp_path / "annotations.geojson"
    from bruegel import write_annotations_geojson

    write_annotations_geojson(annotations, path)
    first_contents = path.read_bytes()
    write_annotations_geojson(reversed(annotations), path)
    assert path.read_bytes() == first_contents
    assert [item.instance_id for item in read_annotations_geojson(path)] == ["a", "b"]

    payload = json.loads(path.read_text())
    payload["features"][1]["id"] = "a"
    payload["features"][1]["properties"]["instance_id"] = "a"
    with pytest.raises(ValueError, match="Duplicate annotation instance_id"):
        validate_annotations_geojson(payload)


def test_session_defaults_autosave_reload_and_reviewed_export(tmp_path):
    fields = [
        AnnotationField("classification", str, default=None, required=True),
        AnnotationField(
            "review_status",
            str,
            choices=("draft", "reviewed"),
            default="draft",
            required=True,
        ),
        AnnotationField("confidence", float, default=None, required=True),
        AnnotationField("visible", bool, default=True, required=True),
    ]
    session_path = tmp_path / "session.geojson"
    session = AnnotationSession.load(
        session_path,
        fields=fields,
        mode="vein",
        source="sample-1",
    )
    assert session.draft_defaults() == {
        "classification": None,
        "review_status": "draft",
        "confidence": None,
        "visible": True,
        "mode": "vein",
        "source": "sample-1",
    }
    polygon = Polygon([(0, 0), (3, 0), (3, 3), (0, 0)])
    draft = session.add(polygon)
    reviewed = session.add(polygon, {"review_status": "reviewed"})
    assert draft.instance_id != reviewed.instance_id
    assert session_path.exists()
    persisted = read_annotations_geojson(session_path, require_complete=False)
    assert len(persisted) == 2
    assert all(item.properties["mode"] == "vein" for item in persisted)

    reviewed_path = tmp_path / "reviewed.geojson"
    with pytest.raises(ValueError, match="required property 'classification' is incomplete"):
        session.export_reviewed(reviewed_path)
    session.update_metadata(
        reviewed.instance_id,
        {"classification": "portal", "confidence": 0.95},
    )
    session.export_reviewed(reviewed_path)
    exported = read_annotations_geojson(
        reviewed_path,
        fields=fields,
        fixed_properties={"mode": "vein", "source": "sample-1"},
    )
    assert [item.instance_id for item in exported] == [reviewed.instance_id]

    reloaded = AnnotationSession.load(
        session_path,
        fields=fields,
        mode="vein",
        source="sample-1",
    )
    assert len(reloaded.annotations) == 2
    with pytest.raises(ValueError, match="fixed to"):
        reloaded.update_metadata(reviewed.instance_id, {"source": "other"})
    reloaded.delete(draft.instance_id)
    assert len(read_annotations_geojson(session_path, require_complete=False)) == 1


def test_importing_bruegel_does_not_import_gui_stack():
    assert "napari" not in sys.modules
    assert "magicgui" not in sys.modules
    assert "dask" not in sys.modules
