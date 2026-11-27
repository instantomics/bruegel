from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import tifffile
import zarr
from shapely.geometry import Polygon

from bruegel import (
    AnnotationField,
    AnnotationSession,
    PolygonAnnotation,
    convert_regions_to_ome_ngff,
    convert_tiff_to_ome_ngff,
    read_annotations_geojson,
    validate_annotations_geojson,
    write_annotations_geojson,
)


def _downsample(image):
    height, width = image.shape[:2]
    summed = image.astype(np.uint16).reshape(height // 2, 2, width // 2, 2, 3).sum(axis=(1, 3))
    return ((summed + 2) // 4).astype(np.uint8)


def test_tiled_tiff_conversion_is_exact_chunked_and_ngff(tmp_path):
    y, x = np.indices((35, 33))
    image = np.stack(((x * 7) % 256, (y * 11) % 256, (x + y * 3) % 256), axis=2).astype(np.uint8)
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
        (3, 64, 64),
        (3, 32, 32),
        (3, 16, 16),
        (3, 8, 8),
        (3, 4, 4),
        (3, 2, 2),
        (3, 1, 1),
    ]
    level_zero = np.moveaxis(root["0"][:], 0, -1)
    np.testing.assert_array_equal(level_zero[:35, :33], image)
    assert np.all(level_zero[35:, :] == 255)
    assert np.all(level_zero[:, 33:] == 255)
    expected = np.full((64, 64, 3), 255, dtype=np.uint8)
    expected[:35, :33] = image
    for level in range(1, 7):
        expected = _downsample(expected)
        np.testing.assert_array_equal(np.moveaxis(root[str(level)][:], 0, -1), expected)
    multiscale = root.attrs["multiscales"][0]
    assert multiscale["version"] == "0.4"
    assert [axis["name"] for axis in multiscale["axes"]] == ["c", "y", "x"]
    assert all("unit" not in axis for axis in multiscale["axes"])
    assert multiscale["datasets"][0]["coordinateTransformations"][0]["scale"] == [
        1.0,
        1,
        1,
    ]
    assert multiscale["datasets"][3]["coordinateTransformations"][0]["scale"] == [
        1.0,
        8,
        8,
    ]
    for level in range(1, 7):
        previous = root[str(level - 1)].shape
        current = root[str(level)].shape
        assert previous[1] == 2 * current[1]
        assert previous[2] == 2 * current[2]
    assert "omero" not in root.attrs
    assert root.attrs["bruegel"]["original_shape_yx"] == [35, 33]
    assert root.attrs["bruegel"]["padded_shape_yx"] == [64, 64]
    marker = json.loads((destination / ".complete.json").read_text())
    assert marker["schema_version"] == 2
    assert marker["source"]["size_bytes"] == source.stat().st_size
    assert marker["source"]["digest"]["value"] == hashlib.md5(source.read_bytes()).hexdigest()
    assert marker["source"]["original_shape_yx"] == [35, 33]
    assert marker["conversion"]["padded_shape_yx"] == [64, 64]

    staging = tmp_path / "image.ome.zarr.part"
    staging.mkdir()
    (staging / "interrupted").write_text("partial")
    assert (
        convert_tiff_to_ome_ngff(
            source,
            destination,
            chunk_shape=(7, 9),
            min_level_size=1,
            compression_level=1,
        )
        == destination
    )
    assert not staging.exists()
    with pytest.raises(ValueError, match="Completion marker does not match"):
        convert_tiff_to_ome_ngff(source, destination, chunk_shape=(8, 8))


def test_generic_geojson_is_deterministic_and_rejects_duplicate_ids(tmp_path):
    polygon = Polygon([(0, 0), (2, 0), (2, 2), (0, 0)])
    annotations = [
        PolygonAnnotation(polygon, "b", {"label": "second"}),
        PolygonAnnotation(polygon, "a", {"label": "first"}),
    ]
    path = tmp_path / "annotations.geojson"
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


def test_a_pyramid_from_a_reader_of_regions_equals_the_tiffs(tmp_path):
    """A host's own reader (a CZI scene) makes the same pyramid as the TIFF of its pixels."""
    y, x = np.indices((35, 33))
    image = np.stack(((x * 7) % 256, (y * 11) % 256, (x + y * 3) % 256), axis=2).astype(np.uint8)
    source = tmp_path / "source.btf"
    tifffile.imwrite(source, image, bigtiff=True, photometric="rgb", tile=(16, 16),
                     metadata=None)
    from_tiff = convert_tiff_to_ome_ngff(source, tmp_path / "tiff.zarr", chunk_shape=(7, 9),
                                         min_level_size=1, compression_level=1)
    asked = []

    def read(x0, y0, w, h):
        asked.append((x0, y0, w, h))
        return image[y0:y0 + h, x0:x0 + w]

    made = convert_regions_to_ome_ngff(read, (35, 33), tmp_path / "regions.zarr",
                                       name="scene", source={"scene": 1}, chunk_shape=(7, 9),
                                       min_level_size=1, compression_level=1)
    a, b = zarr.open_group(str(from_tiff), mode="r"), zarr.open_group(str(made), mode="r")
    for level in range(7):
        assert np.array_equal(np.asarray(a[str(level)]), np.asarray(b[str(level)]))
    assert dict(b.attrs)["bruegel"] == dict(a.attrs)["bruegel"]
    assert dict(b.attrs)["multiscales"][0]["name"] == "scene"
    marker = json.loads((made / ".complete.json").read_text())
    assert marker["source"] == {"scene": 1, "original_shape_yx": [35, 33]}
    assert max(w for *_, w, _h in asked) <= 9 and max(h for *_, h in asked) <= 7
    with pytest.raises(FileExistsError):
        convert_regions_to_ome_ngff(read, (35, 33), made, name="again")
    grey = convert_regions_to_ome_ngff(lambda x0, y0, w, h: image[y0:y0 + h, x0:x0 + w, 0],
                                       (35, 33), tmp_path / "grey.zarr", name="grey",
                                       min_level_size=64)
    level0 = np.asarray(zarr.open_group(str(grey), mode="r")["0"])
    assert np.array_equal(level0[1, :35, :33], image[..., 0])
