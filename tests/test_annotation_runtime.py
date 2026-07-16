from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
import zarr
from shapely.geometry import MultiPolygon, Polygon

from bruegel import (
    AnnotationField,
    AnnotationSession,
    PolygonAnnotation,
    add_reviewed_annotation_overlay,
    convert_tiff_to_ome_ngff,
    geometry_to_napari_yx,
    napari_yx_to_geometry,
    read_annotations_geojson,
    validate_annotations_geojson,
    write_annotations_geojson,
)
from bruegel.napari_annotation import (
    NapariAnnotationRuntime,
    _AnnotationSessionLock,
    _is_terminal_geometry_event,
    _session_to_layer,
    load_ome_ngff_pyramid,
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

    lazy = load_ome_ngff_pyramid(destination)
    assert [array.shape for array in lazy] == [
        (64, 64, 3),
        (32, 32, 3),
        (16, 16, 3),
        (8, 8, 3),
        (4, 4, 3),
        (2, 2, 3),
        (1, 1, 3),
    ]
    np.testing.assert_array_equal(lazy[0][:35, :33].compute(), image)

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
        napari_yx_to_geometry(exterior, holes_yx=holes) for exterior, holes in napari_parts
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


class _FakeWidget:
    def __init__(self, value=None):
        self.value = value


class _FakeLayer:
    """Shapes-like layer that reproduces selected current-property mutation."""

    def __init__(self, data, properties):
        self.data = list(data)
        self._properties = {
            name: np.asarray(values, dtype=object).copy() for name, values in properties.items()
        }
        self._selected_data = set()
        self._blocked = False
        self._current_properties = {}
        self.editable = True

    @property
    def properties(self):
        return self._properties

    @properties.setter
    def properties(self, values):
        self._properties = {
            name: np.asarray(items, dtype=object).copy() for name, items in values.items()
        }

    @property
    def selected_data(self):
        return self._selected_data

    @selected_data.setter
    def selected_data(self, values):
        self._selected_data = set(values)
        if self._selected_data:
            index = min(self._selected_data)
            self._current_properties = {
                name: np.asarray([items[index]], dtype=object)
                for name, items in self._properties.items()
            }

    @property
    def current_properties(self):
        return self._current_properties

    @current_properties.setter
    def current_properties(self, values):
        self._current_properties = {
            name: np.asarray(value, dtype=object).copy() for name, value in values.items()
        }
        if self._selected_data and not self._blocked:
            for index in self._selected_data:
                for name, value in values.items():
                    if name in self._properties:
                        self._properties[name][index] = np.asarray(value, dtype=object)[0]

    @contextmanager
    def block_update_properties(self):
        self._blocked = True
        try:
            yield
        finally:
            self._blocked = False

    def remove_selected(self):
        retained = [index for index in range(len(self.data)) if index not in self._selected_data]
        self.data = [self.data[index] for index in retained]
        self._properties = {name: values[retained] for name, values in self._properties.items()}
        self._selected_data = set()


def _fake_runtime(session, layer, reviewed_path=None, reviewed_exporter=None):
    runtime = NapariAnnotationRuntime.__new__(NapariAnnotationRuntime)
    runtime.session = session
    runtime.shapes_layer = layer
    runtime.reviewed_path = reviewed_path
    runtime.reviewed_field = "review_status"
    runtime.reviewed_value = "reviewed"
    runtime.reviewed_exporter = reviewed_exporter
    runtime.widgets = {field.name: _FakeWidget(field.default) for field in session.fields}
    runtime.status = _FakeWidget("")
    runtime._updating = False
    runtime._known_shape_count = len(layer.data)
    runtime._session_lock = None
    return runtime


def test_apply_defaults_save_and_export_preserve_selected_metadata(tmp_path):
    fields = [
        AnnotationField("classification", str, required=True),
        AnnotationField(
            "review_status", str, choices=("draft", "reviewed"), default="draft", required=True
        ),
        AnnotationField("confidence", float, required=True),
    ]
    session = AnnotationSession(
        tmp_path / "session.geojson", fields=fields, mode="parent", source="source-1"
    )
    annotation = session.add(
        Polygon([(0, 0), (4, 0), (4, 4), (0, 0)]),
        {"classification": "old", "confidence": 0.2},
    )
    data, properties = _session_to_layer(session)
    layer = _FakeLayer(data, properties)
    layer.selected_data = {0}
    reviewed_path = tmp_path / "reviewed.geojson"
    runtime = _fake_runtime(session, layer, reviewed_path)
    runtime.widgets["classification"].value = "portal"
    runtime.widgets["review_status"].value = "reviewed"
    runtime.widgets["confidence"].value = 0.95

    runtime.apply_metadata()

    assert layer.selected_data == {0}
    assert layer.properties["classification"][0] == "portal"
    assert layer.properties["review_status"][0] == "reviewed"
    assert layer.properties["confidence"][0] == 0.95
    assert layer.current_properties["classification"][0] is None
    assert layer.current_properties["review_status"][0] == "draft"
    runtime.save()
    runtime.export_reviewed()
    saved = read_annotations_geojson(reviewed_path)[0]
    assert saved.instance_id == annotation.instance_id
    assert saved.properties["classification"] == "portal"
    assert saved.properties["confidence"] == 0.95


def test_source_reviewed_exporter_receives_synced_session_and_writes_output(tmp_path):
    fields = [AnnotationField("classification", str, default="draft", required=True)]
    session = AnnotationSession(
        tmp_path / "session.geojson", fields=fields, mode="tissue", source="sample-1"
    )
    annotation = session.add(Polygon([(0, 0), (3, 0), (3, 3), (0, 0)]))
    data, properties = _session_to_layer(session)
    layer = _FakeLayer(data, properties)
    layer.properties["classification"][0] = "validated-tissue"
    reviewed_path = tmp_path / "reviewed.geojson"
    calls = []

    def exporter(current_session: AnnotationSession, path: Path) -> Path:
        calls.append((current_session, path))
        return write_annotations_geojson(current_session.annotations, path)

    runtime = _fake_runtime(session, layer, reviewed_path, exporter)

    runtime.export_reviewed()

    assert calls == [(session, reviewed_path)]
    exported = read_annotations_geojson(reviewed_path)
    assert exported[0].instance_id == annotation.instance_id
    assert exported[0].properties["classification"] == "validated-tissue"
    assert runtime.status.value == f"Exported reviewed annotations to {reviewed_path}"


def test_source_reviewed_exporter_error_preserves_prior_output(tmp_path):
    fields = [AnnotationField("classification", str, default="tissue", required=True)]
    session = AnnotationSession(
        tmp_path / "session.geojson", fields=fields, mode="tissue", source="sample-1"
    )
    session.add(Polygon([(0, 0), (3, 0), (3, 3), (0, 0)]))
    data, properties = _session_to_layer(session)
    reviewed_path = tmp_path / "reviewed.geojson"
    previous = b'{"previous": true}\n'
    reviewed_path.write_bytes(previous)

    def exporter(_session: AnnotationSession, _path: Path) -> Path:
        raise RuntimeError("tissue contract failed")

    runtime = _fake_runtime(session, _FakeLayer(data, properties), reviewed_path, exporter)

    runtime.export_reviewed()

    assert runtime.status.value == "tissue contract failed"
    assert reviewed_path.read_bytes() == previous


def test_delete_selected_removes_all_rings_and_parts_for_annotation(tmp_path):
    fields = [AnnotationField("classification", str, default="parent", required=True)]
    session = AnnotationSession(
        tmp_path / "session.geojson", fields=fields, mode="parent", source="source-1"
    )
    target = session.add(
        MultiPolygon(
            [
                Polygon(
                    [(0, 0), (5, 0), (5, 5), (0, 5)],
                    holes=[[(1, 1), (2, 1), (2, 2), (1, 1)]],
                ),
                Polygon([(10, 10), (12, 10), (12, 12), (10, 10)]),
            ]
        )
    )
    retained = session.add(Polygon([(20, 20), (22, 20), (22, 22), (20, 20)]))
    data, properties = _session_to_layer(session)
    layer = _FakeLayer(data, properties)
    target_indices = [
        index
        for index, identifier in enumerate(layer.properties["_annotation_id"])
        if identifier == target.instance_id
    ]
    layer.selected_data = {target_indices[1]}
    runtime = _fake_runtime(session, layer)

    runtime.delete_selected()

    assert set(layer.properties["_annotation_id"]) == {retained.instance_id}
    assert [item.instance_id for item in session.annotations] == [retained.instance_id]


def test_reviewed_overlay_is_labeled_and_read_only():
    annotation = PolygonAnnotation(
        Polygon([(0, 0), (2, 0), (2, 2), (0, 0)]),
        "annotation-1234567890abcdef",
        {"classification": "portal", "confidence": 0.9},
    )
    captured = {}

    class Viewer:
        def add_shapes(self, data, **kwargs):
            captured.update(data=data, **kwargs)
            return SimpleNamespace(editable=True)

    layer = add_reviewed_annotation_overlay(Viewer(), [annotation])

    assert layer.editable is False
    assert captured["properties"]["short_id"] == ["90abcdef"]
    assert captured["properties"]["classification"] == ["portal"]
    assert captured["properties"]["confidence"] == [0.9]
    assert captured["properties"]["label"] == ["90abcdef portal"]
    assert captured["text"]["string"] == "{label}"


def test_geometry_event_filter_accepts_only_terminal_actions_when_available():
    assert not _is_terminal_geometry_event(SimpleNamespace(action="CHANGING"))
    assert not _is_terminal_geometry_event(SimpleNamespace(action="ADDING"))
    assert _is_terminal_geometry_event(SimpleNamespace(action="CHANGED"))
    assert _is_terminal_geometry_event(SimpleNamespace(action="ADDED"))
    assert _is_terminal_geometry_event(SimpleNamespace())


def test_session_lock_reports_owner_force_replaces_and_releases(tmp_path):
    session_path = tmp_path / "session.geojson"
    first = _AnnotationSessionLock(session_path)
    lock_path = tmp_path / "session.geojson.lock"
    assert lock_path.exists()
    with pytest.raises(RuntimeError, match=f"pid {os.getpid()}.*active process"):
        _AnnotationSessionLock(session_path)
    replacement = _AnnotationSessionLock(session_path, force=True)
    first.release()
    assert lock_path.exists()
    runtime = NapariAnnotationRuntime.__new__(NapariAnnotationRuntime)
    runtime._session_lock = replacement
    runtime.close()
    assert not lock_path.exists()


def test_importing_bruegel_does_not_import_gui_stack():
    code = """
import sys
before = set(sys.modules)
import bruegel
loaded = set(sys.modules) - before
assert not ({'napari', 'magicgui'} & loaded), loaded
"""
    subprocess.run([sys.executable, "-c", code], check=True)
