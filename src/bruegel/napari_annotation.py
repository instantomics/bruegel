from __future__ import annotations

import atexit
import json
import os
import socket
import uuid
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import zarr
from shapely.geometry import MultiPolygon, Polygon

from .annotations import (
    AnnotationField,
    AnnotationSession,
    PolygonAnnotation,
    geometry_to_napari_yx,
    napari_yx_to_geometry,
)
from .pyramid import PYRAMID_MARKER


_INTERNAL_PROPERTIES = ("_annotation_id", "_part_index", "_ring_role")


def load_ome_ngff_pyramid(path: str | Path) -> list[Any]:
    """Open completed OME-NGFF arrays as lazy dask arrays."""

    import dask.array as da

    path = Path(path)
    if not (path / PYRAMID_MARKER).is_file():
        raise ValueError(f"OME-NGFF store has no completion marker: {path}")
    root = zarr.open_group(str(path), mode="r")
    multiscales = root.attrs.get("multiscales")
    if not isinstance(multiscales, list) or len(multiscales) != 1:
        raise ValueError("OME-NGFF store must contain exactly one multiscale image")
    datasets = multiscales[0].get("datasets", [])
    axes = multiscales[0].get("axes", [])
    if [axis.get("name") for axis in axes if isinstance(axis, Mapping)] != ["c", "y", "x"]:
        raise ValueError("OME-NGFF image axes must be ordered (c, y, x)")
    if not datasets:
        raise ValueError("OME-NGFF multiscales metadata has no datasets")
    arrays = []
    for dataset in datasets:
        component = dataset.get("path")
        if not isinstance(component, str) or component not in root:
            raise ValueError("OME-NGFF multiscales metadata references a missing dataset")
        array = root[component]
        if array.ndim != 3 or array.shape[0] != 3:
            raise ValueError("OME-NGFF image levels must have shape (3, y, x)")
        arrays.append(da.moveaxis(da.from_zarr(str(path), component=component), 0, -1))
    return arrays


class _AnnotationSessionLock:
    def __init__(self, session_path: str | Path, *, force: bool = False) -> None:
        self.path = Path(f"{Path(session_path)}.lock")
        self.token = uuid.uuid4().hex
        self._released = False
        self._acquire(force=force)
        atexit.register(self.release)

    def _acquire(self, *, force: bool) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "token": self.token,
        }
        for attempt in range(2):
            try:
                descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                diagnostics = _lock_diagnostics(self.path)
                if not force or attempt:
                    raise RuntimeError(
                        f"Annotation session is locked by {diagnostics}. "
                        "Use force_lock=True only after confirming that writer is inactive."
                    ) from None
                self.path.unlink()
                continue
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            return
        raise RuntimeError(f"Could not acquire annotation session lock: {self.path}")

    def release(self, *_: Any) -> None:
        if self._released:
            return
        try:
            with self.path.open(encoding="utf-8") as handle:
                current = json.load(handle)
            if current.get("token") == self.token:
                self.path.unlink(missing_ok=True)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass
        self._released = True
        try:
            atexit.unregister(self.release)
        except Exception:
            pass


class NapariAnnotationRuntime:
    """Napari adapter around a headless :class:`AnnotationSession`."""

    def __init__(
        self,
        viewer: Any,
        pyramid: Sequence[Any],
        session: AnnotationSession,
        *,
        reviewed_path: str | Path | None,
        reviewed_field: str,
        reviewed_value: Any,
        image_name: str,
        layer_name: str,
        reviewed_exporter: Callable[[AnnotationSession, Path], Path] | None = None,
        session_lock: _AnnotationSessionLock | None = None,
    ) -> None:
        from magicgui.widgets import Container, Label, PushButton, create_widget

        self.viewer = viewer
        self.session = session
        self.reviewed_path = None if reviewed_path is None else Path(reviewed_path)
        self.reviewed_field = reviewed_field
        self.reviewed_value = reviewed_value
        self.reviewed_exporter = reviewed_exporter
        self._session_lock = session_lock
        self._updating = True
        self._known_shape_count = 0

        self.image_layer = viewer.add_image(
            list(pyramid), multiscale=True, rgb=True, name=image_name
        )
        data, properties = _session_to_layer(session)
        self.shapes_layer = viewer.add_shapes(
            data,
            shape_type="polygon",
            properties=properties,
            name=layer_name,
            edge_color="yellow",
            face_color="transparent",
        )
        self._known_shape_count = len(data)

        self.widgets = {}
        controls = [Label(value=f"Mode: {session.mode}"), Label(value=f"Source: {session.source}")]
        for field in session.fields:
            options: dict[str, Any] = {"nullable": not field.required}
            if field.choices:
                options["choices"] = list(field.choices)
            widget = create_widget(
                name=field.name,
                label=field.name.replace("_", " ").title(),
                annotation=field.value_type,
                value=field.default,
                options=options,
            )
            self.widgets[field.name] = widget
            controls.append(widget)

        select_button = PushButton(text="Load selected metadata")
        apply_button = PushButton(text="Apply metadata")
        delete_button = PushButton(text="Delete selected")
        save_button = PushButton(text="Save session")
        export_button = PushButton(text="Export reviewed")
        self.status = Label(value="")
        controls.extend(
            [
                select_button,
                apply_button,
                delete_button,
                save_button,
                export_button,
                self.status,
            ]
        )
        self.controls = Container(widgets=controls)
        viewer.window.add_dock_widget(self.controls, name=f"{layer_name} metadata", area="right")

        select_button.changed.connect(self.load_selected_metadata)
        apply_button.changed.connect(self.apply_metadata)
        delete_button.changed.connect(self.delete_selected)
        save_button.changed.connect(self.save)
        export_button.changed.connect(self.export_reviewed)
        self.shapes_layer.events.data.connect(self._on_geometry_change)
        close_event = getattr(getattr(viewer, "events", None), "close", None)
        if callable(getattr(close_event, "connect", None)):
            close_event.connect(self.close)
        else:
            qt_window = getattr(getattr(viewer, "window", None), "_qt_window", None)
            destroyed = getattr(qt_window, "destroyed", None)
            if destroyed is not None:
                destroyed.connect(self.close)
        self._set_new_shape_defaults()
        self._updating = False

    def load_selected_metadata(self, *_: Any) -> None:
        selected = sorted(self.shapes_layer.selected_data)
        if not selected:
            self._set_status("Select a polygon first")
            return
        properties = self.shapes_layer.properties
        for field in self.session.fields:
            self.widgets[field.name].value = properties[field.name][selected[0]]
        self._set_status("Loaded selected metadata")

    def apply_metadata(self, *_: Any) -> None:
        selected = sorted(self.shapes_layer.selected_data)
        if not selected:
            self._set_status("Select one or more polygons first")
            return
        values = {name: widget.value for name, widget in self.widgets.items()}
        identifiers = {
            str(self.shapes_layer.properties["_annotation_id"][index]) for index in selected
        }
        try:
            self._updating = True
            properties = {
                name: np.asarray(items, dtype=object).copy()
                for name, items in self.shapes_layer.properties.items()
            }
            for index, identifier in enumerate(properties["_annotation_id"]):
                if str(identifier) in identifiers:
                    for name, value in values.items():
                        properties[name][index] = value
            self.shapes_layer.properties = properties
            self._sync_session_from_layer()
            self._set_new_shape_defaults()
            self._set_status(f"Updated {len(identifiers)} annotation(s)")
        except (TypeError, ValueError) as error:
            self._set_status(str(error))
        finally:
            self._updating = False

    def delete_selected(self, *_: Any) -> None:
        selected = set(self.shapes_layer.selected_data)
        if not selected:
            self._set_status("Select one or more polygons first")
            return
        identifiers = {
            str(self.shapes_layer.properties["_annotation_id"][index]) for index in selected
        }
        all_selected = {
            index
            for index, identifier in enumerate(self.shapes_layer.properties["_annotation_id"])
            if str(identifier) in identifiers
        }
        try:
            self._updating = True
            self.shapes_layer.selected_data = all_selected
            self.shapes_layer.remove_selected()
            self._sync_session_from_layer()
            self._set_new_shape_defaults()
            self._set_status(f"Deleted {len(identifiers)} annotation(s)")
        except (TypeError, ValueError) as error:
            self._set_status(str(error))
        finally:
            self._updating = False

    def save(self, *_: Any) -> None:
        try:
            self._sync_session_from_layer()
            self.session.save()
            self._set_status(f"Saved {self.session.path}")
        except (TypeError, ValueError) as error:
            self._set_status(str(error))

    def export_reviewed(self, *_: Any) -> None:
        if self.reviewed_path is None:
            self._set_status("No reviewed export path was configured")
            return
        try:
            self._sync_session_from_layer()
            if self.reviewed_exporter is None:
                exported_path = self.session.export_reviewed(
                    self.reviewed_path,
                    reviewed_field=self.reviewed_field,
                    reviewed_value=self.reviewed_value,
                )
            else:
                exported_path = self.reviewed_exporter(self.session, self.reviewed_path)
            self._set_status(f"Exported reviewed annotations to {exported_path}")
        except Exception as error:
            self._set_status(str(error))

    def _on_geometry_change(self, event: Any = None) -> None:
        if self._updating or not _is_terminal_geometry_event(event):
            return
        try:
            self._updating = True
            current_count = len(self.shapes_layer.data)
            if current_count > self._known_shape_count:
                self._initialize_new_shapes(self._known_shape_count, current_count)
            self._sync_session_from_layer()
            self._known_shape_count = current_count
            self._set_new_shape_defaults()
            self._set_status("Autosaved geometry")
        except (TypeError, ValueError) as error:
            # Napari emits transient, incomplete vertices while a polygon is drawn.
            self._set_status(str(error))
        finally:
            self._updating = False

    def _initialize_new_shapes(self, start: int, stop: int) -> None:
        properties = {
            name: np.asarray(items, dtype=object).copy()
            for name, items in self.shapes_layer.properties.items()
        }
        used = {str(value) for value in properties["_annotation_id"][:start]}
        for index in range(start, stop):
            identifier = self.session.new_instance_id()
            while identifier in used:
                identifier = self.session.new_instance_id()
            used.add(identifier)
            properties["_annotation_id"][index] = identifier
            properties["_part_index"][index] = 0
            properties["_ring_role"][index] = "exterior"
            for name, value in self.session.draft_defaults().items():
                properties[name][index] = value
        self.shapes_layer.properties = properties

    def _sync_session_from_layer(self) -> None:
        annotations = _layer_to_annotations(self.shapes_layer, self.session)
        self.session.replace_annotations(annotations)
        self._known_shape_count = len(self.shapes_layer.data)

    def _set_new_shape_defaults(self) -> None:
        current = {
            "_annotation_id": np.asarray([self.session.new_instance_id()], dtype=object),
            "_part_index": np.asarray([0], dtype=object),
            "_ring_role": np.asarray(["exterior"], dtype=object),
            **{
                name: np.asarray([value], dtype=object)
                for name, value in self.session.draft_defaults().items()
            },
        }
        selected = set(self.shapes_layer.selected_data)
        blocker = getattr(self.shapes_layer, "block_update_properties", None)
        can_block = callable(blocker)
        try:
            context = blocker() if can_block else nullcontext()
            with context:
                self.shapes_layer.selected_data = set()
                self.shapes_layer.current_properties = current
                self.shapes_layer.selected_data = selected
                if can_block:
                    # Selection restoration can reload selected metadata as current.
                    self.shapes_layer.current_properties = current
        finally:
            if set(self.shapes_layer.selected_data) != selected:
                self.shapes_layer.selected_data = selected

    def close(self, *_: Any) -> None:
        if self._session_lock is not None:
            self._session_lock.release()
            self._session_lock = None

    def _set_status(self, message: str) -> None:
        self.status.value = message


def launch_napari_annotation(
    pyramid_path: str | Path,
    session_path: str | Path,
    *,
    fields: Sequence[AnnotationField | Mapping[str, Any]],
    mode: str,
    source: str,
    reviewed_path: str | Path | None = None,
    reviewed_field: str = "review_status",
    reviewed_value: Any = "reviewed",
    reviewed_exporter: Callable[[AnnotationSession, Path], Path] | None = None,
    image_name: str = "Image",
    layer_name: str = "Annotations",
    viewer: Any | None = None,
    run: bool = True,
    force_lock: bool = False,
) -> NapariAnnotationRuntime:
    """Launch a lazy, server-side napari polygon annotation session."""

    import napari

    session_lock = _AnnotationSessionLock(session_path, force=force_lock)
    try:
        pyramid = load_ome_ngff_pyramid(pyramid_path)
        session = AnnotationSession.load(
            session_path,
            fields=fields,
            mode=mode,
            source=source,
            autosave=True,
        )
        viewer = napari.Viewer() if viewer is None else viewer
        runtime = NapariAnnotationRuntime(
            viewer,
            pyramid,
            session,
            reviewed_path=reviewed_path,
            reviewed_field=reviewed_field,
            reviewed_value=reviewed_value,
            image_name=image_name,
            layer_name=layer_name,
            reviewed_exporter=reviewed_exporter,
            session_lock=session_lock,
        )
    except BaseException:
        session_lock.release()
        raise
    if run:
        try:
            napari.run()
        finally:
            runtime.close()
    return runtime


def add_reviewed_annotation_overlay(
    viewer: Any,
    annotations: Sequence[PolygonAnnotation],
    *,
    name: str = "Reviewed annotations",
    classification_property: str = "classification",
    edge_color: str = "cyan",
    face_color: str = "transparent",
) -> Any:
    """Add reviewed annotations as a labeled, noneditable Shapes overlay."""

    annotations = tuple(annotations)
    if any(not isinstance(annotation, PolygonAnnotation) for annotation in annotations):
        raise TypeError("annotations must contain PolygonAnnotation objects")
    data: list[np.ndarray] = []
    property_names = sorted(
        {key for annotation in annotations for key in annotation.properties}
        - {"instance_id", "short_id", "classification", "label"}
    )
    properties: dict[str, list[Any]] = {
        name: [] for name in ("instance_id", "short_id", "classification", *property_names)
    }
    properties["label"] = []
    for annotation in annotations:
        classification = annotation.properties.get(classification_property, "")
        short_id = _short_instance_id(annotation.instance_id)
        label = f"{short_id} {classification}".strip()
        for exterior, holes in geometry_to_napari_yx(annotation.geometry):
            for ring in (exterior, *holes):
                data.append(ring)
                properties["instance_id"].append(annotation.instance_id)
                properties["short_id"].append(short_id)
                properties["classification"].append(classification)
                properties["label"].append(label)
                for property_name in property_names:
                    value = annotation.properties.get(property_name)
                    properties[property_name].append(_napari_property_value(value))
    layer = viewer.add_shapes(
        data,
        shape_type="polygon",
        properties=properties,
        text={"string": "{label}", "color": edge_color, "size": 10},
        name=name,
        edge_color=edge_color,
        face_color=face_color,
    )
    layer.editable = False
    return layer


def _lock_diagnostics(path: Path) -> str:
    try:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return f"an unreadable lock file at {path} (possibly stale)"
    pid = payload.get("pid", "unknown")
    hostname = payload.get("hostname", "unknown")
    created = payload.get("created_utc", "unknown time")
    stale = "unknown"
    if hostname == socket.gethostname() and isinstance(pid, int):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            stale = "stale: process is not running"
        except PermissionError:
            stale = "active or inaccessible process"
        else:
            stale = "active process"
    return f"pid {pid} on {hostname}, created {created} ({stale}); lock file {path}"


def _is_terminal_geometry_event(event: Any) -> bool:
    if event is None:
        return True
    action = getattr(event, "action", None)
    if action is None:
        return True
    action_name = str(getattr(action, "name", getattr(action, "value", action))).lower()
    return not any(action_name.endswith(name) for name in ("adding", "changing", "removing"))


def _short_instance_id(instance_id: str) -> str:
    if len(instance_id) <= 12:
        return instance_id
    return instance_id[-8:]


def _napari_property_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return json.dumps(value, sort_keys=True)


def _session_to_layer(session: AnnotationSession) -> tuple[list[np.ndarray], dict[str, list[Any]]]:
    data: list[np.ndarray] = []
    properties = {
        name: []
        for name in (
            *_INTERNAL_PROPERTIES,
            *(field.name for field in session.fields),
            "mode",
            "source",
        )
    }
    for annotation in session.annotations:
        for part_index, (exterior, holes) in enumerate(geometry_to_napari_yx(annotation.geometry)):
            for role, ring in (("exterior", exterior), *(("hole", hole) for hole in holes)):
                data.append(ring)
                properties["_annotation_id"].append(annotation.instance_id)
                properties["_part_index"].append(part_index)
                properties["_ring_role"].append(role)
                for name in properties.keys() - set(_INTERNAL_PROPERTIES):
                    properties[name].append(annotation.properties.get(name))
    return data, properties


def _layer_to_annotations(layer: Any, session: AnnotationSession) -> tuple[PolygonAnnotation, ...]:
    data = list(layer.data)
    properties = layer.properties
    if any(len(values) != len(data) for values in properties.values()):
        raise ValueError("Shapes layer properties are not aligned with polygon data")
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, identifier in enumerate(properties["_annotation_id"]):
        grouped[str(identifier)].append(index)
    annotations = []
    for identifier, indices in grouped.items():
        parts: dict[int, dict[str, Any]] = defaultdict(lambda: {"exterior": None, "holes": []})
        for index in indices:
            part_index = int(properties["_part_index"][index])
            role = str(properties["_ring_role"][index])
            if role == "exterior":
                if parts[part_index]["exterior"] is not None:
                    raise ValueError(f"Annotation {identifier!r} has duplicate exterior rings")
                parts[part_index]["exterior"] = data[index]
            elif role == "hole":
                parts[part_index]["holes"].append(data[index])
            else:
                raise ValueError(f"Annotation {identifier!r} has unknown ring role {role!r}")
        polygons = []
        for part_index in sorted(parts):
            part = parts[part_index]
            if part["exterior"] is None:
                raise ValueError(f"Annotation {identifier!r} part {part_index} has no exterior")
            polygons.append(napari_yx_to_geometry(part["exterior"], holes_yx=part["holes"]))
        geometry: Polygon | MultiPolygon
        geometry = polygons[0] if len(polygons) == 1 else MultiPolygon(polygons)
        metadata = {field.name: properties[field.name][indices[0]] for field in session.fields}
        metadata.update(session.fixed_properties)
        annotations.append(PolygonAnnotation(geometry, identifier, metadata))
    return tuple(annotations)


__all__ = [
    "NapariAnnotationRuntime",
    "add_reviewed_annotation_overlay",
    "launch_napari_annotation",
    "load_ome_ngff_pyramid",
]
