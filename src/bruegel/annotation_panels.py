"""Version-controlled transcript panels.

A panel names cell types (or other transcript programmes) with their marker genes. It drives the
annotation sidebar's transcript colours, the live cell-type suggestions and the annotation review.
Each panel is one TOML file in a ``bruegel_panels`` directory next to a source's ``bruegel.toml``;
the file name is the panel ID. Bruegel reads the files on every request and writes edits back to
them, leaving commits to the annotator.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .annotation_projects import zone_choices

PANEL_DIRECTORY = "bruegel_panels"
DEFAULT_MINIMUM_CELL_TRANSCRIPTS = 20
DEFAULT_MINIMUM_POSITIVE_GENES = 1
DEFAULT_AMBIGUITY_MARGIN = 0.25
_ID_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,79}$"
_COLOR_PATTERN = r"^#[0-9a-fA-F]{6}$"


class PanelError(Exception):
    def __init__(self, code: str, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def _clean_genes(value: list[str]) -> list[str]:
    if any(not gene or gene != gene.strip() or len(gene) > 256 for gene in value):
        raise ValueError("genes must be 1-256 characters without outer whitespace")
    if len(value) != len(set(value)):
        raise ValueError("genes must be unique within a group")
    return value


class PanelGroup(_StrictModel):
    name: str = Field(min_length=1, max_length=120)
    genes: list[str] = Field(default_factory=list, max_length=500)
    negative_genes: list[str] = Field(default_factory=list, max_length=500)
    # Display defaults; a browser may override them.
    color: str | None = Field(default=None, pattern=_COLOR_PATTERN)
    size: float | None = Field(default=None, ge=1, le=10)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("group names cannot start or end with whitespace")
        return value

    @field_validator("genes", "negative_genes")
    @classmethod
    def validate_genes(cls, value: list[str]) -> list[str]:
        return _clean_genes(value)

    @model_validator(mode="after")
    def validate_polarities(self) -> PanelGroup:
        overlap = set(self.genes).intersection(self.negative_genes)
        if overlap:
            raise ValueError(
                f"genes cannot be both markers and negative markers: {sorted(overlap)}"
            )
        return self


class Panel(_StrictModel):
    name: str = Field(min_length=1, max_length=120)
    projects: list[str] = Field(default_factory=list, max_length=1000)
    # Zone values (of the linked projects' zone groups) whose cells and transcripts use this panel.
    zones: list[str] = Field(default_factory=list, max_length=100)
    groups: list[PanelGroup] = Field(default_factory=list, max_length=200)
    minimum_cell_transcripts: int = Field(
        default=DEFAULT_MINIMUM_CELL_TRANSCRIPTS, ge=0, le=1_000_000
    )
    minimum_positive_genes: int = Field(default=DEFAULT_MINIMUM_POSITIVE_GENES, ge=1, le=500)
    ambiguity_margin: float = Field(default=DEFAULT_AMBIGUITY_MARGIN, ge=0, le=100)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("panel names cannot start or end with whitespace")
        return value

    @field_validator("projects")
    @classmethod
    def validate_projects(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)) or any(not item or item != item.strip() for item in value):
            raise ValueError("linked project IDs must be unique and non-empty")
        return value

    @field_validator("zones")
    @classmethod
    def validate_zones(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)) or any(not item or item != item.strip() for item in value):
            raise ValueError("zones must be unique and non-empty")
        return value

    @model_validator(mode="after")
    def validate_groups(self) -> Panel:
        names = [group.name for group in self.groups]
        if len(names) != len(set(names)):
            raise ValueError("a panel may contain each group name once")
        return self


class StoredPanel(Panel):
    id: str
    source: str
    revision: str
    #: where a host keeps the panel, as the editor says it (else the source's bruegel_panels
    #: folder, ``<source>/bruegel_panels/<id>.toml``)
    location: str | None = None


class PanelSource(BaseModel):
    """A directory holding a bruegel.toml, where new panels can be created."""

    id: str
    path: str


def panel_revision(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("panel numbers must be finite")
        return repr(value)
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"unsupported panel value: {value!r}")


def panel_to_toml(panel: Panel) -> str:
    """Serialize with stable key order, so edits produce small diffs."""

    lines = [f"name = {_toml_string(panel.name)}", f"projects = {_toml_value(panel.projects)}"]
    if panel.zones:
        lines.append(f"zones = {_toml_value(panel.zones)}")
    for key, default in (
        ("minimum_cell_transcripts", DEFAULT_MINIMUM_CELL_TRANSCRIPTS),
        ("minimum_positive_genes", DEFAULT_MINIMUM_POSITIVE_GENES),
        ("ambiguity_margin", DEFAULT_AMBIGUITY_MARGIN),
    ):
        value = getattr(panel, key)
        if value != default:
            lines.append(f"{key} = {_toml_value(value)}")
    for group in panel.groups:
        lines += [
            "",
            "[[groups]]",
            f"name = {_toml_string(group.name)}",
            f"genes = {_toml_value(group.genes)}",
        ]
        if group.negative_genes:
            lines.append(f"negative_genes = {_toml_value(group.negative_genes)}")
        if group.color is not None:
            lines.append(f"color = {_toml_string(group.color)}")
        if group.size is not None:
            lines.append(f"size = {_toml_value(float(group.size))}")
    return "\n".join(lines) + "\n"


def _read_panel(path: Path, source: str) -> StoredPanel:
    text = path.read_text(encoding="utf-8")
    try:
        raw = tomllib.loads(text)
        panel = Panel.model_validate(raw, strict=False)
    except (tomllib.TOMLDecodeError, ValueError) as error:
        raise PanelError("panel_invalid", f"Panel file {path} is invalid: {error}") from error
    return StoredPanel(
        **panel.model_dump(), id=path.stem, source=source, revision=panel_revision(text)
    )


class ZoneConflict(BaseModel):
    project_id: str
    zone: str
    panel_ids: list[str]

    def message(self) -> str:
        return (
            f"Zone {self.zone!r} of project {self.project_id!r} is claimed by panels "
            f"{', '.join(self.panel_ids)}; each zone follows one panel."
        )


def zone_conflicts(panels: Iterable[StoredPanel]) -> list[ZoneConflict]:
    """Zones that more than one panel linked to the same project claims."""
    claims: dict[tuple[str, str], list[str]] = {}
    for panel in panels:
        for project in panel.projects:
            for zone in panel.zones:
                claims.setdefault((project, zone), []).append(panel.id)
    return [
        ZoneConflict(project_id=project, zone=zone, panel_ids=sorted(ids))
        for (project, zone), ids in sorted(claims.items())
        if len(ids) > 1
    ]


def _raise_conflicts(conflicts: list[ZoneConflict]) -> None:
    if conflicts:
        raise PanelError(
            "panel_zone_conflict", " ".join(conflict.message() for conflict in conflicts)
        )


class PanelStore:
    """Panels in the ``bruegel_panels`` directories of the given source directories."""

    def __init__(self, source_directories: Iterable[Path]) -> None:
        self._sources = sorted({Path(path).resolve() for path in source_directories})

    def sources(self) -> list[PanelSource]:
        return [PanelSource(id=path.name, path=str(path)) for path in self._sources]

    def _files(self) -> dict[str, tuple[Path, str]]:
        files: dict[str, tuple[Path, str]] = {}
        for source in self._sources:
            directory = source / PANEL_DIRECTORY
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.toml")):
                if not re.match(_ID_PATTERN, path.stem):
                    raise PanelError(
                        "panel_invalid", f"Panel file name is not a valid panel ID: {path}"
                    )
                if path.stem in files:
                    raise PanelError(
                        "panel_duplicate",
                        f"Panel ID {path.stem!r} exists in {files[path.stem][0]} and {path}",
                    )
                files[path.stem] = (path, source.name)
        return files

    def panels(self) -> list[StoredPanel]:
        return [_read_panel(path, source) for path, source in self._files().values()]

    def for_project(self, project_id: str) -> list[StoredPanel]:
        linked = [panel for panel in self.panels() if project_id in panel.projects]
        _raise_conflicts([item for item in zone_conflicts(linked) if item.project_id == project_id])
        return linked

    def save(
        self, panel_id: str, panel: Panel, *, expected_revision: str | None, source: str | None
    ) -> StoredPanel:
        """Create (expected_revision None) or replace (matching revision) one panel file."""

        if not re.match(_ID_PATTERN, panel_id):
            raise PanelError(
                "panel_id_invalid", "Panel IDs use lowercase letters, digits, '.', '_' and '-'."
            )
        existing = self._files().get(panel_id)
        if existing is None:
            if expected_revision is not None:
                raise PanelError(
                    "panel_not_found", f"Panel {panel_id!r} no longer exists.", status_code=404
                )
            directory = next((path for path in self._sources if path.name == source), None)
            if directory is None:
                raise PanelError(
                    "panel_source_invalid", "Choose the source the new panel belongs to."
                )
            path = directory / PANEL_DIRECTORY / f"{panel_id}.toml"
            source_name = directory.name
        else:
            path, source_name = existing
            current = panel_revision(path.read_text(encoding="utf-8"))
            if expected_revision != current:
                raise PanelError(
                    "panel_conflict",
                    f"Panel {panel_id!r} changed since it was loaded; reload it before saving.",
                    status_code=412,
                )
        candidate = StoredPanel(**panel.model_dump(), id=panel_id, source="", revision="")
        others = [item for item in self.panels() if item.id != panel_id]
        _raise_conflicts(
            [item for item in zone_conflicts([*others, candidate]) if panel_id in item.panel_ids]
        )
        text = panel_to_toml(panel)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
        return _read_panel(path, source_name)

    def delete(self, panel_id: str, *, expected_revision: str) -> None:
        existing = self._files().get(panel_id)
        if existing is None:
            raise PanelError(
                "panel_not_found", f"Panel {panel_id!r} no longer exists.", status_code=404
            )
        path, _ = existing
        if panel_revision(path.read_text(encoding="utf-8")) != expected_revision:
            raise PanelError(
                "panel_conflict",
                f"Panel {panel_id!r} changed since it was loaded; reload it before deleting.",
                status_code=412,
            )
        path.unlink()


class PanelProject(BaseModel):
    project_id: str
    title: str
    source: str
    # The project's zone vocabulary, which linked panels can claim zones from.
    zones: list[str] = Field(default_factory=list)


class PanelLibraryResponse(BaseModel):
    panels: list[StoredPanel]
    sources: list[PanelSource]
    projects: list[PanelProject]
    zone_conflicts: list[ZoneConflict] = Field(default_factory=list)
    csrf_token: str


class ProjectPanelsResponse(BaseModel):
    panels: list[StoredPanel]


class PanelPutRequest(_StrictModel):
    panel: Panel
    # Required when the panel is new: the source directory it is created in.
    source: str | None = None


def _if_match(value: str | None) -> str | None:
    return value.strip().strip('"') if value else None


class PanelHost(Protocol):
    """Where a host (ALN) keeps a project's panels instead of ``bruegel_panels`` folders: the
    panels a project follows, and a panel of it saved or deleted (by whoever its guard let
    change that project), each checked against the revision it was read at."""

    def for_project(self, project_id: str) -> list[StoredPanel]: ...

    def save(self, project_id: str, panel_id: str, panel: Panel, *,
             expected_revision: str | None) -> StoredPanel: ...

    def delete(self, project_id: str, panel_id: str, *, expected_revision: str) -> None: ...


def register_panel_routes(app: Any, catalog: Any, host: PanelHost | None = None) -> None:
    """Register panel routes; panel directories follow the catalog's current manifests (or a
    host keeps them: ``host``). A project's own panels are read, saved and deleted under the
    project (``/annotations/<project>/panels``), so a host's guard knows whose they are; the
    library (``/panels``) is the folders' only."""

    from fastapi import Header, Request
    from fastapi.responses import JSONResponse, Response

    def store() -> PanelStore:
        return PanelStore(project.root for project in catalog if project.manifest_path.is_file())

    def source_of(project_id: str) -> str:
        return catalog.get(project_id).root.name

    @app.exception_handler(PanelError)
    async def panel_error_handler(_request: Request, error: PanelError) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": error.code, "message": str(error), "details": {}}},
            status_code=error.status_code,
        )

    @app.get("/api/v1/panels", response_model=PanelLibraryResponse)
    def list_panels() -> PanelLibraryResponse:
        catalog.refresh()
        current = store()
        panels = current.panels()
        return PanelLibraryResponse(
            panels=panels,
            sources=current.sources(),
            projects=[
                PanelProject(
                    project_id=project.project_id,
                    title=project.config.title,
                    source=project.root.name,
                    zones=zone_choices(project),
                )
                for project in catalog
                if project.manifest_path.is_file()
            ],
            zone_conflicts=zone_conflicts(panels),
            csrf_token=app.state.csrf_token,
        )

    @app.get("/api/v1/annotations/{project_id}/panels", response_model=ProjectPanelsResponse)
    def project_panels(project_id: str) -> ProjectPanelsResponse:
        if host is not None:
            return ProjectPanelsResponse(panels=host.for_project(project_id))
        return ProjectPanelsResponse(panels=store().for_project(project_id))

    @app.put("/api/v1/annotations/{project_id}/panels/{panel_id}", response_model=StoredPanel)
    def put_project_panel(
        project_id: str,
        panel_id: str,
        body: PanelPutRequest,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> StoredPanel:
        if host is not None:
            return host.save(project_id, panel_id, body.panel,
                             expected_revision=_if_match(if_match))
        return store().save(panel_id, body.panel, expected_revision=_if_match(if_match),
                            source=body.source or source_of(project_id))

    @app.delete("/api/v1/annotations/{project_id}/panels/{panel_id}", status_code=204,
                response_model=None, response_class=Response)
    def delete_project_panel(
        project_id: str, panel_id: str,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> Response:
        revision = _if_match(if_match)
        if revision is None:
            raise PanelError(
                "panel_revision_required", "Deleting a panel requires If-Match.", status_code=428
            )
        if host is not None:
            host.delete(project_id, panel_id, expected_revision=revision)
        else:
            store().delete(panel_id, expected_revision=revision)
        return Response(status_code=204)

    @app.put("/api/v1/panels/{panel_id}", response_model=StoredPanel)
    def put_panel(
        panel_id: str,
        body: PanelPutRequest,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> StoredPanel:
        return store().save(
            panel_id, body.panel, expected_revision=_if_match(if_match), source=body.source
        )

    @app.delete(
        "/api/v1/panels/{panel_id}", status_code=204, response_model=None, response_class=Response
    )
    def delete_panel(
        panel_id: str, if_match: str | None = Header(default=None, alias="If-Match")
    ) -> Response:
        revision = _if_match(if_match)
        if revision is None:
            raise PanelError(
                "panel_revision_required", "Deleting a panel requires If-Match.", status_code=428
            )
        store().delete(panel_id, expected_revision=revision)
        return Response(status_code=204)
