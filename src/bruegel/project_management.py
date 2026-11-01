from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import secrets
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ._shared_files import open_shared

_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$"
_COLOR_PATTERN = r"^#[0-9a-fA-F]{6}$"
_MAX_DEFINITIONS = 200
_MAX_PROJECTS = 10_000
_MAX_TEXT_LENGTH = 4_000

LabelType = Literal["single_choice", "multi_choice", "text", "number", "boolean"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CollectionDefinition(_StrictModel):
    id: str = Field(pattern=_ID_PATTERN)
    name: str = Field(min_length=1, max_length=120)
    color: str | None = Field(default=None, pattern=_COLOR_PATTERN)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("collection names cannot start or end with whitespace")
        return value


class LabelDefinition(_StrictModel):
    id: str = Field(pattern=_ID_PATTERN)
    name: str = Field(min_length=1, max_length=120)
    type: LabelType
    choices: list[str] = Field(default_factory=list, max_length=200)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("label names cannot start or end with whitespace")
        return value

    @model_validator(mode="after")
    def validate_choices(self) -> LabelDefinition:
        controlled = self.type in {"single_choice", "multi_choice"}
        if controlled and not self.choices:
            raise ValueError(f"{self.type} labels require at least one choice")
        if not controlled and self.choices:
            raise ValueError(f"{self.type} labels cannot define choices")
        if any(
            not choice or choice != choice.strip() or len(choice) > 120 for choice in self.choices
        ):
            raise ValueError("label choices must be 1-120 characters without outer whitespace")
        if len(self.choices) != len(set(self.choices)):
            raise ValueError("label choices must be unique")
        return self


class ProjectAssignment(_StrictModel):
    collection_ids: list[str] = Field(default_factory=list, max_length=_MAX_DEFINITIONS)
    labels: dict[str, Any] = Field(default_factory=dict, max_length=_MAX_DEFINITIONS)

    @field_validator("collection_ids")
    @classmethod
    def validate_collection_ids(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("project collection_ids must be unique")
        return value


class ProjectManagementPutRequest(_StrictModel):
    schema_version: Literal[1] = 1
    collections: list[CollectionDefinition] = Field(max_length=_MAX_DEFINITIONS)
    label_definitions: list[LabelDefinition] = Field(max_length=_MAX_DEFINITIONS)
    assignments: dict[str, ProjectAssignment] = Field(max_length=_MAX_PROJECTS)


class ProjectManagementResponse(ProjectManagementPutRequest):
    revision: str
    csrf_token: str


class ProjectManagementError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.details = details or {}


def project_metadata_path() -> Path:
    override = os.environ.get("BRUEGEL_PROJECT_METADATA_PATH")
    if override:
        return Path(override).expanduser().resolve()
    config_home = os.environ.get("XDG_CONFIG_HOME")
    root = Path(config_home).expanduser() if config_home else Path.home() / ".config"
    return (root / "bruegel/project_metadata.json").resolve()


class ProjectMetadataStore:
    """A locked, optimistic store for shared dashboard metadata."""

    def __init__(self, path: Path, project_ids: Callable[[], Iterable[str]]) -> None:
        self.path = path
        self._project_ids = project_ids

    @property
    def project_ids(self) -> frozenset[str]:
        """The projects currently served, which can change while the server runs."""
        return frozenset(self._project_ids())

    def current(self, csrf_token: str) -> ProjectManagementResponse:
        payload = self._read()
        return self._response(payload, csrf_token)

    def replace(
        self,
        request: ProjectManagementPutRequest,
        expected_revision: str,
        csrf_token: str,
    ) -> ProjectManagementResponse:
        with self._lock():
            current = self._read()
            current_revision = _revision(current)
            if expected_revision != current_revision:
                raise ProjectManagementError(
                    "project_metadata_changed",
                    "Project metadata changed since it was loaded. Reload it and try again.",
                    status_code=412,
                    details={"current_revision": current_revision},
                )
            allowed_project_ids = self.project_ids.union(current.assignments)
            unknown_projects = set(request.assignments).difference(allowed_project_ids)
            if unknown_projects:
                raise ValueError(f"assignments name unknown projects: {sorted(unknown_projects)}")
            payload = self._normalize(request)
            self._write(payload)
            return self._response(self._read(), csrf_token)

    def _read(self) -> ProjectManagementPutRequest:
        if not self.path.is_file():
            return ProjectManagementPutRequest(collections=[], label_definitions=[], assignments={})
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            payload = ProjectManagementPutRequest.model_validate(raw)
            return self._normalize(payload)
        except (OSError, json.JSONDecodeError, TypeError, ValueError, ValidationError) as error:
            raise ProjectManagementError(
                "project_metadata_invalid",
                f"Cannot read the shared project metadata library: {error}",
                status_code=500,
            ) from error

    def _normalize(self, payload: ProjectManagementPutRequest) -> ProjectManagementPutRequest:
        collection_ids = [item.id for item in payload.collections]
        _validate_unique_definitions(payload.collections, "collection")
        _validate_unique_definitions(payload.label_definitions, "label")

        collection_positions = {item_id: index for index, item_id in enumerate(collection_ids)}
        labels = {item.id: item for item in payload.label_definitions}
        normalized_assignments: dict[str, ProjectAssignment] = {}
        for project_id, assignment in payload.assignments.items():
            unknown_collections = set(assignment.collection_ids).difference(collection_positions)
            if unknown_collections:
                raise ValueError(
                    f"project {project_id!r} names unknown collections: {sorted(unknown_collections)}"
                )
            unknown_labels = set(assignment.labels).difference(labels)
            if unknown_labels:
                raise ValueError(
                    f"project {project_id!r} names unknown labels: {sorted(unknown_labels)}"
                )
            normalized_labels = {
                label_id: _normalize_label_value(labels[label_id], value)
                for label_id, value in assignment.labels.items()
            }
            normalized = ProjectAssignment(
                collection_ids=sorted(
                    assignment.collection_ids, key=collection_positions.__getitem__
                ),
                labels=normalized_labels,
            )
            if normalized.collection_ids or normalized.labels:
                normalized_assignments[project_id] = normalized

        return ProjectManagementPutRequest(
            collections=payload.collections,
            label_definitions=payload.label_definitions,
            assignments=normalized_assignments,
        )

    def _response(
        self, payload: ProjectManagementPutRequest, csrf_token: str
    ) -> ProjectManagementResponse:
        assignments = dict(payload.assignments)
        for project_id in self.project_ids:
            assignments.setdefault(project_id, ProjectAssignment())
        assignments = dict(sorted(assignments.items()))
        return ProjectManagementResponse(
            **payload.model_dump(exclude={"assignments"}),
            assignments=assignments,
            revision=_revision(payload),
            csrf_token=csrf_token,
        )

    @contextmanager
    def _lock(self) -> Iterator[None]:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.path.with_name(f".{self.path.name}.lock")
            descriptor = open_shared(
                lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
            )
        except OSError as error:
            raise ProjectManagementError(
                "project_metadata_unavailable",
                "Cannot open the shared project metadata lock.",
                status_code=500,
            ) from error
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _write(self, payload: ProjectManagementPutRequest) -> None:
        staging = self.path.with_name(f".{self.path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
        descriptor: int | None = None
        try:
            descriptor = open_shared(
                staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                descriptor = None
                json.dump(
                    _storage_payload(payload),
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(staging, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError as error:
            if descriptor is not None:
                os.close(descriptor)
            raise ProjectManagementError(
                "project_metadata_unavailable",
                "Cannot write the shared project metadata library.",
                status_code=500,
            ) from error
        finally:
            staging.unlink(missing_ok=True)


def register_project_management_routes(app: FastAPI, catalog: Any) -> None:
    """Register shared project-metadata routes on an annotation application."""

    store = ProjectMetadataStore(
        project_metadata_path(), lambda: {project.project_id for project in catalog}
    )
    app.state.project_metadata_store = store

    @app.exception_handler(ProjectManagementError)
    async def project_management_error_handler(
        _request: Request, error: ProjectManagementError
    ) -> JSONResponse:
        return _error_response(error)

    @app.get("/api/v1/project-management", response_model=ProjectManagementResponse)
    def get_project_management(request: Request) -> Response:
        library = store.current(app.state.csrf_token)
        if request.headers.get("if-none-match") == f'"{library.revision}"':
            return Response(status_code=304, headers={"ETag": f'"{library.revision}"'})
        return JSONResponse(
            library.model_dump(mode="json"),
            headers={"ETag": f'"{library.revision}"', "Cache-Control": "no-store"},
        )

    @app.put("/api/v1/project-management", response_model=ProjectManagementResponse)
    def put_project_management(
        body: ProjectManagementPutRequest,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> Response:
        try:
            expected_revision = _expected_revision(if_match)
            library = store.replace(body, expected_revision, app.state.csrf_token)
        except ValueError as error:
            raise ProjectManagementError(
                "project_metadata_invalid", str(error), status_code=422
            ) from error
        return JSONResponse(
            library.model_dump(mode="json"),
            headers={"ETag": f'"{library.revision}"', "Cache-Control": "no-store"},
        )


def _validate_unique_definitions(definitions: list[Any], kind: str) -> None:
    identifiers = [item.id for item in definitions]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"{kind} IDs must be unique")
    names = [item.name.casefold() for item in definitions]
    if len(names) != len(set(names)):
        raise ValueError(f"{kind} names must be unique")


def _normalize_label_value(definition: LabelDefinition, value: Any) -> Any:
    if definition.type == "single_choice":
        if type(value) is not str or value not in definition.choices:
            raise ValueError(f"label {definition.id!r} must be one of its configured choices")
        return value
    if definition.type == "multi_choice":
        if not isinstance(value, list) or any(type(item) is not str for item in value):
            raise ValueError(f"label {definition.id!r} must be an array of choices")
        if len(value) != len(set(value)):
            raise ValueError(f"label {definition.id!r} choices must be unique")
        unknown = set(value).difference(definition.choices)
        if unknown:
            raise ValueError(f"label {definition.id!r} contains unknown choices: {sorted(unknown)}")
        positions = {choice: index for index, choice in enumerate(definition.choices)}
        return sorted(value, key=positions.__getitem__)
    if definition.type == "text":
        if type(value) is not str or len(value) > _MAX_TEXT_LENGTH:
            raise ValueError(
                f"label {definition.id!r} must be text no longer than {_MAX_TEXT_LENGTH} characters"
            )
        return value
    if definition.type == "number":
        if type(value) not in {int, float} or not math.isfinite(value):
            raise ValueError(f"label {definition.id!r} must be a finite number")
        return value
    if type(value) is not bool:
        raise ValueError(f"label {definition.id!r} must be true or false")
    return value


def _storage_payload(payload: ProjectManagementPutRequest) -> dict[str, Any]:
    return payload.model_dump(mode="json", exclude_none=True)


def _revision(payload: ProjectManagementPutRequest) -> str:
    canonical = json.dumps(
        _storage_payload(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _expected_revision(value: str | None) -> str:
    if value is None:
        raise ProjectManagementError(
            "project_metadata_revision_required",
            "Project metadata writes require If-Match.",
            status_code=428,
        )
    revision = value.strip()
    if revision.startswith("W/") or revision == "*" or "," in revision:
        raise ProjectManagementError(
            "project_metadata_revision_invalid",
            "If-Match must contain one strong project metadata revision.",
            status_code=400,
        )
    revision = revision.removeprefix('"').removesuffix('"')
    if len(revision) != 64 or any(character not in "0123456789abcdef" for character in revision):
        raise ProjectManagementError(
            "project_metadata_revision_invalid",
            "If-Match is not a SHA256 project metadata revision.",
            status_code=400,
        )
    return revision


def _error_response(error: ProjectManagementError) -> JSONResponse:
    return JSONResponse(
        {
            "error": {
                "code": error.code,
                "message": str(error),
                "details": error.details,
            }
        },
        status_code=error.status_code,
    )


__all__ = [
    "CollectionDefinition",
    "LabelDefinition",
    "ProjectAssignment",
    "ProjectManagementError",
    "ProjectManagementPutRequest",
    "ProjectManagementResponse",
    "ProjectMetadataStore",
    "project_metadata_path",
    "register_project_management_routes",
]
