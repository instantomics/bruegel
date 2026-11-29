from __future__ import annotations

import math
from itertools import pairwise

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DepthRange(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def ordered(self) -> DepthRange:
        if self.end < self.start:
            raise ValueError("Depth range must be ordered")
        return self


class DepthAxis(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    positions: list[float] = Field(min_length=2, max_length=512)
    unit: str = "plane"
    # Edges are in the transcript depth column's units; positions are display coordinates.
    transcript_edges: list[float]
    initial: int = Field(default=0, ge=0)
    # the whole depth at first (every slice, all transcripts shown; a host's choice), rather
    # than the slice ``initial`` alone
    initial_all: bool = False

    @model_validator(mode="after")
    def validate_axis(self) -> DepthAxis:
        if self.unit not in {"plane", "µm"}:
            raise ValueError("Depth unit must be plane or µm")
        for values in (self.positions, self.transcript_edges):
            if not all(math.isfinite(value) for value in values) or any(
                b <= a for a, b in pairwise(values)
            ):
                raise ValueError("Depth positions and edges must be finite and increasing")
        if len(self.transcript_edges) != len(self.positions) + 1:
            raise ValueError("Each depth plane needs lower and upper transcript edges")
        if self.initial >= len(self.positions):
            raise ValueError("Initial depth is outside the axis")
        return self

    def selection(self, depth: DepthRange | None) -> DepthRange:
        selected = depth or DepthRange(start=0, end=len(self.positions) - 1)
        if selected.end >= len(self.positions):
            raise ValueError("Selected depth is outside the project stack")
        return selected

    def filters(self, column: str, depth: DepthRange | None) -> list[tuple]:
        selected = self.selection(depth)
        return [
            (column, ">=", self.transcript_edges[selected.start]),
            (
                column,
                "<=" if selected.end == len(self.positions) - 1 else "<",
                self.transcript_edges[selected.end + 1],
            ),
        ]
