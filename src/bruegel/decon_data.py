from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse

UNKNOWN_COMPONENT = "__unknown__"


def _hash_type(name: str):
    def decorate(cls):
        cls.__iomix_dataset_hash_type__ = f"decon_direct.schema.{name}"
        return cls

    return decorate


def _validate_axis(
    values: Sequence[str],
    name: str,
    length: int | None = None,
    *,
    unique: bool = False,
) -> None:
    if length is not None and len(values) != length:
        raise ValueError(f"{name} has the wrong length")
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"{name} must contain non-empty strings")
    if unique and len(values) != len(set(values)):
        raise ValueError(f"{name} must be unique")


def _validate_csr(matrix: sparse.csr_matrix, name: str) -> None:
    if not sparse.isspmatrix_csr(matrix) or not np.issubdtype(matrix.dtype, np.integer):
        raise TypeError(f"{name} must be integer CSR")
    if not matrix.has_canonical_format or (matrix.data.size and (matrix.data < 0).any()):
        raise ValueError(f"{name} must be canonical and non-negative")


@_hash_type("ReferenceSample")
@dataclass(frozen=True)
class PreparedReferenceSample:
    sample_id: str
    material_type: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> PreparedReferenceSample:
        if not self.sample_id or self.material_type not in {"cell", "nucleus", "unknown"}:
            raise ValueError("reference sample identity or material type is invalid")
        return self


@_hash_type("ReferenceDataset")
@dataclass(frozen=True)
class PreparedReference:
    dataset_id: str
    gene_ids: tuple[str, ...]
    counts: sparse.csr_matrix
    cell_ids: tuple[str, ...]
    sample_ids: tuple[str, ...]
    samples: tuple[PreparedReferenceSample, ...]
    material_types: tuple[str, ...]
    cell_type_ids: tuple[str, ...]
    annotations: sparse.csr_matrix
    selected_cell_type_ids: tuple[str, ...]
    cell_type_edges: tuple[tuple[str, str], ...] | None = None
    cell_type_mapping: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    cell_metadata: Mapping[str, Sequence[Any]] = field(default_factory=dict)

    def validate(self) -> PreparedReference:
        _validate_csr(self.counts, "reference counts")
        _validate_axis(self.gene_ids, "reference genes", self.counts.shape[1], unique=True)
        _validate_axis(self.cell_ids, "reference cells", self.counts.shape[0], unique=True)
        _validate_axis(self.sample_ids, "reference sample IDs", self.counts.shape[0])
        _validate_axis(self.material_types, "reference material types", self.counts.shape[0])
        _validate_axis(self.cell_type_ids, "reference cell types", unique=True)
        _validate_axis(self.selected_cell_type_ids, "selected cell types", unique=True)
        if not self.dataset_id or not self.samples:
            raise ValueError("reference identity and samples must be present")
        known_samples = set()
        for sample in self.samples:
            sample.validate()
            if sample.sample_id in known_samples:
                raise ValueError("reference sample IDs must be unique")
            known_samples.add(sample.sample_id)
        if set(self.sample_ids) - known_samples:
            raise ValueError("reference cells contain unknown samples")
        if set(self.material_types) - {"cell", "nucleus", "unknown", "inherited"}:
            raise ValueError("reference material types are invalid")
        if not sparse.isspmatrix_csr(self.annotations) or self.annotations.shape != (
            self.counts.shape[0],
            len(self.cell_type_ids),
        ):
            raise ValueError("reference annotations must be aligned CSR")
        if not self.annotations.has_canonical_format:
            raise ValueError("reference annotations must be canonical CSR")
        if self.annotations.data.size and (self.annotations.data != 1).any():
            raise ValueError("reference annotations must contain binary memberships")
        if not set(self.selected_cell_type_ids) <= set(self.cell_type_ids):
            raise ValueError("selected reference cell types are unknown")
        if self.cell_type_edges is None and self.selected_cell_type_ids != self.cell_type_ids:
            raise ValueError("flat references must select every cell type")
        if set(self.cell_type_mapping) - set(self.selected_cell_type_ids):
            raise ValueError("cell-type mapping contains unselected IDs")
        for key, values in self.cell_metadata.items():
            if not isinstance(key, str) or not key or len(values) != self.counts.shape[0]:
                raise ValueError("reference cell metadata must align to cells")
        return self

    @property
    def components(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                self.cell_type_mapping.get(value, value) for value in self.selected_cell_type_ids
            )
        )


@_hash_type("SpatialObservation")
@dataclass(frozen=True)
class PreparedSpatialObservation:
    counts: sparse.csr_matrix
    bin_ids: tuple[str, ...]
    sections: tuple[str, ...]
    coordinates: np.ndarray | None = None
    coordinate_unit: str | None = None

    def validate(self, n_genes: int) -> PreparedSpatialObservation:
        _validate_csr(self.counts, "spatial counts")
        _validate_axis(self.bin_ids, "spatial bins", self.counts.shape[0], unique=True)
        _validate_axis(self.sections, "spatial sections", self.counts.shape[0])
        if self.counts.shape[1] != n_genes:
            raise ValueError("spatial counts and genes differ")
        coordinates = np.asarray(self.coordinates)
        if coordinates.shape != (self.counts.shape[0], 2) or not np.isfinite(coordinates).all():
            raise ValueError("spatial coordinates must be finite with shape [bins, 2]")
        if self.coordinate_unit != "um":
            raise ValueError("spatial coordinate unit must be um")
        return self


@_hash_type("DeconDatasetInput")
@dataclass(frozen=True)
class PreparedDataset:
    dataset_id: str
    spatial_gene_ids: tuple[str, ...]
    references: tuple[PreparedReference, ...]
    spatial: PreparedSpatialObservation
    reference_complete: bool

    def validate(self) -> PreparedDataset:
        _validate_axis(self.spatial_gene_ids, "spatial genes", unique=True)
        if (
            not self.dataset_id
            or not self.references
            or not isinstance(self.reference_complete, bool)
        ):
            raise ValueError("dataset identity, references, or completeness is invalid")
        for reference in self.references:
            reference.validate()
        self.spatial.validate(len(self.spatial_gene_ids))
        return self

    @property
    def components(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                component for reference in self.references for component in reference.components
            )
        )

    @property
    def prediction_components(self) -> tuple[str, ...]:
        """Predicted simplex components; an incomplete reference adds `__unknown__`."""
        if self.reference_complete:
            return self.components
        return (*self.components, UNKNOWN_COMPONENT)


@_hash_type("RegionContrast")
@dataclass(frozen=True)
class PreparedRegionContrast:
    contrast_id: str
    negative_bin_mask: np.ndarray
    target_components: tuple[str, ...]
    positive_region: str
    ideal_minimum_fold_change: float
    ideal_minimum_abundance: float | None = None
    positive_bin_mask: np.ndarray | None = None

    def validate(self, dataset: PreparedDataset) -> PreparedRegionContrast:
        negative = np.asarray(self.negative_bin_mask)
        if self.positive_region == "complement":
            if self.positive_bin_mask is not None:
                raise ValueError("complement contrast must not store a positive mask")
            positive = np.logical_not(negative)
        elif self.positive_region == "explicit":
            if self.positive_bin_mask is None:
                raise ValueError("explicit contrast must store a positive mask")
            positive = np.asarray(self.positive_bin_mask)
        else:
            raise ValueError("positive region must be complement or explicit")
        expected = (dataset.spatial.counts.shape[0],)
        if negative.dtype != np.bool_ or positive.dtype != np.bool_:
            raise TypeError("contrast masks must be boolean")
        if negative.shape != expected or positive.shape != expected:
            raise ValueError("contrast masks must align to spatial bins")
        if not negative.any() or not positive.any() or np.logical_and(negative, positive).any():
            raise ValueError("contrast regions must be non-empty and disjoint")
        if not self.contrast_id or not self.target_components:
            raise ValueError("contrast identity and targets must be present")
        if not set(self.target_components) <= set(dataset.prediction_components):
            raise ValueError("contrast targets are absent from the predicted components")
        if not np.isfinite(self.ideal_minimum_fold_change) or self.ideal_minimum_fold_change <= 1:
            raise ValueError("contrast fold change must be finite and greater than one")
        abundance = self.ideal_minimum_abundance
        if abundance is not None and (not np.isfinite(abundance) or not 0 < abundance <= 1):
            raise ValueError("contrast abundance must be in (0, 1]")
        return self


@_hash_type("RegionContrastGroup")
@dataclass(frozen=True)
class PreparedRegionContrastGroup:
    group_id: str
    contrasts: tuple[PreparedRegionContrast, ...]


@_hash_type("RegionContrastTruth")
@dataclass(frozen=True)
class PreparedRegionContrastTruth:
    groups: tuple[PreparedRegionContrastGroup, ...]

    def validate(self, dataset: PreparedDataset) -> PreparedRegionContrastTruth:
        if not self.groups:
            raise ValueError("region contrast truth must not be empty")
        group_ids = set()
        contrast_ids = set()
        for group in self.groups:
            if not group.group_id or not group.contrasts or group.group_id in group_ids:
                raise ValueError("region contrast group identity or contrasts are invalid")
            group_ids.add(group.group_id)
            for contrast in group.contrasts:
                contrast.validate(dataset)
                if contrast.contrast_id in contrast_ids:
                    raise ValueError("contrast IDs must be unique")
                contrast_ids.add(contrast.contrast_id)
        return self


@_hash_type("EvaluationDataset")
@dataclass(frozen=True)
class PreparedEvaluationDataset:
    observations: PreparedDataset
    exact_truth: None = None
    region_contrast_truth: PreparedRegionContrastTruth | None = None
    truth_channel_weights: dict[str, float] | None = None

    def validate(self) -> PreparedEvaluationDataset:
        self.observations.validate()
        if self.exact_truth is not None or self.region_contrast_truth is None:
            raise ValueError("prepared evidence must contain region-contrast truth only")
        self.region_contrast_truth.validate(self.observations)
        if self.truth_channel_weights != {"region_contrast": 1.0}:
            raise ValueError("region-contrast truth weight must be one")
        return self


__all__ = [
    "PreparedDataset",
    "PreparedEvaluationDataset",
    "PreparedReference",
    "PreparedReferenceSample",
    "PreparedRegionContrast",
    "PreparedRegionContrastGroup",
    "PreparedRegionContrastTruth",
    "PreparedSpatialObservation",
]
