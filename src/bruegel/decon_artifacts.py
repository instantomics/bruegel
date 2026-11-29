from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from .decon_data import PreparedDataset, PreparedEvaluationDataset, PreparedReference


def write_reference_resources(
    folder: str | Path, references: tuple[PreparedReference, ...]
) -> None:
    if not references:
        raise ValueError("at least one reference is required")
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    for reference in references:
        reference.validate()
    counts_data = np.concatenate([reference.counts.data for reference in references])
    counts_indices = np.concatenate([reference.counts.indices for reference in references])
    counts_indptr = np.concatenate([reference.counts.indptr for reference in references])
    annotations = np.concatenate(
        [
            np.asarray(reference.annotations.toarray(), dtype=np.bool_).ravel()
            for reference in references
        ]
    )
    np.save(root / "reference_counts_data.npy", counts_data, allow_pickle=False)
    np.save(root / "reference_counts_indices.npy", counts_indices, allow_pickle=False)
    np.save(root / "reference_counts_indptr.npy", counts_indptr, allow_pickle=False)
    np.save(
        root / "reference_annotations.npy",
        np.ascontiguousarray(annotations, dtype=np.bool_),
        allow_pickle=False,
    )


def reference_metadata(references: tuple[PreparedReference, ...]) -> list[dict[str, Any]]:
    result = []
    data_offset = 0
    indices_offset = 0
    indptr_offset = 0
    annotations_offset = 0
    for reference in references:
        reference.validate()
        data_end = data_offset + reference.counts.data.size
        indices_end = indices_offset + reference.counts.indices.size
        indptr_end = indptr_offset + reference.counts.indptr.size
        annotations_end = (
            annotations_offset + reference.annotations.shape[0] * reference.annotations.shape[1]
        )
        result.append(
            {
                "dataset_id": reference.dataset_id,
                "gene_ids": list(reference.gene_ids),
                "counts": {
                    "shape": list(reference.counts.shape),
                    "data_slice": [data_offset, data_end],
                    "indices_slice": [indices_offset, indices_end],
                    "indptr_slice": [indptr_offset, indptr_end],
                },
                "cell_ids": list(reference.cell_ids),
                "sample_ids": list(reference.sample_ids),
                "samples": [
                    {
                        "sample_id": sample.sample_id,
                        "material_type": sample.material_type,
                        "metadata": dict(sample.metadata),
                    }
                    for sample in reference.samples
                ],
                "material_types": list(reference.material_types),
                "cell_type_ids": list(reference.cell_type_ids),
                "annotations": {
                    "shape": list(reference.annotations.shape),
                    "slice": [annotations_offset, annotations_end],
                },
                "selected_cell_type_ids": list(reference.selected_cell_type_ids),
                "cell_type_edges": (
                    None
                    if reference.cell_type_edges is None
                    else [list(edge) for edge in reference.cell_type_edges]
                ),
                "cell_type_mapping": dict(reference.cell_type_mapping),
                "metadata": dict(reference.metadata),
                "cell_metadata": {
                    str(key): list(values) for key, values in reference.cell_metadata.items()
                },
            }
        )
        data_offset = data_end
        indices_offset = indices_end
        indptr_offset = indptr_end
        annotations_offset = annotations_end
    return result


def spatial_axis_sha256(bin_ids: tuple[str, ...]) -> str:
    encoded = json.dumps(list(bin_ids), ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def normalized_dataset_for_hash(
    dataset: PreparedEvaluationDataset,
) -> PreparedEvaluationDataset:
    dataset.validate()
    observations = _normalized_observations(dataset.observations)
    # The content hash covers memory layout, and the task loads C-contiguous arrays.
    truth = dataset.region_contrast_truth
    groups = tuple(
        replace(
            group,
            contrasts=tuple(
                replace(
                    contrast,
                    negative_bin_mask=np.ascontiguousarray(contrast.negative_bin_mask),
                    positive_bin_mask=(
                        None
                        if contrast.positive_bin_mask is None
                        else np.ascontiguousarray(contrast.positive_bin_mask)
                    ),
                )
                for contrast in group.contrasts
            ),
        )
        for group in truth.groups
    )
    weights = dataset.truth_channel_weights
    return replace(
        dataset,
        observations=observations,
        region_contrast_truth=replace(truth, groups=groups),
        truth_channel_weights=None if weights is None else dict(sorted(weights.items())),
    )


def normalized_slide_for_hash(observations: PreparedDataset) -> PreparedEvaluationDataset:
    """A whole slide's content as the decon task hashes it: observations, no truth.

    Slides are application datasets; the held-out views they contain carry the
    truth, so the slide itself is hashed as an evaluation dataset without any.
    """
    observations.validate()
    return PreparedEvaluationDataset(observations=_normalized_observations(observations))


def _normalized_observations(observations: PreparedDataset) -> PreparedDataset:
    spatial = observations.spatial
    references = tuple(
        replace(
            reference,
            samples=tuple(
                replace(sample, metadata=_json_round_trip(dict(sample.metadata)))
                for sample in reference.samples
            ),
            cell_type_mapping=dict(sorted(reference.cell_type_mapping.items())),
            metadata=_json_round_trip(dict(reference.metadata)),
            cell_metadata={
                str(key): tuple(values) for key, values in sorted(reference.cell_metadata.items())
            },
        )
        for reference in observations.references
    )
    return replace(
        observations,
        references=references,
        spatial=replace(
            spatial, coordinates=np.ascontiguousarray(spatial.coordinates, dtype=np.float32)
        ),
    )


def write_slide_resources(folder: str | Path, observations: PreparedDataset) -> None:
    """Write a whole slide's counts and metadata, laid out as a view's, without truth."""
    observations.validate()
    _write_observations(Path(folder), observations)


def write_dataset_resources(folder: str | Path, dataset: PreparedEvaluationDataset) -> None:
    dataset.validate()
    root = Path(folder)
    observations = dataset.observations
    _write_observations(root, observations)

    mask_rows = []
    mask_entries = []
    for group in dataset.region_contrast_truth.groups:
        for contrast in group.contrasts:
            common = {
                "group_id": group.group_id,
                "contrast_id": contrast.contrast_id,
                "target_components": list(contrast.target_components),
                "positive_region": contrast.positive_region,
                "ideal_minimum_fold_change": contrast.ideal_minimum_fold_change,
            }
            if contrast.ideal_minimum_abundance is not None:
                common["ideal_minimum_abundance"] = contrast.ideal_minimum_abundance
            for role, mask in (
                ("negative", contrast.negative_bin_mask),
                ("explicit_positive", contrast.positive_bin_mask),
            ):
                if mask is None:
                    continue
                mask_entries.append(
                    {
                        "mask_index": len(mask_rows),
                        "mask_id": f"{group.group_id}:{contrast.contrast_id}:{role}",
                        "mask_role": role,
                        **common,
                    }
                )
                mask_rows.append(np.asarray(mask, dtype=np.bool_))
    region_masks = np.ascontiguousarray(np.stack(mask_rows), dtype=np.bool_)
    np.save(root / "region_masks.npy", region_masks, allow_pickle=False)
    _write_json(
        root / "truth.json",
        {
            "schema_version": 3,
            "channels": ["region_contrast"],
            "truth_channel_weights": {"region_contrast": 1.0},
            "spatial_bin_ids_sha256": spatial_axis_sha256(observations.spatial.bin_ids),
            "region_masks": {
                "dtype": "bool",
                "shape": list(region_masks.shape),
                "axes": ["mask", "spatial_bin"],
                "masks": mask_entries,
            },
        },
    )


def _write_observations(root: Path, observations: PreparedDataset) -> None:
    root.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(root / "spatial_counts.npz", observations.spatial.counts, compressed=True)
    _write_json(
        root / "dataset.json",
        {
            "schema_version": 4,
            "dataset_id": observations.dataset_id,
            "spatial_gene_ids": list(observations.spatial_gene_ids),
            "references": reference_metadata(observations.references),
            "spatial_bin_ids": list(observations.spatial.bin_ids),
            "spatial_sections": list(observations.spatial.sections),
            "coordinates": np.asarray(observations.spatial.coordinates).tolist(),
            "coordinate_unit": observations.spatial.coordinate_unit,
            "reference_complete": observations.reference_complete,
        },
    )


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _json_round_trip(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True))


__all__ = [
    "normalized_dataset_for_hash",
    "reference_metadata",
    "spatial_axis_sha256",
    "write_dataset_resources",
    "write_reference_resources",
]
