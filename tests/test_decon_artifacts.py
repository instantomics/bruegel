import json

import numpy as np
from scipy import sparse

from bruegel.decon import (
    PreparedDataset,
    PreparedEvaluationDataset,
    PreparedReference,
    PreparedReferenceSample,
    PreparedRegionContrast,
    PreparedRegionContrastGroup,
    PreparedRegionContrastTruth,
    PreparedSpatialObservation,
    normalized_dataset_for_hash,
    spatial_axis_sha256,
    write_dataset_resources,
    write_reference_resources,
)


def _fixture(coordinates: np.ndarray, explicit_negative: np.ndarray):
    reference = PreparedReference(
        dataset_id="reference",
        gene_ids=("g1", "g2"),
        counts=sparse.csr_matrix(np.asarray([[1, 0], [0, 2]], dtype=np.int32)),
        cell_ids=("c1", "c2"),
        sample_ids=("sample", "sample"),
        samples=(PreparedReferenceSample("sample", "cell"),),
        material_types=("cell", "cell"),
        cell_type_ids=("a", "b"),
        annotations=sparse.csr_matrix(np.eye(2, dtype=np.bool_)),
        selected_cell_type_ids=("a", "b"),
    )
    second_reference = PreparedReference(
        dataset_id="second-reference",
        gene_ids=("g2",),
        counts=sparse.csr_matrix(np.asarray([[3], [0], [4]], dtype=np.int64)),
        cell_ids=("d1", "d2", "d3"),
        sample_ids=("second",) * 3,
        samples=(PreparedReferenceSample("second", "nucleus"),),
        material_types=("nucleus",) * 3,
        cell_type_ids=("c", "d"),
        annotations=sparse.csr_matrix(np.asarray([[1, 0], [1, 1], [0, 1]], dtype=np.bool_)),
        selected_cell_type_ids=("c", "d"),
    )
    observations = PreparedDataset(
        dataset_id="fixture--train",
        spatial_gene_ids=("g1", "g2"),
        references=(reference, second_reference),
        spatial=PreparedSpatialObservation(
            counts=sparse.csr_matrix(np.asarray([[1, 1], [2, 0], [0, 3]], dtype=np.int32)),
            bin_ids=("b1", "b2", "b3"),
            sections=("section--tile-0-0",) * 3,
            coordinates=coordinates,
            coordinate_unit="um",
        ),
        reference_complete=True,
    )
    truth = PreparedRegionContrastTruth(
        (
            PreparedRegionContrastGroup(
                "anatomy",
                (
                    PreparedRegionContrast(
                        "complement",
                        np.asarray([True, False, False]),
                        ("a",),
                        "complement",
                        2.0,
                    ),
                    PreparedRegionContrast(
                        "explicit",
                        explicit_negative,
                        ("b",),
                        "explicit",
                        2.0,
                        0.01,
                        np.asarray([False, True, True]),
                    ),
                ),
            ),
        )
    )
    evaluation = PreparedEvaluationDataset(
        observations=observations,
        region_contrast_truth=truth,
        truth_channel_weights={"region_contrast": 1.0},
    )
    return reference, second_reference, observations, evaluation


def test_decon_artifact_writer_handles_shared_reference_and_mask_modes(tmp_path) -> None:
    reference, second_reference, observations, evaluation = _fixture(
        np.asarray([[0, 0], [8, 0], [16, 0]], dtype=np.float64),
        np.asarray([True, False, False]),
    )

    write_reference_resources(tmp_path, (reference, second_reference))
    write_dataset_resources(tmp_path, evaluation)

    metadata = json.loads((tmp_path / "dataset.json").read_text())
    truth_metadata = json.loads((tmp_path / "truth.json").read_text())
    masks = np.load(tmp_path / "region_masks.npy", mmap_mode="r", allow_pickle=False)
    references = metadata["references"]
    assert references[0]["counts"] == {
        "shape": [2, 2],
        "data_slice": [0, 2],
        "indices_slice": [0, 2],
        "indptr_slice": [0, 3],
    }
    assert references[1]["counts"] == {
        "shape": [3, 1],
        "data_slice": [2, 4],
        "indices_slice": [2, 4],
        "indptr_slice": [3, 7],
    }
    assert references[0]["annotations"] == {"shape": [2, 2], "slice": [0, 4]}
    assert references[1]["annotations"] == {"shape": [3, 2], "slice": [4, 10]}
    data = np.load(tmp_path / "reference_counts_data.npy", allow_pickle=False)
    indices = np.load(tmp_path / "reference_counts_indices.npy", allow_pickle=False)
    indptr = np.load(tmp_path / "reference_counts_indptr.npy", allow_pickle=False)
    annotations = np.load(tmp_path / "reference_annotations.npy", allow_pickle=False)
    for index, expected in enumerate((reference, second_reference)):
        count_metadata = references[index]["counts"]
        reconstructed = sparse.csr_matrix(
            (
                data[slice(*count_metadata["data_slice"])],
                indices[slice(*count_metadata["indices_slice"])],
                indptr[slice(*count_metadata["indptr_slice"])],
            ),
            shape=tuple(count_metadata["shape"]),
        )
        np.testing.assert_array_equal(reconstructed.toarray(), expected.counts.toarray())
        annotation_metadata = references[index]["annotations"]
        reconstructed_annotations = annotations[slice(*annotation_metadata["slice"])].reshape(
            annotation_metadata["shape"]
        )
        np.testing.assert_array_equal(reconstructed_annotations, expected.annotations.toarray())
    assert annotations.dtype == np.bool_
    assert truth_metadata["spatial_bin_ids_sha256"] == spatial_axis_sha256(
        observations.spatial.bin_ids
    )
    assert [item["mask_role"] for item in truth_metadata["region_masks"]["masks"]] == [
        "negative",
        "negative",
        "explicit_positive",
    ]
    assert isinstance(masks, np.memmap)
    assert masks.flags.c_contiguous
    np.testing.assert_array_equal(
        masks,
        [[True, False, False], [True, False, False], [False, True, True]],
    )


def test_hash_normalization_matches_the_contiguous_task_load_layout() -> None:
    coordinates = np.asfortranarray([[0, 0], [8, 0], [16, 0]], dtype=np.float64)
    strided_mask = np.asarray([[True, False], [False, False], [False, False]])[:, 0]
    assert not coordinates.flags.c_contiguous and not strided_mask.flags.c_contiguous
    *_, evaluation = _fixture(coordinates, strided_mask)

    normalized = normalized_dataset_for_hash(evaluation)

    spatial = normalized.observations.spatial
    assert spatial.coordinates.dtype == np.float32 and spatial.coordinates.flags.c_contiguous
    for group in normalized.region_contrast_truth.groups:
        for contrast in group.contrasts:
            masks = (contrast.negative_bin_mask, contrast.positive_bin_mask)
            assert all(mask is None or mask.flags.c_contiguous for mask in masks)
