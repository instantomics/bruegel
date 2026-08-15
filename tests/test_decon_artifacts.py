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
    save_reference_archive,
    spatial_axis_sha256,
    write_dataset_resources,
)


def test_decon_artifact_writer_handles_shared_reference_and_mask_modes(tmp_path) -> None:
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
    observations = PreparedDataset(
        dataset_id="fixture--train",
        spatial_gene_ids=("g1", "g2"),
        references=(reference,),
        spatial=PreparedSpatialObservation(
            counts=sparse.csr_matrix(np.asarray([[1, 1], [2, 0], [0, 3]], dtype=np.int32)),
            bin_ids=("b1", "b2", "b3"),
            sections=("section--tile-0-0",) * 3,
            coordinates=np.asarray([[0, 0], [8, 0], [16, 0]], dtype=np.float64),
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
                        np.asarray([True, False, False]),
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

    save_reference_archive(tmp_path / "reference_counts.npz", (reference,))
    write_dataset_resources(tmp_path, evaluation)

    metadata = json.loads((tmp_path / "dataset.json").read_text())
    truth_metadata = json.loads((tmp_path / "truth.json").read_text())
    masks = np.load(tmp_path / "region_masks.npy", mmap_mode="r", allow_pickle=False)
    assert metadata["references"][0]["counts_key"] == "reference_0_counts"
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
