import numpy as np

from bruegel.spatial_mosaic import (
    assign_spatial_mosaic,
    partition_spatial_mosaic,
    summarize_mosaic_tiles,
)


def test_spatial_mosaic_has_stable_boundaries_and_diagonal_groups() -> None:
    coordinates = np.asarray(
        [
            [0.0, 0.0],
            [511.999, 1.0],
            [512.0, 1.0],
            [1.0, 512.0],
            [-0.001, 1.0],
        ]
    )
    mosaic = assign_spatial_mosaic(
        coordinates,
        tile_size=512.0,
        group_count=3,
    )
    np.testing.assert_array_equal(
        mosaic.tile_indices,
        [[0, 0], [0, 0], [1, 0], [0, 1], [-1, 0]],
    )
    np.testing.assert_array_equal(mosaic.group_indices, [0, 0, 1, 1, 2])
    np.testing.assert_allclose(mosaic.tile_bounds(1, 2), [512, 1024, 1024, 1536])

    summary = summarize_mosaic_tiles(mosaic)
    assert {tuple(row) for row in summary} == {
        (-1, 0, 2, 1),
        (0, 0, 0, 2),
        (0, 1, 1, 1),
        (1, 0, 1, 1),
    }


def test_spatial_mosaic_matches_source_legacy_assignment_at_large_origins() -> None:
    origin = np.asarray([1.0e12, -2.0e12])
    tile_size = np.asarray([512.0, 768.0])
    scaled = np.asarray(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0 - 1.0e-7, 1.0 + 1.0e-7],
            [3.25, 2.75],
        ]
    )
    coordinates = origin + scaled * tile_size

    mosaic = assign_spatial_mosaic(
        coordinates,
        tile_size=tile_size,
        group_count=3,
        origin=origin,
    )

    legacy_scaled = (coordinates - origin) / tile_size
    nearest = np.rint(legacy_scaled)
    tolerance = (
        16
        * np.finfo(np.float64).eps
        * np.maximum(1.0, np.maximum(np.abs(coordinates), np.abs(origin)))
        / tile_size
    )
    expected_tiles = np.floor(
        np.where(np.abs(legacy_scaled - nearest) <= tolerance, nearest, legacy_scaled)
    ).astype(np.int64)
    np.testing.assert_array_equal(mosaic.tile_indices, expected_tiles)
    np.testing.assert_array_equal(
        mosaic.group_indices,
        (expected_tiles[:, 0] + expected_tiles[:, 1]) % 3,
    )


def test_partition_spatial_mosaic_labels_and_filters_section_tiles() -> None:
    coordinates = np.asarray(
        [[1000.0, 2000.0], [1008.0, 2000.0], [1512.0, 2000.0], [1000.0, 2768.0]]
    )
    partition = partition_spatial_mosaic(
        coordinates,
        tile_size=(512.0, 768.0),
        group_names=("train", "validation", "test"),
        sections=("P1", "P1", "P1", "P2"),
        min_items_per_tile=2,
    )

    assert partition.tile_ids == (
        "P1--tile-0-0",
        "P1--tile-0-0",
        "P1--tile-1-0",
        "P2--tile-0-1",
    )
    assert partition.group_labels.tolist() == ["train", "train", "validation", "validation"]
    assert partition.included_items.tolist() == [True, True, False, False]
