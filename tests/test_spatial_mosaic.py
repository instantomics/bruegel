import numpy as np

from bruegel.spatial_mosaic import assign_spatial_mosaic, summarize_mosaic_tiles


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
