import numpy as np

from bruegel import detect_nuclear_clusters, distance_to_clusters


def test_dense_patches_are_found_and_distances_are_signed():
    rng = np.random.default_rng(0)
    pixel = 1.0
    image = rng.normal(100, 10, size=(600, 600)).astype(np.float32)
    yy, xx = np.indices(image.shape)
    centres = [(150.0, 150.0), (420.0, 300.0)]
    for x, y in centres:
        image[(xx - x) ** 2 + (yy - y) ** 2 <= 40**2] += 120

    clusters = detect_nuclear_clusters(
        image, microns_per_pixel=pixel, analysis_microns_per_pixel=2.0, min_contrast=1.3
    )

    assert len(clusters) == 2
    found = clusters.sort_values("x_um")[["x_um", "y_um"]].to_numpy()
    assert np.allclose(found, centres, atol=6)
    distance = distance_to_clusters(np.array([[150.0, 150.0], [150.0, 250.0]]), clusters)
    assert distance[0] < -20
    assert 40 < distance[1] < 80
