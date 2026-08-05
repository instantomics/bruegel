from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from bruegel.spatial_histology import detect_hne_vein_regions
from bruegel.spatial_report import (
    compute_gene_module_scores,
    plot_exclusion_support,
    plot_module_grid,
    plot_mosaic_splits,
    plot_registered_spatial_categories,
    plot_registered_transcript_categories,
    plot_spatial_values,
    select_zoom_extent,
)


def _adata():
    obs = pd.DataFrame(index=["a", "b", "c", "d"])
    var = pd.DataFrame(index=pd.Index(["GeneA", "GeneB", "GeneC"], name="gene"))
    adata = ad.AnnData(obs=obs, var=var)
    adata.layers["counts"] = sparse.csr_matrix(
        np.asarray([[5, 0, 5], [0, 5, 5], [1, 1, 8], [0, 0, 0]], dtype=np.int32)
    )
    return adata


def test_compute_gene_module_scores_reports_missing_genes_and_normalizes():
    scores = compute_gene_module_scores(
        _adata(), {"first": ("GeneA", "missing"), "second": ("GeneB",)}
    )
    np.testing.assert_allclose(scores["first"].iloc[:3], np.log1p([5000, 0, 1000]))
    assert scores.iloc[3].eq(0).all()
    assert scores.attrs["genes_found"]["first"] == ["GeneA"]
    assert scores.attrs["genes_missing"]["first"] == ["missing"]


def test_zoom_selection_prefers_local_signal_cluster():
    coordinates = np.asarray([[0, 0], [1, 0], [10, 10], [11, 10]], dtype=float)
    extent = select_zoom_extent(coordinates, [0, 0, 5, 5], width=4)
    assert extent[0, 0] >= 8
    assert extent[1, 0] >= 8


def test_static_spatial_report_figures_construct():
    coordinates = np.asarray([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
    values = np.asarray([0, 1, 2, 3], dtype=float)
    figures = [
        plot_spatial_values(coordinates, values, bin_size=1),
        plot_module_grid(
            coordinates,
            pd.DataFrame({"a": values, "b": values[::-1]}),
            bin_size=1,
            ncols=2,
        ),
        plot_exclusion_support(coordinates, values > 1, bin_size=1),
        plot_mosaic_splits(
            coordinates,
            ["train", "validation", "test", "train"],
            support_mask=values > 1,
        ),
    ]
    assert all(figure.axes for figure in figures)
    for figure in figures:
        plt.close(figure)


def test_registered_categories_reject_missing_colors():
    coordinates = np.asarray([[0, 0], [1, 1]], dtype=float)
    with np.testing.assert_raises_regex(ValueError, "missing labels"):
        plot_registered_spatial_categories(
            "unused.tif",
            coordinates,
            ["portal", "central"],
            category_colors={"portal": "red"},
            microns_per_pixel=1,
            bin_size=1,
            extents=[[0, 2], [0, 2]],
        )


def test_registered_transcript_categories_overlay_selected_genes():
    figure = plot_registered_transcript_categories(
        np.arange(100, dtype=np.float32).reshape(10, 10),
        np.asarray([[11.0, 22.0], [13.0, 24.0], [15.0, 26.0]]),
        ["GeneA", "GeneB", "other"],
        category_colors={"GeneA": "#ff0000", "GeneB": "#0000ff"},
        image_origin_um=(10.0, 20.0),
        pixel_size_um=(1.0, 1.0),
        point_sizes={"GeneA": 3.0, "GeneB": 7.0},
    )

    axis = figure.axes[0]
    assert len(axis.collections) == 2
    assert axis.get_xlim() == (10.0, 20.0)
    assert axis.get_ylim() == (30.0, 20.0)
    plt.close(figure)


def test_hne_vein_detection_classifies_disjoint_zonation_regions():
    image = np.full((48, 48, 3), [0.45, 0.15, 0.55], dtype=np.float32)
    image[7:14, 7:14] = 0.95
    image[31:38, 31:38] = [0.7, 0.2, 0.25]
    grid = np.asarray([(row, col) for row in range(6) for col in range(6)])
    pixels = grid[:, ::-1] * 8 + 4
    portal = np.where(grid[:, 0] < 3, 2.0, 0.0)
    central = np.where(grid[:, 0] >= 3, 2.0, 0.0)

    result = detect_hne_vein_regions(
        image,
        pixels,
        grid,
        portal,
        central,
        microns_per_pixel=1,
        bin_size_um=8,
        analysis_microns_per_pixel=1,
        white_fraction_min=0.2,
        red_fraction_min=0.2,
        min_component_bins=1,
        inclusion_radius_um=12,
        zonation_inner_radius_um=8,
        zonation_outer_radius_um=20,
    )

    observations = result.observations
    assert set(result.components["vein_type"]) == {"portal", "central"}
    assert len(result.components) == 2
    assert observations["vein_core"].sum() >= 2
    assert not (observations["portal_vein_allowed"] & observations["central_vein_allowed"]).any()
    assert observations["vascular_allowed"].equals(
        observations["portal_vein_allowed"] | observations["central_vein_allowed"]
    )
