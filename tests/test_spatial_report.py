from __future__ import annotations

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from bruegel.spatial_report import (
    compute_gene_module_scores,
    plot_exclusion_support,
    plot_module_grid,
    plot_mosaic_splits,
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
