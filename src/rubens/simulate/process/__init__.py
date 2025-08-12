# analysis/pipeline.py

import numpy as np
import tqdm
import xarray as xr
from typing import Dict, Any, Optional

# Import the refactored, single-responsibility functions
from .preprocessing import preprocess_for_pca
from .clustering import perform_batched_cell_pca_kmeans, perform_hierarchical_gene_clustering
from .stats import calculate_cell_cluster_stats, calculate_gene_cluster_stats, grouped_stats_2d

from rubens.simulate.simulate import StackedSimulationResults, ProcessConfig
import logging

logger = logging.getLogger(__name__)

def pad_to_shape(array, target_shape, value=0):
    """
    Pads a NumPy array with `value` so it reaches `target_shape`.
    Use -1 in `target_shape` to keep the current size of that dimension.

    Pads only at the end (right side) of each dimension.

    Parameters:
    - array (np.ndarray): Input array.
    - target_shape (tuple): Desired shape. Use -1 to preserve a dimension.
    - value (int or float): Padding value.

    Returns:
    - np.ndarray: The padded array.
    """
    if len(target_shape) != array.ndim:
        raise ValueError("Target shape must match number of dimensions")

    pad_width = []
    for i in range(array.ndim):
        current = array.shape[i]
        target = target_shape[i] if target_shape[i] != -1 else current
        if target < current:
            raise ValueError(f"Target shape {target_shape} is smaller than array shape {array.shape} at dim {i}")
        pad_width.append((0, target - current))  # (before, after)

    return np.pad(array, pad_width=pad_width, mode='constant', constant_values=value)

def cluster_cells_and_get_stats(
    X_all: xr.DataArray,
    Z_all: xr.DataArray,
    n_cell_clusters: int,
    batch_size: int = 2000,
    pca_rank: int = 10,
    kmeans_params: Optional[Dict[str, Any]] = None,
    seeds: Optional[np.ndarray] = None,
    Zmask_all: Optional[xr.DataArray] = None,
    Amask_all: Optional[xr.DataArray] = None,
    n_init:int = 5,
) -> Dict[str, np.ndarray]:
    """
    Orchestrates batched cell clustering and subsequent statistical calculations.
    """
    if kmeans_params is None:
        kmeans_params = {
            "init": "k-means++",
            "device": "cuda:0",
            "max_iter": 500,
            "tol": 1e-4,
            "n_init": n_init
        }

    Zc_all, Zrc_all, Zr_all = [], [], []
    # Zc: [simulation, cell, cell_feature]
    # Zrc: [simulation, cell_cluster, cell_feature]
    # Zr: [simulation, process, cell_cluster, cell_feature]

    subset = (Zmask_all is not None and not Zmask_all.all()) or (
        Amask_all is not None and not Amask_all.all()
    )
    if subset:
        batch_size = 1

    logger.info("Clustering cells and calculating stats in batches...")
    for i in tqdm.tqdm(range(0, len(X_all), batch_size)):
        X_batch = X_all[i : i + batch_size, ..., 0]
        if len(X_batch) == 0:
            continue

        # 1. Preprocessing
        X_batch = preprocess_for_pca(X_batch, scale=False)
        Z_batch = Z_all.values[i : i + batch_size]
        seeds_batch = seeds[i : i + batch_size] if seeds is not None else None

        if subset:
            if Zmask_all is not None:
                X_batch = X_batch[:, Zmask_all[i, :], :]
                Z_batch = Z_batch[:, :, Zmask_all[i, :]]
            if Amask_all is not None:
                X_batch = X_batch[:, :, Amask_all[i, :]]

        # 2. Perform Clustering (PCA + K-Means)
        if not isinstance(X_batch, np.ndarray):
            X_batch = X_batch.values
        U_batch, L_batch = perform_batched_cell_pca_kmeans(
            X_batch, n_cell_clusters, pca_rank, kmeans_params, seeds = seeds_batch
        )

        Zc_all.append(
            np.concatenate([U_batch, L_batch[..., np.newaxis]], axis=-1)
        )  # Shape (n_cells, n_other_features, 2)

        # 3. Calculate Statistics (Averaging)
        for j in range(len(L_batch)):
            stats = calculate_cell_cluster_stats(
                Z_sample=Z_batch[j],
                L_sample=L_batch[j],
                n_cell_clusters=n_cell_clusters,
                cell_axis=-2,
            )
            Zr_all.append(
                np.concatenate([stats["Zr"], stats["Zr_var"]], axis=-1)
            )  # Shape (n_other_features, 2)
            Zrc_all.append(stats["Zrc"][..., np.newaxis])

    if subset:
        # ensure all arrays are padded to the same length
        max_c = Zmask_all.shape[1]
        max_p = Z_all.shape[1]
        Zc_all = [
            pad_to_shape(Zc, (1, max_c, -1), value=0) for Zc in Zc_all
        ]
        Zr_all = [
            pad_to_shape(Zr, (max_p, -1, -1), value=0) for Zr in Zr_all
        ]

    Zr_dims = ["simulation", "process", "cell_cluster", "cell_feature"]
    Zr_coords = {
        "cell_feature": [str(k.item()) for k in Z_all.coords["cell_feature"]] + [str(k.item()) + "_var" for k in Z_all.coords["cell_feature"]],
    }
    Zc_dims = ["simulation", "cell", "cell_feature"]
    Zc_coords = {
        "cell_feature": [*["pc_{}".format(i) for i in range(pca_rank)], "cluster"],
    }

    Zrc_dims = ["simulation", "cell_cluster", "cell_feature"]
    Zrc_coords = {
        "cell_feature": ["cluster_perc"],
    }

    return {
        "Zc": xr.DataArray(
            np.concatenate(Zc_all, axis = 0),
            dims=Zc_dims,
            coords=Zc_coords,
            name="Zc",
        ),
        "Zrc": xr.DataArray(
            np.stack(Zrc_all, axis = 0),
            dims=Zrc_dims,
            coords=Zrc_coords,
            name="Zrc",
        ),
        "Zr": xr.DataArray(
            np.stack(Zr_all, axis = 0),
            dims=Zr_dims,
            coords=Zr_coords,
            name="Zr",
        ),
    }


def cluster_genes_and_get_stats(
    X_all: np.ndarray,
    A_all: np.ndarray,
    n_gene_clusters: int,
    Zmask_all: Optional[np.ndarray] = None,
    Amask_all: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Orchestrates per-sample gene clustering and subsequent statistical calculations.
    """
    Ac_all, Ar_all, Arc_all = [], [], []

    # Normalize for clustering
    X_norm = X_all - X_all.values.min(axis=1, keepdims=True)
    X_norm = X_norm / (X_norm.values.max(axis=1, keepdims=True) + 1e-8)

    logger.info("Clustering genes and calculating stats for each sample...")
    subset = False

    for i in tqdm.tqdm(range(len(X_all))):
        X, A = X_norm[i].values, A_all[i].values

        if Zmask_all is not None:
            X = X[Zmask_all[i, :], :]
        if Amask_all is not None:
            X = X[:, Amask_all[i, :]]
            A = A[:, Amask_all[i, :]]
            subset = True

        # 1. Perform Clustering
        B = perform_hierarchical_gene_clustering(X[..., 0], n_gene_clusters)
        Ac_all.append(B[..., np.newaxis])

        # 2. Calculate Statistics
        # A = (process, gene, feature) => gene_axis = -2
        if A.ndim == 2:
            A = A[..., np.newaxis]
        stats = calculate_gene_cluster_stats(A, B, n_gene_clusters, gene_axis=-2)
        Ar_all.append(stats["Ar"])
        Arc_all.append(stats["Arc"][..., np.newaxis])

    if subset:
        # ensure all arrays are padded to the same length
        max_g = Amask_all.shape[1]
        max_p = A_all.shape[1]

        Ac_all = [
            pad_to_shape(Ac, (max_g, -1), value=0) for Ac in Ac_all
        ]
        Ar_all = [
            pad_to_shape(Ar, (max_p, -1, -1), value=0) for Ar in Ar_all
        ]

    Ar_dims = ["simulation", "process", "gene_cluster", "gene_feature"]
    Ar_coords = {
        "gene_feature": [str(k.item()) for k in A_all.coords["gene_feature"]],
    }
    Ac_dims = ["simulation", "gene", "gene_feature"]
    Ac_coords = {
        "gene_feature": ["cluster"],
    }

    Arc_dims = ["simulation", "gene_cluster", "gene_feature"]
    Arc_coords = {
        "gene_feature": ["cluster_perc"],
    }

    return {
        "Ac": xr.DataArray(
            np.stack(Ac_all, axis = 0),
            dims=Ac_dims,
            coords=Ac_coords,
            name="Ac",
        ),
        "Arc": xr.DataArray(
            np.stack(Arc_all, axis = 0),
            dims=Arc_dims,
            coords=Arc_coords,
            name="Arc",
        ),
        "Ar": xr.DataArray(
            np.stack(Ar_all, axis = 0),
            dims=Ar_dims,
            coords=Ar_coords,
            name="Ar",
        ),
    }


def calculate_grouped_expression_stats(
    X_all: np.ndarray,
    cell_cluster_labels: np.ndarray,
    gene_cluster_labels: np.ndarray,
    n_cell_clusters: int,
    n_gene_clusters: int,
    Zmask_all: Optional[np.ndarray] = None,
    Amask_all: Optional[np.ndarray] = None,
    log_transform: bool = True,
    target_sum_per_1000_genes: float = 1e3,

) -> Dict[str, np.ndarray]:
    """
    Calculates grouped expression statistics using the final cluster assignments.
    """
    X_norm = X_all.values
    X_norm = X_norm / (1e-8 + X_norm.sum(axis=2, keepdims=True)) # lib
    if log_transform:
        X_norm = X_norm * (target_sum_per_1000_genes * X_norm.shape[2] / 1000)
        X_norm = np.log1p(X_norm)

    # import scipy.stats
    # X_norm = scipy.stats.rankdata(X_norm, axis=2, method="average") / X_norm.shape[2]  # rank transform

    X_norm = X_norm - X_norm.min(axis=1, keepdims=True) # min
    X_norm = X_norm / (X_norm.max(axis=1, keepdims=True) + 1e-8) # max

    Xr_all, Xrvar_all = [], []
    shape = (n_cell_clusters, n_gene_clusters)

    logger.info("Calculating final grouped expression statistics...")
    for i in tqdm.tqdm(range(len(X_all))):
        X, L, B = X_norm[i], cell_cluster_labels[i], gene_cluster_labels[i]

        if Zmask_all is not None:
            X = X[Zmask_all[i, :], :]
            L = L[Zmask_all[i, :]]
        if Amask_all is not None:
            X = X[:, Amask_all[i, :]]
            B = B[Amask_all[i, :]]

        Xr, Xrvar = grouped_stats_2d(X, L, B, shape=shape)
        Xr_all.append(Xr)
        Xrvar_all.append(Xrvar)

    Xr_dims = ["simulation", "cell_cluster", "gene_cluster", "expression_feature"]
    Xr_coords = {
        "expression_feature": [str(k.item()) for k in X_all.coords["expression_feature"]] + [str(k.item()) + "_var" for k in X_all.coords["expression_feature"]],
    }

    Xr_all = np.stack(Xr_all, axis=0)
    Xrvar_all = np.stack(Xrvar_all, axis=0)

    if np.any(np.isnan(Xr_all)):
        raise ValueError("NaN values found in Xr_all. Check your input data.")
    if np.any(np.isnan(Xrvar_all)):
        raise ValueError("NaN values found in Xrvar_all. Check your input data.")


    return {"Xr": xr.DataArray(
        np.concatenate([Xr_all, Xrvar_all], axis=-1),
        dims=Xr_dims,
        coords=Xr_coords,
        name="Xr",
    )}


def full_process(
    simulations: StackedSimulationResults,
    config: ProcessConfig,
    seeds=None,
) -> StackedSimulationResults:
    # 1. Cell clustering and stats
    cell_results = cluster_cells_and_get_stats(
        X_all=simulations.X,
        Z_all=simulations.Z,
        n_cell_clusters=config.n_cell_clusters,
        batch_size=config.batch_size,
        pca_rank=config.pca_rank,
        seeds=seeds,
        Zmask_all=simulations.Zmask,
        Amask_all=simulations.Amask,
        n_init=config.n_init,
    )

    for k, v in cell_results.items():
        setattr(simulations, k, v)

    # 2. Gene clustering and stats
    gene_results = cluster_genes_and_get_stats(
        X_all=simulations.X,
        A_all=simulations.A,
        n_gene_clusters=config.n_gene_clusters,
        Zmask_all=simulations.Zmask,
        Amask_all=simulations.Amask,
    )
    for k, v in gene_results.items():
        setattr(simulations, k, v)

    # 3. Grouped expression stats
    expression_stats = calculate_grouped_expression_stats(
        X_all=simulations.X,
        cell_cluster_labels=simulations.Zc.sel(cell_feature="cluster").values.astype(np.int32),
        gene_cluster_labels=simulations.Ac.sel(gene_feature="cluster").values.astype(np.int32),
        n_cell_clusters=config.n_cell_clusters,
        n_gene_clusters=config.n_gene_clusters,
        Zmask_all=simulations.Zmask,
        Amask_all=simulations.Amask,
        log_transform=config.log_normalize,
        target_sum_per_1000_genes=config.target_sum_per_1000_genes,
    )
    for k, v in expression_stats.items():
        setattr(simulations, k, v)

    return simulations
