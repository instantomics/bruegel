# analysis/clustering.py

import numpy as np
import torch
from rubens.simulate.kmeans import BatchedKMeans
from scipy.cluster.hierarchy import fcluster, linkage
from typing import Dict, Any, Optional, Tuple, List

def perform_batched_cell_pca_kmeans(
    X_batch: np.ndarray,
    n_cell_clusters: int,
    pca_rank: int,
    kmeans_params: Dict[str, Any],
    seeds: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Performs PCA and K-Means on a single batch of cell data.

    Returns:
        Tuple[np.ndarray, np.ndarray]: PCA projections (U) and cluster labels (L).
    """
    X_batch_torch = torch.from_numpy(X_batch)
    if X_batch_torch.shape[-1] < pca_rank:
        raise ValueError(f"Batch size {X_batch_torch.shape[-1]} is smaller than PCA rank {pca_rank}.")
        
    X_batch_torch = X_batch_torch - X_batch_torch.mean(dim=-1, keepdim=True)
    if not torch.isfinite(X_batch_torch).all():
        raise ValueError("Input matrix contains non-finite values. Cannot proceed with SVD.")

    torch.manual_seed(seeds[0] if seeds is not None else 0)  # Set seed for reproducibility
    U, S, V = torch.pca_lowrank(X_batch_torch, pca_rank+20, center=True)
    U = U * S[:, None, :]
    U = U[..., :pca_rank]  # Keep only the first pca_rank components

    kmeans = BatchedKMeans(n_clusters=n_cell_clusters, **kmeans_params)
    kmeans.fit(U, seeds = seeds)
    L = kmeans.labels_.cpu().numpy()
    
    return U.cpu().numpy(), L


def perform_hierarchical_gene_clustering(
    X_sample: np.ndarray, n_gene_clusters: int
) -> np.ndarray:
    """
    Performs hierarchical clustering on a single sample of gene data.

    Returns:
        np.ndarray: Gene cluster labels (B).
    """
    # linkage expects (n_obs, n_features), so we transpose X
    corr = np.corrcoef(X_sample.T)  # Shape (n_genes, n_genes)
    corr = np.nan_to_num(corr, nan=1.0, posinf=1.0, neginf=-1.0)  # Handle NaNs and infs
    linkage_matrix = linkage(corr, method="ward")
    B = fcluster(linkage_matrix, t=n_gene_clusters, criterion="maxclust") - 1
    return B