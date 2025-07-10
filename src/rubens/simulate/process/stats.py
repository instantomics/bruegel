# analysis/stats.py

import numpy as np
import scipy.sparse
from typing import Tuple, Dict, Optional, List

def grouped_stats_2d(
    matrix: np.ndarray,
    row_groups: np.ndarray,
    col_groups: np.ndarray,
    shape: Tuple[int, int],
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the mean and variance for each block defined by row and column groups
    for an N-dimensional matrix.

    The grouping is performed along the first two axes (rows and columns). The
    statistics (mean, var) are computed for all remaining dimensions.

    Args:
        matrix (np.ndarray): N-D array to be aggregated. The first dimension
            corresponds to rows, the second to columns.
            Shape: (R, C, D1, D2, ...).
        row_groups (np.ndarray): 1D array of length R with row group indices.
        col_groups (np.ndarray): 1D array of length C with column group indices.
        shape (Tuple[int, int]): A tuple (num_row_groups, num_col_groups).
        eps (float): A small epsilon for numerical stability.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - mean_matrix: N-D array of shape (num_row_groups, num_col_groups, D1, D2, ...).
            - var_matrix: N-D array of shape (num_row_groups, num_col_groups, D1, D2, ...).
    """
    if matrix.ndim < 2:
        raise ValueError("Input `matrix` must have at least 2 dimensions.")
    
    # 1. Setup shapes and output arrays
    R, C = matrix.shape[0], matrix.shape[1]
    extra_dims_shape = matrix.shape[2:]
    num_row_groups, num_col_groups = shape
    
    final_shape = (num_row_groups, num_col_groups) + extra_dims_shape
    
    group_sums = np.zeros(final_shape, dtype=np.float64)
    group_sq_sums = np.zeros(final_shape, dtype=np.float64)
    counts = np.zeros((num_row_groups, num_col_groups), dtype=int)

    # 2. Create index grids for vectorized operation.
    # This creates two (R, C) arrays. The first contains the corresponding
    # row group for each cell, and the second contains the column group.
    row_group_grid, col_group_grid = np.meshgrid(
        row_groups, col_groups, indexing='ij'
    )
    
    # 3. Perform the grouped summation using the highly efficient np.add.at.
    # It iterates through the (R, C) grid, takes the group indices from our
    # grids, and adds the corresponding value from the matrix.
    # This works for N-D because `matrix`'s trailing dimensions are handled automatically.
    indices = (row_group_grid, col_group_grid)
    np.add.at(group_sums, indices, matrix)
    np.add.at(group_sq_sums, indices, matrix**2)
    
    # We also need to get the count for each group
    np.add.at(counts, indices, 1)

    # 4. Calculate mean and variance
    stable_counts = counts + eps
    # Reshape counts to broadcast correctly across the extra dimensions
    broadcast_counts = stable_counts.reshape(
        counts.shape + (1,) * len(extra_dims_shape)
    )

    mean_matrix = group_sums / broadcast_counts
    var_matrix = (group_sq_sums / broadcast_counts) - (mean_matrix**2)
    var_matrix = np.maximum(var_matrix, 0.0)  # Ensure non-negativity

    return mean_matrix.astype(matrix.dtype), var_matrix.astype(matrix.dtype)



import numpy as np
from typing import Dict, Optional

def calculate_cell_cluster_stats(
    Z_sample: np.ndarray,
    L_sample: np.ndarray,
    n_cell_clusters: int,
    cell_axis: int = -1,
    Z_weight_sample: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Calculates statistics for a single sample based on cell cluster assignments.

    This function is robust to the input shape of Z_sample, as long as the
    axis corresponding to cells is specified. It computes the mean, variance,
    cluster proportions, and optional mean of weights.

    Args:
        Z_sample (np.ndarray): Secondary data for which to compute stats.
            Example shape: (n_other_features, n_cells).
        L_sample (np.ndarray): Cell cluster labels, shape (n_cells,).
        n_cell_clusters (int): The number of cell clusters (k).
        cell_axis (int): The axis in Z_sample corresponding to cells. Defaults to -1.
        Z_weight_sample (Optional[np.ndarray]): Optional weights for Z_sample. Must have
            the same shape as Z_sample. This is used to compute the mean
            weight per cluster, not to weight Z_sample itself.

    Returns:
        Dict[str, np.ndarray]: A dictionary containing:
            - 'Zr': Mean of Z_sample per cluster.
            - 'Zr_var': Variance of Z_sample per cluster.
            - 'Lc': Proportions of cells in each cluster.
            - 'Zr_weight': Mean of Z_weight_sample per cluster (or ones if not provided).
    """
    # --- 1. Validation and Setup ---
    n_cells = Z_sample.shape[cell_axis]
    if n_cells != len(L_sample):
        raise ValueError(
            f"Size of Z_sample along cell_axis {cell_axis} ({n_cells}) "
            f"does not match length of L_sample ({len(L_sample)})."
        )

    if Z_weight_sample is not None and Z_weight_sample.shape != Z_sample.shape:
        raise ValueError("Shape of Z_weight_sample must match Z_sample.")

    # --- 2. Calculate Proportions and Counts ---
    counts = np.bincount(L_sample, minlength=n_cell_clusters)
    Zrc = counts / n_cells  # Proportions are based on actual counts

    # Reshape counts for stable broadcasting in divisions
    stable_counts = counts + 1e-8
    broadcast_shape = [1] * Z_sample.ndim
    broadcast_shape[cell_axis] = n_cell_clusters
    stable_counts_b = stable_counts.reshape(broadcast_shape)

    # --- 3. Helper for Grouped Summation ---
    def _grouped_sum(data: np.ndarray) -> np.ndarray:
        """Sums data along cell_axis, grouped by L_sample labels."""
        target_shape = list(data.shape)
        target_shape[cell_axis] = n_cell_clusters
        sums = np.zeros(target_shape, dtype=data.dtype)
        
        # Use np.add.at for efficient, in-place summation
        data_moved = np.moveaxis(data, cell_axis, 0)
        sums_moved = np.moveaxis(sums, cell_axis, 0)
        np.add.at(sums_moved, L_sample, data_moved)
        
        return np.moveaxis(sums_moved, 0, cell_axis)

    # --- 4. Calculate Mean (Zr) and Variance (Zr_var) ---
    Zr_sums = _grouped_sum(Z_sample)
    Zr = Zr_sums / stable_counts_b
    
    # Variance: Var(Z) = E[Z^2] - (E[Z])^2
    Zr_sq_sums = _grouped_sum(Z_sample**2)
    mean_of_squares = Zr_sq_sums / stable_counts_b
    Zr_var = mean_of_squares - Zr**2
    Zr_var = np.maximum(Zr_var, 0.0)  # Correct for potential floating point errors

    return {"Zr": Zr, "Zr_var": Zr_var, "Zrc": Zrc}



def calculate_gene_cluster_stats(
    A_sample: np.ndarray, 
    B_labels: np.ndarray, 
    n_gene_clusters: int,
    gene_axis: int = -1
) -> Dict[str, np.ndarray]:
    """
    Calculates statistics for a sample based on gene cluster assignments.

    This function is robust to the input shape of A_sample, as long as the
    axis corresponding to genes is specified.

    Args:
        A_sample (np.ndarray): Secondary data. For example, shape could be
            (n_features, n_genes) or (n_cells, n_genes).
        B_labels (np.ndarray): Gene cluster labels, shape (n_genes,).
        n_gene_clusters (int): Number of gene clusters.
        gene_axis (int): The axis in A_sample that corresponds to genes. 
                         Defaults to -1 (the last axis).

    Returns:
        Dict[str, np.ndarray]: A dictionary containing:
            - 'Ar': Cluster means. Shape will be the same as A_sample but with
                    the gene_axis replaced by n_gene_clusters.
            - 'Bc': Proportions of genes in each cluster.
    """
    # Validate that the specified axis size matches the number of labels
    n_genes = A_sample.shape[gene_axis]
    if n_genes != len(B_labels):
        raise ValueError(
            f"The size of A_sample along gene_axis {gene_axis} ({n_genes}) does not "
            f"match the length of B_labels ({len(B_labels)})."
        )

    # --- Calculate Proportions (same as before) ---
    counts = np.bincount(B_labels, minlength=n_gene_clusters)
    Arc = counts / n_genes
    
    # --- Calculate Means (now robust to axis) ---
    
    # Use np.add.at for a very efficient and explicit grouped sum.
    # It avoids matrix multiplication and is often more intuitive for this task.
    
    # 1. Create a zero-filled array to store the sums. Its shape will be
    #    like A_sample, but with the gene_axis replaced by n_gene_clusters.
    target_shape = list(A_sample.shape)
    target_shape[gene_axis] = n_gene_clusters
    Ar_sums = np.zeros(target_shape, dtype=A_sample.dtype)

    # 2. To use np.add.at, we need the axis-to-be-summed-over to be first.
    #    We use np.moveaxis to temporarily rearrange the array.
    A_moved = np.moveaxis(A_sample, gene_axis, 0)
    Ar_sums_moved = np.moveaxis(Ar_sums, gene_axis, 0)
    
    # 3. Perform the summation: for each item in B_labels (the index),
    #    add the corresponding slice from A_moved into Ar_sums_moved.
    np.add.at(Ar_sums_moved, B_labels, A_moved)
    
    # 4. Move the axes back to their original order
    Ar_sums = np.moveaxis(Ar_sums_moved, 0, gene_axis)
    
    # 5. Divide by counts to get the mean, using broadcasting.
    #    We need to reshape counts to align with the correct axis for division.
    broadcast_shape = [1] * A_sample.ndim
    broadcast_shape[gene_axis] = n_gene_clusters
    stable_counts = counts.reshape(broadcast_shape) + 1e-8
    
    Ar = Ar_sums / stable_counts

    return {"Ar": Ar, "Arc": Arc}
