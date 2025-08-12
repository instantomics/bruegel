import numpy as np

def preprocess_for_pca(count_matrix: np.ndarray, target_sum_per_1000_genes: float = 1e4, scale: bool = False) -> np.ndarray:
    """
    Simulates Scanpy preprocessing steps up to just before PCA.
    
    Steps:
      1. Normalize each cell to a target total count.
      2. Apply log1p transformation.
      3. Mean-center (zero-center) genes.
      4. Optional: scale genes to unit variance.

    Parameters:
        count_matrix (np.ndarray): Raw count matrix (cells x genes).
        target_sum (float): Total count per cell after normalization.
        scale (bool): Whether to scale each gene to unit variance.

    Returns:
        np.ndarray: Matrix ready for PCA (cells x genes), mean-centered (and optionally scaled).
    """
    if not isinstance(count_matrix, np.ndarray):
        count_matrix = count_matrix.values

    # Step 1: Normalize total counts per cell
    row_sums = count_matrix.sum(axis=-1, keepdims=True) + 1e-8
    normalized = count_matrix / row_sums * (target_sum_per_1000_genes * count_matrix.shape[-1] / 1000)

    # Step 2: Log1p transform
    log_normalized = np.log1p(normalized)

    # Step 3: Mean-center genes
    gene_means = log_normalized.mean(axis=-2, keepdims=True)
    centered = log_normalized - gene_means

    # Step 4: Optionally scale genes to unit variance
    if scale:
        gene_stds = log_normalized.std(axis=-2, ddof=0, keepdims=True)
        gene_stds[gene_stds == 0] = 1
        centered = centered / gene_stds

    return centered