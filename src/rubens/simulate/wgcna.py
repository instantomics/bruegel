import numpy as np
import matplotlib.pyplot as plt
import pandas as pd # Used for plotting and final output formatting
import seaborn as sns # Used for plotting

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA

# =============================================================================
# Helper Function 1: Soft-Thresholding Power Selection (with network_type)
# =============================================================================

def pick_soft_threshold_numpy(
    expression_matrix: np.ndarray, 
    powers_to_check: list = range(1, 21),
    network_type: str = 'unsigned',
    r_squared_cutoff: float = 0.85
):
    """
    Analyzes scale-free topology fit for different soft-thresholding powers.

    Args:
        expression_matrix (np.ndarray): Expression data with samples as rows and genes as columns.
        powers_to_check (list): A list of powers to test.
        network_type (str): 'unsigned' or 'signed'. Determines how adjacency is calculated.
        r_squared_cutoff (float): The desired R^2 cutoff for scale-free topology.

    Returns:
        tuple: A tuple containing:
            - np.ndarray: A structured array with power, R^2, and mean connectivity.
            - int: The suggested power based on the R^2 threshold.
    """
    if network_type not in ['unsigned', 'signed']:
        raise ValueError("network_type must be 'unsigned' or 'signed'")
        
    corr_matrix = np.corrcoef(expression_matrix, rowvar=False)
    
    results = []
    
    print(f"Calculating scale-free topology for a '{network_type}' network...")
    for power in powers_to_check:
        if network_type == 'unsigned':
            adjacency = np.abs(corr_matrix) ** power
        else:  # signed
            adjacency = ((1 + corr_matrix) / 2) ** power
        
        k = adjacency.sum(axis=1)
        
        hist, bin_edges = np.histogram(k, bins=50, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        non_zero_indices = hist > 0
        if np.sum(non_zero_indices) > 1:
            log_k = np.log10(bin_centers[non_zero_indices])
            log_p_k = np.log10(hist[non_zero_indices])
            
            slope, intercept = np.polyfit(log_k, log_p_k, 1)
            predicted_log_p_k = slope * log_k + intercept
            r_sq = 1 - np.sum((log_p_k - predicted_log_p_k)**2) / np.sum((log_p_k - np.mean(log_p_k))**2)
        else:
            r_sq = 0.0

        mean_k = np.mean(k)
        results.append((power, r_sq, mean_k))

    results_dtype = [('Power', int), ('SFT.R.sq', float), ('mean.k', float)]
    results_array = np.array(results, dtype=results_dtype)

    # Plotting code remains the same...
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(results_array['Power'], results_array['SFT.R.sq'], 'o-')
    plt.title(f'Scale-Free Topology Fit ({network_type})')
    plt.xlabel('Soft Threshold (power)')
    plt.ylabel('Scale-Free Fit R^2')
    plt.axhline(y=r_squared_cutoff, color='r', linestyle='--', label=f"R^2={r_squared_cutoff}")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(results_array['Power'], results_array['mean.k'], 'o-')
    plt.title('Mean Connectivity')
    plt.xlabel('Soft Threshold (power)')
    plt.ylabel('Mean Connectivity')
    plt.tight_layout()
    plt.show()
    
    suggested_power_indices = np.where(results_array['SFT.R.sq'] > r_squared_cutoff)[0]
    suggested_power = results_array['Power'][suggested_power_indices[0]] if len(suggested_power_indices) > 0 else None

    if suggested_power:
        print(f"\nSuggested power: {suggested_power} (first power to cross R^2 > {r_squared_cutoff})")
    else:
        print(f"\nNo power reached the R^2 > {r_squared_cutoff} threshold.")

    return results_array, suggested_power

# =============================================================================
# Core WGCNA Function (with network_type)
# =============================================================================

def wgcna_core(
    expression_matrix: np.ndarray, 
    power: int,
    network_type: str = 'unsigned',
    min_module_size: int = 30,
    merge_cut_height: float = 0.2
) -> np.ndarray:
    """
    Implements the core WGCNA algorithm using NumPy arrays.

    Args:
        expression_matrix (np.ndarray): Expression data with samples as rows and genes as columns.
        power (int): The soft-thresholding power.
        network_type (str): 'unsigned' or 'signed'. Determines how adjacency is calculated.
        min_module_size (int): The minimum number of genes for a module.
        merge_cut_height (float): Dissimilarity threshold for merging modules (1 - correlation).

    Returns:
        np.ndarray: A 1D array of module assignments for each gene. Module 0 is for unassigned genes.
    """
    if network_type not in ['unsigned', 'signed']:
        raise ValueError("network_type must be 'unsigned' or 'signed'")
        
    n_genes = expression_matrix.shape[1]
    
    # 1. Adjacency Matrix
    corr_matrix = np.corrcoef(expression_matrix, rowvar=False)
    
    if network_type == 'unsigned':
        adjacency = np.abs(corr_matrix) ** power
    else:  # signed
        adjacency = ((1 + corr_matrix) / 2) ** power
    del corr_matrix

    # Steps 2-5 are identical as they operate on the `adjacency` matrix,
    # regardless of how it was created.
    
    # 2. Topological Overlap Matrix (TOM)
    k = adjacency.sum(axis=1)
    L = adjacency @ adjacency
    k_min = np.minimum(k[:, np.newaxis], k[np.newaxis, :])
    tom = (L + adjacency) / (k_min + 1 - adjacency)
    np.fill_diagonal(tom, 1)
    del L, k, k_min, adjacency
    
    # 3. TOM Dissimilarity & Hierarchical Clustering
    diss_tom = 1 - tom
    del tom
    condensed_diss_tom = squareform(diss_tom, checks=False)
    linkage_matrix = linkage(condensed_diss_tom, method='average')
    del condensed_diss_tom
    
    # 4. Module Detection (Initial Cutting)
    initial_modules = fcluster(linkage_matrix, t=0.99, criterion='distance')
    
    unique_modules, module_counts = np.unique(initial_modules, return_counts=True)
    small_module_labels = unique_modules[module_counts < min_module_size]
    initial_modules[np.isin(initial_modules, small_module_labels)] = 0
    module_labels = initial_modules
    
    # 5. Module Merging based on Eigengene Correlation
    merged = True
    while merged:
        merged = False
        current_module_ids = np.unique(module_labels[module_labels != 0])
        if len(current_module_ids) < 2: break
            
        eigengenes_list = [PCA(n_components=1).fit_transform(expression_matrix[:, module_labels == mid]) 
                           for mid in current_module_ids]
        eigengene_matrix = np.hstack(eigengenes_list)
        
        eigengene_corr = np.corrcoef(eigengene_matrix, rowvar=False)
        eigengene_diss = 1 - eigengene_corr
        
        for i in range(len(current_module_ids)):
            for j in range(i + 1, len(current_module_ids)):
                if eigengene_diss[i, j] < merge_cut_height:
                    module1 = current_module_ids[i]
                    module2 = current_module_ids[j]
                    print(f"   Merging module {module2} into {module1} (dissimilarity: {eigengene_diss[i, j]:.3f})")
                    module_labels[module_labels == module2] = module1
                    merged = True
                    break
            if merged: break

    # Relabel modules to be consecutive integers
    final_modules = np.zeros(n_genes, dtype=int)
    unique_final_ids = np.unique(module_labels[module_labels != 0])
    for i, module_id in enumerate(unique_final_ids):
        final_modules[module_labels == module_id] = i + 1
        
    n_final_modules = len(np.unique(final_modules)) - 1
    
    return final_modules


# =============================================================================
# Example Usage: Comparing Unsigned and Signed Networks
# =============================================================================
if __name__ == '__main__':
    # --- Create a dummy dataset with positively and negatively correlated modules ---
    print("--- Creating a Dummy NumPy Dataset ---")
    n_samples = 80
    n_genes = 2000
    np.random.seed(0)
    
    expr_matrix = np.random.rand(n_samples, n_genes) * 0.4
    gene_names = [f'Gene_{i+1}' for i in range(n_genes)]
    
    # Create a driver for the modules
    module_driver = np.sin(np.linspace(0, 4 * np.pi, n_samples)) * 0.8
    
    # Module 1: Genes 1-100 are POSITIVELY correlated with the driver
    expr_matrix[:, :100] += module_driver[:, np.newaxis]
    
    # Module 2: Genes 101-200 are NEGATIVELY correlated with the driver
    expr_matrix[:, 100:200] -= module_driver[:, np.newaxis]

    print(f"Dummy dataset created with shape {expr_matrix.shape} (samples x genes).\n")
    print("Genes 1-100 are designed to be positively correlated with each other.")
    print("Genes 101-200 are designed to be positively correlated with each other.")
    print("Genes from the first group are ANTI-correlated with genes from the second group.\n")

    # --- Run 1: Unsigned Network ---
    # We expect the two anti-correlated modules might be grouped together.
    print("\n" + "="*50)
    print("--- Running UNSIGNED WGCNA ---")
    print("="*50)
    
    # For unsigned networks, a lower power is often sufficient
    _ , unsigned_power = pick_soft_threshold_numpy(expr_matrix, network_type='unsigned', powers_to_check=range(1,11))
    if unsigned_power is None: unsigned_power = 6
    
    unsigned_modules = wgcna_core_numpy(
        expression_matrix=expr_matrix,
        power=unsigned_power,
        network_type='unsigned',
        min_module_size=20
    )
    unsigned_results = pd.Series(unsigned_modules, index=gene_names)
    print("\n--- Unsigned Network Results ---")
    print("Module sizes:")
    print(unsigned_results.value_counts())
    print("\nNote how genes 1-200, despite being anti-correlated, are likely in the same large module (e.g., Module 1).")
    print(f"Module of Gene 50: {unsigned_results['Gene_50']}")
    print(f"Module of Gene 150: {unsigned_results['Gene_150']}")


    # --- Run 2: Signed Network ---
    # We expect the two anti-correlated modules to be separated.
    print("\n" + "="*50)
    print("--- Running SIGNED WGCNA ---")
    print("="*50)

    # Signed networks often require a higher power to achieve scale-free topology
    _ , signed_power = pick_soft_threshold_numpy(expr_matrix, network_type='signed', powers_to_check=range(1,21))
    if signed_power is None: signed_power = 12

    signed_modules = wgcna_core_numpy(
        expression_matrix=expr_matrix,
        power=signed_power,
        network_type='signed',
        min_module_size=20
    )
    signed_results = pd.Series(signed_modules, index=gene_names)
    print("\n--- Signed Network Results ---")
    print("Module sizes:")
    print(signed_results.value_counts())
    print("\nNote how genes 1-200 are now in two separate modules because their anti-correlation is treated as a weak connection.")
    print(f"Module of Gene 50: {signed_results['Gene_50']}")
    print(f"Module of Gene 150: {signed_results['Gene_150']}")