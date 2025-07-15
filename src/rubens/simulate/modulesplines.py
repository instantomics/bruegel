# %%
import numpy as np
import math
from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# --- Utility and Basis Functions ---

def manhattan(x, y):
    return np.abs(x - y[..., None]) # shape (n_knots, n_x)

# --- Basis Functions ---
def gaussian_unnormalized(distance):
    """Numerically unstable at high bw if used directly, but fine in log-space."""
    return np.exp(-(distance**2) / 2)

def triangular_basis(distance):
    """A linear, tent-like basis function. Naturally stable."""
    return np.maximum(0, 1 - distance)

# --- Log-space path (for Gaussian) ---
def log_gaussian_unnormalized(distance):
    return -(distance**2) / 2

def weight_logspace(x, knot, bw):
    """Stable weight calculation for bases that need it (like Gaussian)."""
    unnormalized_log_w = log_gaussian_unnormalized(bw * manhattan(knot, x))
    max_log_w = np.max(unnormalized_log_w, axis=1, keepdims=True)
    log_sum_w = max_log_w + np.log(np.sum(np.exp(unnormalized_log_w - max_log_w), axis=1, keepdims=True))
    return unnormalized_log_w - log_sum_w

# --- Direct path (for Triangular) ---
def weight_direct(x, knot, basis, bw):
    """Direct weight calculation for stable bases (like Triangular)."""
    if basis in (triangular_basis, bump_basis):
        bw = len(knot)
    unnormalized_weights = basis(bw * manhattan(knot, x))
    # boundaries
    unnormalized_weights[:, 0] = np.where(
        knot[0] <= x, unnormalized_weights[:, 0], 1.
    )
    unnormalized_weights[:, -1] = np.where(
        knot[-1] >= x, unnormalized_weights[:, -1],1.
    )
    return unnormalized_weights / (unnormalized_weights.sum(axis=1, keepdims=True) + 1e-9)


def bump_basis(distance):
    """
    NEW: A smooth "bump" (Raised Cosine) with compact support.
    It's a cosine wave that goes from 1 down to 0 over a distance of 1.
    """
    # Only calculate the cosine for distances < 1, otherwise it's 0.
    # This ensures compact support.
    return (1 + np.cos(np.pi * distance)) / 2 * (distance < 1)

# --- Configuration (Unchanged) ---
@dataclass
class ModuleSplineParamsConfig:
    """Hyperparameters for generating spline-based effects."""
    n_modules_min: int = 4
    n_modules_max: int = 11
    n_knots_min: int = 2
    n_knots_max: int = 10
    step_p: float = 0.5
    step_scale: float = 0.5
    step_scale_scale: float = 0.0
    sharpness_max: float = 2.5
    sharpness_min: float = 1.
    basis: str = "gaussian"


# --- Parameter Dataclass (MODIFIED) ---
@dataclass
class ModuleSplineEffectParams:
    """
    Parameters defining a spline effect for a process.
    MODIFIED: Now supports a variable number of knots per module.
    """
    n_modules: int
    # MODIFIED: These parameters are now lists, with one entry per module.
    n_knots_per_module: list[int]
    knots_per_module: list[np.ndarray]
    a_unscaled_per_module: list[np.ndarray]
    sharpness: np.ndarray
    bw: np.ndarray
    gene_module_assignment: np.ndarray
    A_process: np.ndarray
    basis: str = "gaussian"

# --- Effect Planning & Calculation (MODIFIED) ---

def plan_spline_effect_params(
    n_genes: int,
    generator: np.random.Generator,
    A_process: np.ndarray,
    config: ModuleSplineParamsConfig,
) -> ModuleSplineEffectParams:
    """
    MODIFIED: Generates parameters for a spline effect where each module
    can have a different number of knots.
    """
    n_modules = generator.integers(low=config.n_modules_min, high=config.n_modules_max)

    # MODIFIED: Generate a different number of knots for each module
    n_knots_per_module_arr = generator.integers(
        low=config.n_knots_min, high=config.n_knots_max, size=n_modules
    )

    # MODIFIED: Initialize lists to store per-module parameters
    knots_list = []
    a_unscaled_list = []

    # MODIFIED: Loop over modules to generate ragged parameters
    for n_k in n_knots_per_module_arr:
        # 1. Generate knots for the current module
        knots = np.linspace(0.0, 1.0, n_k)
        knots_list.append(knots)

        # 2. Generate coefficients for the current module
        if config.step_scale_scale > 0:
            step_scale_val = generator.normal(
                loc=config.step_scale, scale=config.step_scale_scale, size=n_k
            )
        else:
            step_scale_val = config.step_scale

        a = generator.normal(0.0, step_scale_val, size=n_k) * generator.choice(
            [1, -1], size=n_k
        )
        # Cumsum and center the coefficients for this module (axis=0 now)
        a_unscaled = np.cumsum(a) - np.cumsum(a).mean()
        a_unscaled = a_unscaled / a_unscaled.std()  # Normalize to unit variance
        a_unscaled = a_unscaled * generator.normal(0.0, step_scale_val)
        a_unscaled_list.append(a_unscaled)

    # Bandwidth calculation is updated to use the per-module knot counts
    sharpness = generator.uniform(
        low=config.sharpness_min, high=config.sharpness_max, size=(n_modules, 1)
    )
    # n_knots_per_module_arr is (n_modules,), reshape to (n_modules, 1) for broadcasting
    bw = n_knots_per_module_arr[:, None] * np.clip(sharpness, config.sharpness_min, config.sharpness_max)

    gene_module_assignment = generator.choice(np.arange(n_modules), size=(n_genes,), replace=True)

    return ModuleSplineEffectParams(
        n_modules=n_modules,
        n_knots_per_module=list(n_knots_per_module_arr),
        knots_per_module=knots_list,
        a_unscaled_per_module=a_unscaled_list,
        sharpness = sharpness,
        bw=bw,
        gene_module_assignment=gene_module_assignment,
        A_process=A_process,
        basis=config.basis,
    )

def calculate_spline_effect_(a_unscaled, z_values, knots, bw, basis):
    """
    Calculates the spline effect using the appropriate method based on the basis function.
    
    This is the robust, unified function you should use.
    """
    basis_func = basis_str_to_func[basis] if isinstance(basis, str) else basis

    # Check which basis function is being used to choose the correct path
    if basis_func == gaussian_unnormalized:
        # Use the numerically stable log-space path for Gaussians
        log_weights = weight_logspace(z_values, knots, bw=bw)
        weights = np.exp(log_weights)
    else:
        # Use the direct calculation for other stable bases (like triangular)
        weights = weight_direct(z_values, knots, basis=basis_func, bw=bw)
        
    # The final calculation is the same for both paths
    # a_unscaled @ weights is (n_knots,) @ (n_knots, n_z_points) -> (n_z_points,)
    final_spline = a_unscaled[None, :] @ weights.T
    return final_spline[0]


def calculate_spline_effect(z: np.ndarray, params: ModuleSplineEffectParams) -> np.ndarray:
    """
    MODIFIED: Calculates the spline effect using ragged parameters by iterating
    through modules.
    """
    n_genes = len(params.gene_module_assignment)
    # Assuming z is 1D array of evaluation points, e.g., np.linspace(0, 1, 100)
    # The output shape will be (n_genes, len(z))
    effect = np.zeros((n_genes, z.shape[0]))

    # Loop over each module
    for m in range(params.n_modules):
        # Find which genes are assigned to the current module
        gene_mask = (params.gene_module_assignment == m)
        
        # If no genes are in this module, skip
        if not np.any(gene_mask):
            continue

        # Get the parameters specific to this module
        knots_m = params.knots_per_module[m]
        a_unscaled_m = params.a_unscaled_per_module[m]
        bw_m = params.bw[m]
        basis = params.basis

        module_effect = calculate_spline_effect_(
            a_unscaled_m, 
            z, 
            knots_m, 
            bw_m, 
            basis=basis
        )
        
        # Place the calculated effects into the correct rows of the final output array
        effect[gene_mask, :] = module_effect

    A = params.A_process
    # Scale the effect by the process A
    # A is (n_genes,), effect is (n_genes, n_z_points)
    effect = effect * A[:, None]  # Broadcasting A to match effect shape


    # The original function returned shape (n_z_points, n_genes), so we transpose
    return effect.T

basis_str_to_func = {
    "gaussian": gaussian_unnormalized,
    "triangular": triangular_basis,
    "bump": bump_basis,
}

# %%
def demonstrate_sharpness(n_knots = 8, basis = "gaussian", ax = None):
    """
    Generates plots to illustrate the effect of the sharpness parameter.
    """
    # 1. --- Setup a single, fixed module for a clear comparison ---
    N_Z_POINTS = 200

    # The points at which we evaluate the spline
    z_values = np.linspace(0, 1, N_Z_POINTS)
    
    # Fixed knot positions
    knots = np.linspace(0.1, 0.9, n_knots)
    
    # Fixed knot coefficients (the "heights" or values at each knot)
    np.random.seed(42) # for reproducibility
    a_unscaled = np.sin(knots * 3 * np.pi) + np.random.randn(n_knots) * 0.1
    a_unscaled -= a_unscaled.mean() # Center the coefficients

    # 2. --- Define the sharpness values we want to test ---
    # sharpness_values = [0.1, 0.5, 1.0, 2.0, 3.0,5.0, 8.0, 10., 15., 20.0]
    sharpness_values = np.linspace(1., 2.5, 5)  # More gradual range for better visualization
    colors = cm.viridis(np.linspace(0, 1, len(sharpness_values)))

    # 3. --- Create the plots ---
    if ax is None:
        fig, (ax) = plt.subplots(
            1, 1, 
            figsize=(3, 3), 
            sharex=True, 
            gridspec_kw={'height_ratios': [2]}
        )
        # fig.suptitle("Effect of 'Sharpness' on RBF Spline Shape", fontsize=16)

    # --- Plot 1: The Final Spline for different sharpness values ---
    # ax.set_title("Resulting RBF Spline")
    ax.scatter(knots, a_unscaled, c='k', zorder=10, label="Knot Values (Coefficients)")
    
    for i, sharpness in enumerate(sharpness_values):
        # Calculate bandwidth as in your original code
        bw = n_knots * sharpness
        final_spline = calculate_spline_effect_(
            a_unscaled, z_values, knots, bw=bw, basis=basis
        )
        
        ax.plot(z_values, final_spline, label=f"Sharpness = {sharpness}", color=colors[i], lw=2.5)

    # ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_ylabel("Effect Value")


# %%
# --- Example Usage ---
if __name__ == "__main__":
    import polyptich as pp
    pp.setup_ipython()
    N_GENES = 50
    N_Z_POINTS = 100

    # 1. Setup
    generator = np.random.default_rng(7)
    config = ModuleSplineParamsConfig(
        n_modules_min=100,
        n_modules_max=101,
        n_knots_min=2,  # Allow simple linear effects
        n_knots_max=10
    )
    # A random scaling factor for each gene
    A_process = generator.uniform(0.5, 1.5, size=(N_GENES,))
    # The points at which to evaluate the effect
    z_values = np.linspace(0, 1, N_Z_POINTS)

    # 2. Plan the effect parameters
    params = plan_spline_effect_params(
        n_genes=N_GENES,
        generator=generator,
        A_process=A_process,
        config=config,
    )

    # 3. Inspect the generated parameters to verify they are ragged
    print(f"Number of modules: {params.n_modules}")
    print(f"Number of knots per module: {params.n_knots_per_module}")
    print("-" * 30)
    for i, knots in enumerate(params.knots_per_module):
        print(f"Module {i}: {len(knots)} knots, shape of a_unscaled: {params.a_unscaled_per_module[i].shape}")


    # 4. Calculate the effect
    spline_effect = calculate_spline_effect(z_values, params)

    # 5. Check output shape
    # Expected shape: (n_z_points, n_genes) -> (100, 50)
    print("\n" + "-" * 30)
    print(f"Calculated spline effect shape: {spline_effect.shape}")

    # Optional: Plot one of the effects to see what it looks like
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        # Plot the effect for the first 5 genes
        for i in range(min(10, N_GENES)):
            # Find which module this gene belongs to
            module_idx = params.gene_module_assignment[i]
            n_knots = params.n_knots_per_module[module_idx]
            plt.plot(z_values, spline_effect[:, i], label=f"Gene {i} (Module {module_idx}, {n_knots} knots)")
        
        plt.title("Generated Spline/RBF Effects")
        plt.xlabel("z")
        plt.ylabel("Effect")
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.show()

    except ImportError:
        print("\nMatplotlib not found. Skipping plot.")
# %%
