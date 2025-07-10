# %%
import numpy as np
import math
from dataclasses import dataclass

# --- Utility Functions (Unchanged) ---
def manhattan(x, y):
    return np.abs(x - y[..., None])

def angular(x, y):
    return np.abs((((x - y[..., None]) + math.pi) % (math.tau)) - math.pi)

def gaussian(distance):
    return np.exp(-(distance**2) / 2) / 2.506

def weight(x, knot, basis = gaussian, distance = manhattan, bw = 1.0):
    """Calculates weights for a single module's knots."""
    weights = basis(bw * distance(knot, x))
    # Ensure weights sum to 1 across the knot dimension
    # Add a small epsilon to avoid division by zero if all weights are zero
    weights = weights / (weights.sum(1, keepdims = True) + 1e-9)
    return weights


# --- Configuration (Unchanged) ---
@dataclass
class ModuleSplineParamsConfig:
    """Hyperparameters for generating spline-based effects."""
    n_modules_min: int = 4
    n_modules_max: int = 11
    n_knots_min: int = 2
    n_knots_max: int = 12
    step_p: float = 0.5
    step_scale: float = 0.5
    step_scale_scale: float = 0.0
    sharpness_max: float = 3.0
    sharpness_min: float = 0.5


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
    
    bw: np.ndarray  # This can remain a single array (n_modules, 1)
    gene_module_assignment: np.ndarray
    A_process: np.ndarray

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
        bw=bw,
        gene_module_assignment=gene_module_assignment,
        A_process=A_process,
    )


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

        # Calculate the weights for this module's knots over all z points
        # w_m shape: (n_knots_m, n_z_points)
        w_m = weight(
            z,
            knots_m,
            basis=gaussian,
            distance=manhattan,
            bw=bw_m,
        )

        # Get the process-specific scaling factor for the genes in this module
        # A_process_m shape: (n_genes_in_module,)
        A_process_m = params.A_process[gene_mask]

        # Scale the module's coefficients by the gene-specific factor A_process
        # Using np.outer to create a matrix of scaled coefficients
        # a_scaled_m shape: (n_genes_in_module, n_knots_m)
        a_scaled_m = np.outer(A_process_m, a_unscaled_m)

        # Calculate the effect for all genes in this module at once via matrix multiplication
        # (n_genes_in_module, n_knots_m) @ (n_knots_m, n_z_points) -> (n_genes_in_module, n_z_points)
        # print(a_scaled_m.shape, w_m.shape)  # Debugging line to check shapes
        module_effect = a_scaled_m @ w_m.T
        
        # Place the calculated effects into the correct rows of the final output array
        effect[gene_mask, :] = module_effect

    # The original function returned shape (n_z_points, n_genes), so we transpose
    return effect.T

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
