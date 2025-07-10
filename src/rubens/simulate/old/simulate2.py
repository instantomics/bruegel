import numpy as np
import splines
import jax
from rubens.simulate import bms
from rubens.simulate import negative_binomial2
from dataclasses import dataclass

EFFECT_TYPES = ["linear", "spline"]

@dataclass
class GenerateZBMSConfig:
    std_scale: float = 1.0
    chance_overall: float = 0.5
    chance_min: float = 0.2
    chance_max: float = 0.5

def _generate_z_bms(
        config: GenerateZBMSConfig,
        generator: np.random.Generator,
        n_cells,
        n_processes
    ):
    expdim = 3
    n_dimensions = n_processes
    a_zooms, a_dimensions = bms.rbf.create_zooms(expdim, n_dimensions, expdim_min=1)
    allowed = [
        (0,),
        (1,),
        (2,),
        (3,),
        (4,),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 3),
        (0, 4),
        (1, 4),
        (0, 1, 2),
    ]
    allowed = [x for x in allowed if max(x) < n_dimensions]

    selected = [dimension in allowed for dimension in a_dimensions]
    a_dimensions = tuple(
        [a_dimensions[i] for i in range(len(a_dimensions)) if selected[i]]
    )
    a_zooms = tuple([a_zooms[i] for i in range(len(a_zooms)) if selected[i]])

    definition = bms.rbf.Definition(
        zooms=a_zooms,
        dimensions=a_dimensions,
        n_dimensions=n_dimensions,
    )

    a_split = bms.rbf.create_a_values(a_zooms, a_dimensions, n_dimensions)

    a_values = dict(zip(zip(a_zooms, a_dimensions), a_split))

    for allowed in allowed:
        std = generator.exponential(config.std_scale)
        chance_overall = generator.random() < config.chance_overall
        chance = generator.uniform(config.chance_min, config.chance_max) * chance_overall

        k = (1, allowed)
        a_values[k] = generator.normal(0, std, size=a_values[k].shape) * (
            generator.random(size=a_values[k].shape) < chance
        )

        k = (2, allowed)
        a_values[k] = generator.normal(0, std, size=a_values[k].shape) * (
            generator.random(size=a_values[k].shape) < chance
        )

    a_split = tuple(a_values.values())

    a_concatenated, splits, shapes = bms.rbf.concatenate_a(a_split)

    Z = bms.grid.sample(
        a_concatenated,
        jax.random.PRNGKey(generator.integers(0, 10000)),
        definition=definition,
        shape=(n_cells,),
        zoom=3,
    )

    return Z, {
        "a_values": a_values,
        "a_split": a_split,
    }

@dataclass
class GenerateZVectorsConfig:
    n_cells: int
    z_ec: np.ndarray = None
    z_types_p: list = None

@dataclass
class GenerateZVectorsOutput:
    Z: np.ndarray
    source: str
    empirical_ixs: np.ndarray = None

def _generate_z_vectors(config, generator: np.random.Generator, n_cells, n_processes):
    n_cells = config.n_cells
    intermediates = {}
    use_empirical_z = (
        "z_ec" in config
        and len(config.z_ec) > 0
        and generator.random() < config.get("z_types_p", [1.0, 0.0])[1]
    )

    if use_empirical_z:
        z_source = "empirical"
        ixs = generator.choice(
            np.arange(len(config.z_ec)), size=(n_cells,), replace=True
        )
        Z = config.z_ec[ixs, :n_processes].T
        empirical_ixs = ixs
    else:
        Z_bms, bms_intermediates = _generate_z_bms(
            generator=generator,
            n_processes=n_processes,
            n_cells=n_cells,
        )
        Z = np.array(Z_bms.T)
        z_source = "synthetic"
        intermediates.update(bms_intermediates)

    return GenerateZVectorsOutput(
        Z=Z,
        source=z_source,
        empirical_ixs = empirical_ixs if use_empirical_z else None,
    )


# SPLINE EFFECTS
def plan_spline_effect_params(
    n_genes,
    generator,
    A_process,
    n_modules_min=10,
    n_modules_max=11,
    n_knots_min=4,
    n_knots_max=12,
    step_p=0.5,
    step_scale=0.5,
    step_scale_scale=0.0,
    sharpness_max=8,
    sharpness_min=1.0,
    n_changes_rate=0.2,
):
    """Generates only the parameters needed for a spline effect."""
    params = {}
    params["n_knots"] = generator.integers(low=n_knots_min, high=n_knots_max)
    params["knots"] = np.linspace(0.0, 1.0, params["n_knots"])
    params["n_modules"] = generator.integers(low=n_modules_min, high=n_modules_max)

    if step_scale_scale > 0:
        step_scale_val = generator.normal(
            loc=step_scale,
            scale=step_scale_scale,
            size=(params["n_modules"], params["n_knots"]),
        )
    else:
        step_scale_val = step_scale

    a = generator.normal(
        0.0, step_scale_val, size=(params["n_modules"], params["n_knots"])
    ) * generator.choice(
        [1, -1],
        size=(params["n_modules"], params["n_knots"]),
    )
    params["a_unscaled"] = (
        np.cumsum(a, axis=1) - np.cumsum(a, axis=1).mean(axis=1)[:, None]
    )

    sharpness = generator.uniform(
        low=sharpness_min, high=sharpness_max, size=(params["n_modules"], 1)
    )
    params["bw"] = params["n_knots"] * np.clip(sharpness, sharpness_min, sharpness_max)

    params["gene_module_assignment"] = generator.choice(
        np.arange(params["n_modules"]), size=(n_genes,), replace=True
    )
    params["A_process"] = A_process  # Store the process assignment for this effect
    return params


def calculate_spline_effect(z, params):
    """Calculates the spline effect using pre-planned parameters."""
    w = splines.weight(
        z,
        params["knots"],
        basis=splines.gaussian,
        distance=splines.manhattan,
        bw=params["bw"],
    )

    gene_module_assignment = params["gene_module_assignment"]
    if params["bw"].ndim == 2:
        w = w[gene_module_assignment, :, :]
    else:
        w = w[None, ...]

    a = params["a_unscaled"][gene_module_assignment, :] * params["A_process"][:, None]
    effect = np.einsum("ij,ikj->ki", a, w)
    return effect


# LINEAR EFFECTS
def plan_linear_effect_params(n_genes, generator, A_process):
    """Generates only the parameters needed for a linear effect."""
    params = {}
    pos = generator.choice([-1, 1], size=(n_genes))
    a = generator.normal(0.0, 1.0, size=(n_genes,)) * A_process
    params["slopes"] = a * pos
    return params


def calculate_linear_effect(z, params):
    """Calculates the linear effect using pre-planned parameters."""
    # effect = (z[:, None]-0.5) * params['slopes']
    effect = (z[:, None]) * params["slopes"]
    return effect


import numpy as np


def logit(p: np.ndarray) -> np.ndarray:
    """Calculates the log-odds (logit) of a probability."""
    # Add a small epsilon to prevent log(0)
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def calculate_combination_probabilities(
    process_probability: np.ndarray,
    process_dependencies: np.ndarray,
    perc_noisy_genes: float = 0.1,
) -> np.ndarray:
    """
    Calculates combination probabilities using a principled log-linear model.

    This method ensures that process_dependencies act as interaction "bonuses"
    on top of the base rates defined by process_probability, preserving the
    marginal probabilities more accurately.

    Args:
        process_probability: Target marginal probability for each process. P(A[i]=True).
        process_dependencies: Symmetric matrix of log-space interaction scores.
        perc_noisy_genes: The fixed probability of a gene belonging to no process.

    Returns:
        A valid probability distribution over all 2^n_processes combinations.
    """
    n_processes = len(process_probability)
    n_combinations = 2**n_processes

    if n_processes > 20:
        print(
            f"Warning: n_processes={n_processes} is large. Calculating "
            f"{n_combinations} combination probabilities will be very slow."
        )

    # 1. Convert base probabilities to log-odds (base scores)
    base_scores = process_probability

    # 2. Calculate the score for each combination
    combination_scores = np.zeros(n_combinations)
    for i in range(n_combinations):
        combination_as_bools = (i & (1 << np.arange(n_processes))) > 0

        # Score from single active processes
        single_score = np.dot(combination_as_bools, base_scores)

        # Score from pairwise interactions
        # This calculates sum_{k<j} dep[k,j] * c[k] * c[j]
        pairwise_score = 0
        if np.sum(combination_as_bools) > 1:
            # Create an outer product to find active pairs
            active_pairs = np.outer(combination_as_bools, combination_as_bools)
            # Sum the dependency scores only for the upper triangle of active pairs
            pairwise_score = np.sum(np.triu(active_pairs * process_dependencies, k=1))

        combination_scores[i] = single_score + pairwise_score

    # 3. Convert scores to probabilities using the softmax function
    # (Subtracting the max score is a trick for numerical stability)
    stable_scores = combination_scores - np.max(combination_scores)
    probs = np.exp(stable_scores)
    probs /= probs.sum()

    # 4. Enforce the `perc_noisy_genes` constraint as a final step
    # This sets the probability of combination '0' and renormalizes the rest.
    if probs[1:].sum() > 1e-9:
        probs[0] = perc_noisy_genes
        probs[1:] = probs[1:] * (1 - perc_noisy_genes) / probs[1:].sum()
    else:  # Handle case where all other probabilities are zero
        probs.fill(0)
        probs[0] = 1.0

    return probs


def sample_from_combinations(
    n_genes: int,
    process_probability: np.ndarray,
    process_dependencies: np.ndarray,
    perc_noisy_genes: float = 0.1,
    generator: np.random.Generator = np.random.default_rng(),
) -> np.ndarray:
    """
    Generates a boolean matrix A by first calculating the probability of all
    2^n process combinations and then sampling from that distribution for each gene.
    """
    n_processes = len(process_probability)

    # 1. Calculate the probability distribution over all combinations
    p_combinations = calculate_combination_probabilities(
        process_probability, process_dependencies, perc_noisy_genes=perc_noisy_genes
    )

    # 2. For each gene, sample one combination index
    n_combinations = 2**n_processes
    combination_indices = generator.choice(
        n_combinations, size=n_genes, p=p_combinations
    )

    # 3. Convert the sampled indices back into the boolean matrix A
    # This is the efficient bitmasking trick from your snippet
    A = ((combination_indices[:, None] & (1 << np.arange(n_processes))) > 0).T

    return A


# --- STEP 1: THE NEW PLANNING FUNCTION ---


def plan_simulation(config, generator):
    """
    Step 1: Generates the latent structure and parameters for the simulation.
    Does not compute the final expression matrix X.
    """
    plan = {"config": config, "intermediates": {}}

    # 1. Determine number of processes
    n_p = generator.poisson(config["poisson_lambda"])
    n_processes = np.clip(n_p, 1, config["max_processes"])
    plan["n_processes"] = n_processes

    # 2. Generate latent cell states (Z)
    z_vectors = _generate_z_vectors(
        config, generator, n_processes
    )
    plan["Z"] = z_vectors.Z
    plan["intermediates"]["Z_generation"] = z_vectors

    # 3. Plan gene-to-process assignments (A)

    perc_noisy_genes = generator.uniform(
        config["perc_noisy_genes_a"], config["perc_noisy_genes_b"]
    )
    overall_dependency = (
        config["overall_dependency_loc"]
        + config["overall_dependency_scale"] * generator.normal()
    )
    process_dependencies = config["process_dependency_loc"] + config[
        "process_dependency_scale"
    ] * generator.normal(size=(n_processes, n_processes))
    process_dependencies = np.triu(process_dependencies, k=1)
    process_dependencies += process_dependencies.T
    process_dependencies += overall_dependency

    process_probability = config["process_probability_loc"] + config[
        "process_probability_scale"
    ] * generator.normal(size=n_processes)

    plan["A"] = sample_from_combinations(
        n_genes=config["n_genes"],
        process_probability=process_probability,
        process_dependencies=process_dependencies,
        perc_noisy_genes=perc_noisy_genes,
        generator=generator,
    )

    plan["P"] = np.any(plan["A"], axis=1)

    # 4. Plan each process effect
    plan["process_definitions"] = []
    for k in range(n_processes):
        A_k = plan["A"][k, :]
        process_def = {}

        if not np.any(A_k):
            process_def["type"] = "none"
            process_def["params"] = None
        else:
            probabilities_k = config["effect_type_probabilities"][k]
            chosen_effect_type = generator.choice(EFFECT_TYPES, p=probabilities_k)
            process_def["type"] = chosen_effect_type

            if chosen_effect_type == "spline":
                process_def["params"] = plan_spline_effect_params(
                    config["n_genes"], generator, A_k, **config["spline_params"]
                )
            elif chosen_effect_type == "linear":
                process_def["params"] = plan_linear_effect_params(
                    config["n_genes"], generator, A_k
                )

        plan["process_definitions"].append(process_def)

    # 5. Plan noise and scaling parameters
    library_lambda = (
        generator.lognormal(
            mean=config["library_lambda_loc"], sigma=0.1, size=(config["n_cells"],)
        )
        * config["n_genes"]
    )
    library_size = generator.poisson(library_lambda, size=(config["n_cells"],))

    gene_baseline = (
        generator.weibull(
            config["gene_baseline_shape"],
            (config["n_genes"]),
        )
        * config["gene_baseline_scale"]
        + config["gene_baseline_shift"]
    )

    dispersion = generator.lognormal(
        mean=config["dispersion_loc"],
        sigma=config["dispersion_scale"],
        size=(config["n_genes"],),
    )

    dispersion = np.ones_like(dispersion)

    plan["noise_and_scale_params"] = {
        "gene_baseline": gene_baseline,
        "dispersion": dispersion,
        "library_size": library_size,
    }

    plan["transcriptome_seed"] = config["seed"]

    plan["fc_scale"] = config.get("fc_scale", 4.0)

    return plan


# --- STEP 2: THE NEW EXECUTION FUNCTION ---
def calculate_transcriptome(plan):
    n_cells = plan["Z"].shape[1]
    n_genes = plan["A"].shape[1]
    Z = plan["Z"]
    x = np.zeros((n_cells, n_genes))

    # 1. Sum the effects from all defined processes
    for k, process_def in enumerate(plan["process_definitions"]):
        if process_def["type"] == "spline":
            x_effect_k = calculate_spline_effect(Z[k, :], process_def["params"])
            x += x_effect_k
        elif process_def["type"] == "linear":
            x_effect_k = calculate_linear_effect(Z[k, :], process_def["params"])
            x += x_effect_k
        # 'none' type processes are simply skipped

    # 2. Apply scaling and noise
    x_pre_noise = x * plan["fc_scale"]
    beta = 1.0
    x_pre_noise = 1 / beta * np.log(1 + np.exp(beta * x_pre_noise)) + 1e-3
    x_pre_noise = x_pre_noise / x_pre_noise.mean(axis=0, keepdims=True)
    x_pre_noise *= plan["noise_and_scale_params"]["gene_baseline"][None, :]

    if x_pre_noise.max() > 1e5:
        print("Warning: x_pre_noise has very high values, clipping to 1e5")
        x_pre_noise = np.clip(x_pre_noise, 0, 1e5)

    dispersion = plan["noise_and_scale_params"]["dispersion"][None, :]
    library_size = plan["noise_and_scale_params"]["library_size"][:, None]
    library_size = library_size / library_size.mean(axis=0, keepdims=True)

    plan["intermediates"]["x_pre_noise"] = x_pre_noise

    x_pre_noise = x_pre_noise * library_size

    if (
        np.any(np.isinf(x_pre_noise))
        or np.any(np.isnan(x_pre_noise))
        or np.any(x_pre_noise == 0.0)
    ):
        print("Warning: x_pre_noise contains infinite values, replacing with 0")
        x_pre_noise = np.nan_to_num(x_pre_noise, nan=0.0, posinf=0.0, neginf=0.0)

    transformed_parameters = negative_binomial2._transform_parameters(
        mu=x_pre_noise,
        dispersion=dispersion,
    )

    return transformed_parameters, n_cells, n_genes


def execute_simulation_plan(plan):
    """
    Step 2: Takes a simulation plan and computes the final expression matrix X.
    """

    transformed_parameters, n_cells, n_genes = calculate_transcriptome(plan)

    x_final = negative_binomial2._nb_sample(
        *transformed_parameters,
        _shape=(n_cells, n_genes),
        key=jax.random.PRNGKey(plan["transcriptome_seed"]),
    )

    return {
        "outputs": {
            "X": x_final,
            "Z": plan["Z"],
            "A": plan["A"],
            "P": plan["P"],
        },
        "plan": plan,
    }


def calculate_log_likelihood_ratios(X, plan):
    """
    Calculate log likelihood ratios for the processes defined in the plan.
    This is useful for evaluating the significance of each process.
    """
    transformed_parameters, n_cells, n_genes = calculate_transcriptome(plan)

    log_probs = negative_binomial2._nb_log_prob(
        value=X,
        total_count=transformed_parameters[0],
        logits=transformed_parameters[1],
    )

    llrs = np.zeros((len(plan["process_definitions"]), n_cells, n_genes))
    xs = np.zeros((len(plan["process_definitions"]), n_cells, n_genes))
    for k, process_def in enumerate(plan["process_definitions"]):
        import copy

        disrupted_plan = copy.deepcopy(plan)
        disrupted_plan["process_definitions"][k] = {
            "type": "none",
            "params": None,
        }
        # del disrupted_plan["process_definitions"][k]
        disrupted_transformed_parameters, _, _ = calculate_transcriptome(disrupted_plan)
        disrupted_log_probs = negative_binomial2._nb_log_prob(
            value=X,
            total_count=disrupted_transformed_parameters[0],
            logits=disrupted_transformed_parameters[1],
        )
        log_likelihood_ratios = log_probs - disrupted_log_probs
        llrs[k, :, :] = log_likelihood_ratios
        xs[k, :, :] = disrupted_plan["intermediates"]["x_pre_noise"]

    return llrs, xs


# --- Example Usage ---
if __name__ == "__main__":
    # 1. Define a configuration for the simulation
    sim_config = {
        "n_cells": 100,
        "n_genes": 500,
        "seed": 42,
        "poisson_lambda": 3.0,  # Average number of processes
        "max_processes": 5,
        "dependence_factor": 0.5,
        "p_gene_assignment_base": 0.1,
        # Probabilities for each process being linear vs spline
        "effect_type_probabilities": [
            [0.5, 0.5],
            [0.5, 0.5],
            [0.5, 0.5],
            [0.5, 0.5],
            [0.5, 0.5],
        ],
        "spline_params": {
            "n_modules_min": 5,
            "n_modules_max": 6,
            "n_knots_min": 4,
            "n_knots_max": 8,
        },
        "gene_baseline_loc": 0.0,
        "gene_baseline_scale": 0.1,
        "gene_scale_loc": 0.0,
        "gene_scale_scale": 0.2,
        "dispersion_loc": 0.1,
        "dispersion_scale": 0.2,
    }
    main_generator = np.random.default_rng(seed=sim_config["seed"])

    # --- Step 1: Create the simulation plan ---
    print("STEP 1: Planning the simulation...")
    simulation_plan = plan_simulation(sim_config, main_generator)
    n_procs = simulation_plan["n_processes"]
    print(f"Planned a simulation with {n_procs} processes.")
    for i, p_def in enumerate(simulation_plan["process_definitions"]):
        print(f"  - Process {i}: type = {p_def['type']}")

    # --- Step 2: Execute the full simulation plan ---
    print("\nSTEP 2: Executing the full simulation plan...")
    full_simulation_output = execute_simulation_plan(simulation_plan)
    X_full = full_simulation_output["X"]
    print(f"Generated full expression matrix X of shape: {X_full.shape}")

    # --- Step 3: Test removing a process (e.g., process 1) ---
    print("\nTESTING: What if we remove process 1?")

    # Deepcopy is safer if you plan to modify nested dictionaries, though not strictly needed here
    import copy

    modified_plan = copy.deepcopy(simulation_plan)

    # To "remove" a process, we just set its type to 'none'
    # This ensures all indices and matrix shapes remain consistent.
    if n_procs > 1:
        print(
            f"Original type for process 1: {modified_plan['process_definitions'][1]['type']}"
        )
        modified_plan["process_definitions"][1]["type"] = "none"
        print(
            f"Modified type for process 1: {modified_plan['process_definitions'][1]['type']}"
        )

        # Execute the modified plan
        print("\nExecuting the modified simulation plan...")
        modified_simulation_output = execute_simulation_plan(modified_plan)
        X_modified = modified_simulation_output["X"]
        print(f"Generated modified expression matrix X of shape: {X_modified.shape}")

        # You can now compare X_full and X_modified
        difference = np.linalg.norm(X_full - X_modified)
        print(f"\nDifference (L2 norm) between full and modified X: {difference:.4f}")
    else:
        print("Skipping removal test as there's only one process.")
