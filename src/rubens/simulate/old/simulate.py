import numpy as np
import splines

# NEW: Define the available effect types explicitly.
# This makes the code cleaner and easier to extend in the future.
EFFECT_TYPES = ["linear", "spline"]


def generate_spline_effect(
    z,
    n_genes,
    seed,
    A_process,
    n_modules_min=10,
    n_modules_max=11,
    n_knots_min=4,
    n_knots_max=12,
    step_p=0.5,
    step_scale=0.5,
    step_scale_scale=0.0,
    sharpness_max=8,
    sharpness_min=1.,
):
    generator = np.random.default_rng(seed=seed)
    n_knots = generator.integers(low=n_knots_min, high=n_knots_max)
    knots = np.linspace(0.0, 1.0, n_knots)
    n_modules = generator.integers(low=n_modules_min, high=n_modules_max)

    if step_scale_scale > 0:
        step_scale_val = generator.normal(
            loc=step_scale, scale=step_scale_scale, size=(n_modules, n_knots)
        )
    else:
        step_scale_val = step_scale

    a = generator.normal(0.0, step_scale_val, size=(n_modules, n_knots)) * (
        generator.random(size=(n_modules, n_knots)) < step_p
    )
    a = np.cumsum(a, axis=1)
    a = a - a.mean(axis=1)[:, None]

    sharpness = generator.uniform(
        low=sharpness_min, high=sharpness_max, size=(n_modules, 1)
    )
    sharpness_val = np.clip(sharpness, sharpness_min, sharpness_max)

    bw = n_knots * sharpness_val

    w = splines.weight(
        z,
        knots,
        basis=splines.gaussian,
        distance=splines.manhattan,
        bw=bw,
    )
    gene_module_assignment = generator.choice(
        np.arange(n_modules), size=(n_genes,), replace=True
    )

    if bw.ndim == 2:
        w = w[gene_module_assignment, :, :]
    else:
        w = w[None, ...]

    a = a[gene_module_assignment, :] * A_process[:, None]
    effect = np.einsum("ij,ikj->ki", a, w)

    return effect, gene_module_assignment


def generate_linear_effect(z, n_genes, seed, A_process):
    generator = np.random.default_rng(seed=seed)
    pos = generator.choice([-1, 1], size=(n_genes))
    a = generator.normal(0.0, 0.5, size=(n_genes,)) * A_process
    slope = a * pos
    effect = z[:, None] * slope
    return effect, slope


def _generate_z_bms(config, generator, n_processes):
    import numpy as np
    import jax

    from rubens.simulate import bms

    seed = 4
    key = jax.random.PRNGKey(seed)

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
        std = np.random.exponential(1.0)
        chance_overall = np.random.rand() < 0.5
        chance = np.random.uniform(0.2, 0.5) * chance_overall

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
        a_concatenated, key, definition=definition, shape=(config["n_cells"],), zoom=3
    )

    return Z, {
        "a_values": a_values,
        "a_split": a_split,
    }


def _generate_z_vectors(config, generator, n_processes):
    """Generates Z vectors and tracks intermediate values."""
    intermediates = {"dist_types": [], "empirical_ixs": None}
    n_cells = config["n_cells"]

    use_empirical_z = (
        "z_ec" in config
        and len(config["z_ec"]) > 0
        and generator.random() < config["z_types_p"][1]  # Prob of using empirical
    )

    if use_empirical_z:
        intermediates["z_source"] = "empirical"
        if config["z_ec"].shape[1] < n_processes:
            raise ValueError(
                f"Empirical Z data `z_ec` has {config['z_ec'].shape[1]} dimensions, "
                f"but this simulation requires {n_processes}."
            )
        ixs = generator.choice(
            np.arange(len(config["z_ec"])), size=(n_cells,), replace=True
        )
        Z = config["z_ec"][ixs, :n_processes].T
        intermediates["empirical_ixs"] = ixs
        return Z, intermediates
    else:
        Z, intermediates = _generate_z_bms(config, generator, n_processes)
        Z = np.array(Z.T)
        assert Z.shape == (n_processes, n_cells), (
            f"Z shape mismatch: expected ({n_processes}, {n_cells}), " f"got {Z.shape}."
        )
        intermediates["z_source"] = "synthetic"
        return Z, intermediates


def _generate_synthetic_x(Z, config, generator, n_processes):
    """Generates X matrix based on a variable number of synthetic processes."""
    n_cells, n_genes = config["n_cells"], config["n_genes"]
    x = np.zeros((n_cells, n_genes))
    intermediates = {"n_processes": n_processes}

    # --- Generate the gene-to-process assignment matrix A ---
    dependence = generator.random() * config["dependence_factor"]
    base_prob = config["p_gene_assignment_base"]
    n_combinations = 2**n_processes
    p_unnormalized = np.zeros(n_combinations)
    for i in range(n_combinations):
        num_active = bin(i).count("1")
        score = (base_prob**num_active) * (
            (1 - base_prob) ** (n_processes - num_active)
        )
        if num_active > 1:
            score *= dependence * (num_active - 1)
        if num_active == 0:
            score = 0.0
        p_unnormalized[i] = score
    if p_unnormalized.sum() == 0:
        p_unnormalized[1] = 1.
    p_combinations = p_unnormalized / p_unnormalized.sum()
    combination_indices = generator.choice(
        n_combinations, size=(n_genes,), p=p_combinations
    )
    A = ((combination_indices[:, None] & (1 << np.arange(n_processes))) > 0).T

    intermediates["A_definition"] = {
        "dependence": dependence,
        "p_combinations": p_combinations,
        "combination_indices": combination_indices,
    }

    # --- Generate effects for each process and add to X ---
    slopes = np.zeros((n_processes, n_genes))
    intermediates["process_effects"] = []

    for k in range(n_processes):
        A_k = A[k, :]
        z_k = Z[k, :]
        process_info = {"A_k": A_k}

        if not np.any(A_k):
            process_info["type"] = "none"
            intermediates["process_effects"].append(process_info)
            continue

        # MODIFIED: Use the probability matrix to choose the effect type
        probabilities_k = config["effect_type_probabilities"][k]
        chosen_effect_type = generator.choice(EFFECT_TYPES, p=probabilities_k)
        process_info["type"] = chosen_effect_type

        if chosen_effect_type == "spline":
            x_effect_k, gene_module_k = generate_spline_effect(
                z_k, n_genes, config["seed"], A_k, **config["spline_params"]
            )
            process_info["gene_module_assignment"] = gene_module_k
        elif chosen_effect_type == "linear":
            x_effect_k, slopes_k = generate_linear_effect(
                z_k, n_genes, config["seed"], A_k
            )
            slopes[k, :] = slopes_k
        else:
            raise ValueError(f"Unknown effect type '{chosen_effect_type}' configured.")

        x += x_effect_k
        process_info["x_effect"] = x_effect_k
        intermediates["process_effects"].append(process_info)

    x_unscaled = x.copy()
    intermediates["x_scaling"] = {
        "x_unscaled": x_unscaled,
    }

    P = np.any(A, axis=1)
    return x, A, P, slopes, intermediates


def _generate_empirical_x(Z, config, generator):
    """Generates X matrix based on empirical data (x_type=1)."""
    n_genes = config["n_genes"]
    ixs = config["Z_intermediates"]["empirical_ixs"]
    gene_ixs = generator.choice(
        np.arange(config["X_ec"].shape[1]), size=(n_genes,), replace=True
    )
    x = config["X_ec"][ixs][:, gene_ixs]

    n_processes = Z.shape[0]
    A, P, slopes = (
        np.ones((n_processes, n_genes), dtype=bool),
        np.ones(n_processes, dtype=bool),
        np.zeros((n_processes, n_genes)),
    )
    intermediates = {"empirical_cell_ixs": ixs, "empirical_gene_ixs": gene_ixs}
    return x, A, P, slopes, intermediates

def _generate_x(Z, z_source, config, generator, n_processes):
    x_type = (
        0
        if z_source == "synthetic"
        else generator.choice([0, 1], p=config["x_types_p"])
    )
    x_gen_intermediates = {"x_type": x_type}

    if x_type == 0:
        x, A, P, slopes, synth_intermediates = _generate_synthetic_x(
            Z, config, generator, n_processes
        )
        x_gen_intermediates.update(synth_intermediates)
    elif x_type == 1:
        x, A, P, slopes, emp_intermediates = _generate_empirical_x(Z, config, generator)
        x_gen_intermediates.update(emp_intermediates)

    x_pre_noise = x.copy()

    gene_baseline = generator.normal(size = (x_pre_noise.shape[1]), scale = config["gene_baseline_scale"], loc = config["gene_baseline_loc"])
    gene_scale = np.abs(generator.lognormal(size = (x_pre_noise.shape[1]), sigma = config["gene_scale_scale"], mean = config["gene_scale_loc"]))

    x_pre_noise = x_pre_noise * gene_scale[None, :] + gene_baseline[None, :]

    dispersion = generator.lognormal(
        mean=config["dispersion_loc"],
        sigma=config["dispersion_scale"],
        size=(x_pre_noise.shape[1],),
    )

    x = np.random.normal(
        loc=x_pre_noise,
        scale=dispersion,
        size=x.shape,
    )

    x = np.clip(x, 0, None)
    x = x - x.min(axis=0, keepdims=True)
    x = x / (x.max(axis=0, keepdims=True) + 1e-9)

    x_gen_intermediates["noise_and_dropout"] = {
        "x_pre_noise": x_pre_noise,
        "dispersion": dispersion,
    }

    return x, A, P, slopes, x_gen_intermediates

def run_single_simulation(config, generator, Z = None):
    """Runs a single simulation and returns all tracked data."""
    n_p = generator.poisson(config["poisson_lambda"])
    n_processes = np.clip(n_p, 1, config["max_processes"])

    if Z is None:
        Z, z_intermediates = _generate_z_vectors(config, generator, n_processes)
    else:
        z_intermediates = {"z_source": "provided"}
        n_processes = Z.shape[0]

    x, A, P, slopes, x_gen_intermediates = _generate_x(
        Z, z_intermediates["z_source"], config, generator, n_processes
    )

    return {
        "outputs": {"Z": Z, "P": P, "A": A, "X": x, "slopes": slopes},
        "intermediates": {
            "Z_generation": z_intermediates,
            "X_generation": x_gen_intermediates,
        },
    }


def run_simulations(num_simulations, config, seed=None):
    """Runs multiple simulations and returns a list of detailed results."""
    # --- NEW: Configuration validation ---
    prob_matrix = config.get("effect_type_probabilities")
    if prob_matrix is None:
        raise ValueError("Config must include 'effect_type_probabilities' matrix.")

    prob_matrix = np.array(prob_matrix)
    expected_shape = (config["max_processes"], len(EFFECT_TYPES))
    if prob_matrix.shape != expected_shape:
        raise ValueError(
            f"Shape of 'effect_type_probabilities' is {prob_matrix.shape}, "
            f"but expected {expected_shape} (max_processes, n_effect_types)."
        )
    if not np.allclose(prob_matrix.sum(axis=1), 1.0):
        raise ValueError("Each row of 'effect_type_probabilities' must sum to 1.")

    generator = np.random.default_rng(seed=seed)
    return [
        run_single_simulation({**config, "simulation_idx": i}, generator)
        for i in range(num_simulations)
    ]


def post_process_and_stack_results(all_simulations, config = {}):
    """
    Pads and stacks results from multiple simulations into single NumPy arrays.

    This function handles cases where the number of processes varies between
    simulations by padding Z, A, P, and slopes arrays with zeros/False up to
    the `max_processes` limit defined in the config.

    Args:
        all_simulations (list): The list of simulation result dictionaries.
        config (dict): The main configuration dictionary, used to get
                       `max_processes`, `n_cells`, and `n_genes`.

    Returns:
        dict: A dictionary of stacked NumPy arrays with keys
              'Z', 'X', 'A', 'P', 'slopes'.
    """
    sim_config = config
    max_p = sim_config["max_processes"] if "max_processes" in sim_config else max(
        sim["outputs"]["Z"].shape[0] for sim in all_simulations
    )
    n_c = sim_config["n_cells"] if "n_cells" in sim_config else max(sim["outputs"]["X"].shape[0] for sim in all_simulations)
    n_g = sim_config["n_genes"] if "n_genes" in sim_config else max(sim["outputs"]["X"].shape[1] for sim in all_simulations)

    X_list = []
    R_list = []
    C_list = []
    for sim in all_simulations:
        outputs = sim["outputs"]
        n_cells_actual = outputs["X"].shape[0]
        n_genes_actual = outputs["X"].shape[1]
        
        X_padded = np.zeros((n_c, n_g, 1))
        X = outputs["X"]
        if outputs["X"].ndim == 2:
            X = outputs["X"][..., None]  # Add a new axis if needed
        X_padded[:n_cells_actual, :n_genes_actual] = X

        R = np.zeros((n_c), dtype=bool)
        R[:n_cells_actual] = True
        R_list.append(R)

        C = np.zeros((n_g), dtype = bool)
        C[:n_genes_actual] = True
        C_list.append(C)

        X_list.append(X_padded)

    Z_list = []
    for sim in all_simulations:
        outputs = sim["outputs"]
        n_proc_actual = outputs["Z"].shape[0]
        n_cells_actual = outputs["Z"].shape[1]

        Z_padded = np.zeros((max_p, n_c))
        Z_padded[:n_proc_actual, :n_cells_actual ] = outputs["Z"]
        Z_list.append(Z_padded)

    A_list = []
    for sim in all_simulations:
        outputs = sim["outputs"]
        n_proc_actual = outputs["Z"].shape[0]
        n_genes_actual = outputs["X"].shape[1]
        A_padded = np.zeros((max_p, n_g), dtype=bool)
        A_padded[:n_proc_actual, :n_genes_actual] = outputs["A"]
        A_list.append(A_padded)

    P_list = []
    for sim in all_simulations:
        outputs = sim["outputs"]
        n_proc_actual = outputs["Z"].shape[0]
        P_padded = np.zeros(max_p, dtype=bool)
        P_padded[:n_proc_actual] = outputs["P"]
        P_list.append(P_padded)

    # Stack the lists of padded arrays along a new 'simulation' dimension (axis=0)
    stacked_results = {
        "Z": np.stack(Z_list, axis=0),
        "X": np.stack(X_list, axis=0),
        "A": np.stack(A_list, axis=0),
        "P": np.stack(P_list, axis=0),
        "R": np.stack(R_list, axis=0),
        "C": np.stack(C_list, axis=0),
    }

    return stacked_results


# --- Usage Example ---

if __name__ == "__main__":
    R, C = 100, 50
    MAX_PROCESSES = 5
    z_ec = np.random.rand(500, MAX_PROCESSES)
    X_ec = np.random.rand(500, 200)

    simulation_config = {
        "n_cells": R,
        "n_genes": C,
        "z_ec": z_ec,
        "X_ec": X_ec,
        "poisson_lambda": 2.5,
        "max_processes": MAX_PROCESSES,
        "dependence_factor": 1.5,
        "p_gene_assignment_base": 0.3,
        # Shape is (max_processes, n_effect_types) where columns correspond to EFFECT_TYPES
        # Columns: [P(linear), P(spline)]
        "effect_type_probabilities": np.array(
            [
                [0.5, 0.5],  # Process 1: 50% linear, 50% spline
                [0.3, 0.7],  # Process 2: 30% linear, 70% spline
                [0.9, 0.1],  # Process 3: 90% linear, 10% spline
                [0.9, 0.1],  # Process 4: 90% linear, 10% spline
                [0.9, 0.1],  # Process 5: 90% linear, 10% spline
            ]
        ),
        "p_distributors": np.array([0.5, 0.5]),
        "z_types_p": np.array([0.8, 0.2]),
        "x_types_p": np.array([1, 0.3]) / 1.3,
        "spline_params": {
            "n_modules_min": 2,
            "n_modules_max": 5,
            "n_knots_min": 4,
            "n_knots_max": 12,
            "step_p": 0.5,
            "step_scale": 0.5,
            "step_scale_scale": 0.1,
            "sharpness_max": 10.0,
            "sharpness_min": 1.,
        },
        "variance_noisy_genes": 0.1,
        "overall_noise_scale": 0.05,
        "noise": 0.05,
    }

    num_simulations = 5
    seed = 42
    all_simulations = run_simulations(num_simulations, simulation_config, seed=seed)

    print(f"Generated data for {len(all_simulations)} simulations.\n")
    for i, sim_data in enumerate(all_simulations):
        x_gen_info = sim_data["intermediates"]["X_generation"]
        if x_gen_info["x_type"] == 0:
            n_proc = x_gen_info["n_processes"]
            print(f"--- Simulation {i} (Synthetic X) ---")
            print(f"  Number of processes sampled: {n_proc}")
            print(f"  Shape of Z: {sim_data['outputs']['Z'].shape}")
            effect_types = [p["type"] for p in x_gen_info["process_effects"]]
            print(f"  Generated effect types: {effect_types}")
        else:
            n_proc = sim_data["outputs"]["Z"].shape[0]
            print(f"--- Simulation {i} (Empirical X) ---")
            print(f"  Number of processes: {n_proc}")
            print(f"  Shape of Z: {sim_data['outputs']['Z'].shape}")
        print("-" * 35)
