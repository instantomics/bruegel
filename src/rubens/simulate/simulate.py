from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import jax
import numpy as np
import xarray as xr

from rubens.simulate import bms, negative_binomial2, splines

# ===================================================================
# 2. CONFIGURATION DATACLASSES
# ===================================================================

EFFECT_TYPES = ["linear", "spline", "modulespline", "none"]

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


def reshape_with_zeros(arr, new_shape):
    result = np.zeros(new_shape, dtype=arr.dtype)
    # Determine the overlapping shape to copy values
    slices = tuple(slice(0, min(old, new)) for old, new in zip(arr.shape, new_shape))
    result[slices] = arr[slices]
    return result


# ===================================================================
# 1. SIMULATION CONFIGURATION DATACLASSES (with new defaults)
# ===================================================================


@dataclass
class GenerateZBMSConfig:
    """Configuration for the BMS-based synthetic Z generation."""

    std_scale: float = 1.0
    chance_overall: float = 0.5
    chance_min: float = 0.2
    chance_max: float = 0.5


@dataclass
class GenerateZVectorsConfig:
    """Configuration for generating the latent process vectors Z."""

    bms_config: GenerateZBMSConfig = field(default_factory=GenerateZBMSConfig)
    z_ec: Optional[np.ndarray] = None
    z_types_p: List[float] = field(default_factory=lambda: [1.0, 0.0])


@dataclass
class AssignmentConfig:
    """Parameters for assigning genes to processes (Matrix A)."""

    perc_noisy_genes_min: float = 0.0
    perc_noisy_genes_max: float = 0.5
    overall_dependency_loc: float = -1.0
    overall_dependency_scale: float = 1.0
    process_dependency_loc: float = 0.0
    process_dependency_scale: float = 1.0
    process_probability_loc: float = 0.0
    process_probability_scale: float = 1.0


@dataclass
class SplineParamsConfig:
    """Hyperparameters for generating spline-based effects."""

    n_modules_min: int = 4
    n_modules_max: int = 11
    n_knots_min: int = 3
    n_knots_max: int = 12
    step_p: float = 0.5
    step_scale: float = 0.5
    step_scale_scale: float = 0.0
    sharpness_max: float = 3.0
    sharpness_min: float = 0.5

from .modulesplines import ModuleSplineParamsConfig
@dataclass
class EffectsConfig:
    """Configuration for all biological effects."""

    spline: SplineParamsConfig = field(default_factory=SplineParamsConfig)
    modulespline: ModuleSplineParamsConfig = field(default_factory=ModuleSplineParamsConfig)

    effect_type_probabilities: List[List[float]] = field(
        default_factory=lambda: [
            [0.3, 0.7, 0.0],
            [0.3, 0.7, 0.0],
            [0.9, 0.1, 0.0],
            [0.9, 0.1, 0.0],
            [0.9, 0.1, 0.0],
        ]
    )
    fc_scale: float = 5.0


@dataclass
class NoiseConfig:
    """Configuration for noise and scaling parameters."""

    library_lambda_loc: float = 1.5
    gene_baseline_shape: float = 0.566
    gene_baseline_scale: float = 0.4456
    gene_baseline_shift: float = 0.5
    dispersion_loc: float = 0.0
    dispersion_scale: float = 1.0


@dataclass
class SimulationConfig:
    """
    Top-level configuration for a SINGLE simulation.
    """

    n_cells: int = 1024
    n_genes: int = 128
    seed: int = 42
    poisson_lambda: float = 2.5
    max_processes: int = 5
    z_generation: GenerateZVectorsConfig = field(default_factory=GenerateZVectorsConfig)
    assignment: AssignmentConfig = field(default_factory=AssignmentConfig)
    effects: EffectsConfig = field(default_factory=EffectsConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)


# ===================================================================
# 2. ANALYSIS & EXPERIMENT CONFIGURATION DATACLASSES
# ===================================================================


@dataclass
class ProcessConfig:
    """Configuration for the postprocessing pipeline."""

    n_cell_clusters: int = 32
    n_gene_clusters: int = 16
    seed: Optional[int] = None
    Z_weight: Optional[np.ndarray] = None
    pca_rank: int = 10
    batch_size: int = 50
    n_init: int = 5
    log_normalize: bool = True
    target_sum_per_1000_genes: float = 1e3


@dataclass
class SimulationsConfig:
    """
    Configuration for an entire experiment or batch of simulations.
    This holds settings that are not part of a single simulation's definition.
    """

    num_simulations: int = 16384
    seed: int = 42
    output_folder: str = "simulations/test"
    empirical_data_path: Optional[str] = (
        "/srv/data/wouters/projects/rubens_manuscript/output/real_datasets/ABL005-8_EC"
    )
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    process: ProcessConfig = field(default_factory=ProcessConfig)


# ===================================================================
# 3. PLAN DATACLASSES
# These describe the full state of a simulation after random choices
# are made but before the final count matrix is computed.
# ===================================================================


@dataclass
class LinearEffectParams:
    """Parameters defining a linear effect for a process."""

    slopes: np.ndarray


@dataclass
class SplineEffectParams:
    """Parameters defining a spline effect for a process."""

    n_knots: int
    knots: np.ndarray
    n_modules: int
    a_unscaled: np.ndarray
    bw: np.ndarray
    gene_module_assignment: np.ndarray
    A_process: np.ndarray  # The specific row from matrix A for this process


@dataclass
class NoEffectParams:
    """A placeholder for processes that have no effect."""

    pass


@dataclass
class ProcessDefinition:
    """Defines the type and parameters of a single biological process."""

    type: str  # 'linear', 'spline', or 'none'
    params: Union[LinearEffectParams, SplineEffectParams, NoEffectParams]


@dataclass
class NoiseAndScaleParams:
    """Stores the generated noise and scaling parameters."""

    gene_baseline: np.ndarray
    dispersion: np.ndarray
    library_size: np.ndarray


@dataclass
class SimulationPlan:
    """
    A complete, executable plan for a simulation.

    This object contains all the intermediate matrices (Z, A) and
    parameter sets required to generate the final count matrix X.
    """

    config: SimulationConfig
    n_processes: int
    Z: np.ndarray
    A: np.ndarray  # Boolean matrix of gene-process assignments
    P: np.ndarray  # Boolean vector indicating if a gene is in any process
    process_definitions: List[ProcessDefinition]
    noise_params: NoiseAndScaleParams
    transcriptome_seed: int
    fc_scale: float
    intermediates: Dict[str, Any] = field(default_factory=dict)


# ===================================================================
# 4. OUTPUT DATACLASSES
# These hold the final results of the simulation.
# ===================================================================


@dataclass
class GenerateZVectorsOutput:
    """The output from Z vector generation."""

    Z: np.ndarray
    source: str  # 'synthetic' or 'empirical'
    empirical_ixs: Optional[np.ndarray] = None
    # For debugging/inspection: store intermediate values from BMS
    bms_intermediates: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SimulationOutput:
    """The primary data generated by a simulation."""

    X: np.ndarray  # Cell x Gene information
    Z: np.ndarray  # Process x Cell information
    A: np.ndarray  # Process x Gene information
    P: np.ndarray  # Process information


@dataclass
class SimulationResult:
    """The complete result, bundling outputs and the plan used."""

    output: SimulationOutput
    plan: SimulationPlan


# ===================================================================
# 5. SIMULATION LOGIC (Functions)
# ===================================================================


# --- Z Generation ---
def _generate_z_bms(
    config: GenerateZBMSConfig,
    generator: np.random.Generator,
    n_cells: int,
    n_processes: int,
):
    """Internal function to generate Z vectors using BMS. Unchanged logic."""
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
    a_dimensions = tuple([a_dimensions[i] for i in range(len(a_dimensions)) if selected[i]])
    a_zooms = tuple([a_zooms[i] for i in range(len(a_zooms)) if selected[i]])

    definition = bms.rbf.Definition(
        zooms=a_zooms, dimensions=a_dimensions, n_dimensions=n_dimensions
    )
    a_split = bms.rbf.create_a_values(a_zooms, a_dimensions, n_dimensions)
    a_values = dict(zip(zip(a_zooms, a_dimensions), a_split))

    for item in allowed:
        std = generator.exponential(config.std_scale)
        chance_overall = generator.random() < config.chance_overall
        chance = generator.uniform(config.chance_min, config.chance_max) * chance_overall
        for zoom_level in [1, 2]:
            k = (zoom_level, item)
            if k in a_values:
                a_values[k] = generator.normal(0, std, size=a_values[k].shape) * (
                    generator.random(size=a_values[k].shape) < chance
                )

    a_split = tuple(a_values.values())
    a_concatenated, _, _ = bms.rbf.concatenate_a(a_split)

    Z = bms.grid.sample(
        a_concatenated,
        jax.random.PRNGKey(generator.integers(0, 10000)),
        definition=definition,
        shape=(n_cells,),
        zoom=3,
    )
    return Z, {"a_values": a_values, "a_split": a_split}


def generate_z_vectors(
    config: GenerateZVectorsConfig, generator: np.random.Generator, n_cells: int, n_processes: int
) -> GenerateZVectorsOutput:
    """Generates latent process vectors Z, either synthetically or from empirical data."""
    use_empirical_z = (
        config.z_ec is not None
        and len(config.z_ec) > 0
        and generator.random() < config.z_types_p[1]
    )

    if use_empirical_z:
        ixs = generator.choice(np.arange(len(config.z_ec)), size=(n_cells,), replace=True)
        Z = config.z_ec[ixs, :n_processes].T
        return GenerateZVectorsOutput(Z=Z, source="empirical", empirical_ixs=ixs)
    else:
        Z_bms, bms_intermediates = _generate_z_bms(
            config=config.bms_config,
            generator=generator,
            n_processes=n_processes,
            n_cells=n_cells,
        )
        return GenerateZVectorsOutput(
            Z=np.array(Z_bms.T),
            source="synthetic",
            bms_intermediates=bms_intermediates,
        )


# --- Effect Planning & Calculation ---
def plan_spline_effect_params(
    n_genes: int,
    generator: np.random.Generator,
    A_process: np.ndarray,
    config: SplineParamsConfig,
) -> SplineEffectParams:
    """Generates the parameters for a spline effect."""
    n_knots = generator.integers(low=config.n_knots_min, high=config.n_knots_max)
    knots = np.linspace(0.0, 1.0, n_knots)
    n_modules = generator.integers(low=config.n_modules_min, high=config.n_modules_max)

    if config.step_scale_scale > 0:
        step_scale_val = generator.normal(
            loc=config.step_scale,
            scale=config.step_scale_scale,
            size=(n_modules, n_knots),
        )
    else:
        step_scale_val = config.step_scale

    a = generator.normal(0.0, step_scale_val, size=(n_modules, n_knots)) * generator.choice(
        [1, -1], size=(n_modules, n_knots)
    )
    a_unscaled = np.cumsum(a, axis=1) - np.cumsum(a, axis=1).mean(axis=1)[:, None]

    sharpness = generator.uniform(
        low=config.sharpness_min, high=config.sharpness_max, size=(n_modules, 1)
    )
    bw = n_knots * np.clip(sharpness, config.sharpness_min, config.sharpness_max)

    gene_module_assignment = generator.choice(np.arange(n_modules), size=(n_genes,), replace=True)
    return SplineEffectParams(
        n_knots=n_knots,
        knots=knots,
        n_modules=n_modules,
        a_unscaled=a_unscaled,
        bw=bw,
        gene_module_assignment=gene_module_assignment,
        A_process=A_process,
    )


def calculate_spline_effect(z: np.ndarray, params: SplineEffectParams) -> np.ndarray:
    """Calculates the spline effect using pre-planned parameters."""
    w = splines.weight(
        z,
        params.knots,
        basis=splines.gaussian,
        distance=splines.manhattan,
        bw=params.bw,
    )
    gene_module_assignment = params.gene_module_assignment
    w = w[gene_module_assignment, :, :] if params.bw.ndim == 2 else w[None, ...]
    a = params.a_unscaled[gene_module_assignment, :] * params.A_process[:, None]
    return np.einsum("ij,ikj->ki", a, w)


def plan_linear_effect_params(
    n_genes: int, generator: np.random.Generator, A_process: np.ndarray
) -> LinearEffectParams:
    """Generates the parameters for a linear effect."""
    pos = generator.choice([-1, 1], size=(n_genes,))
    a = generator.normal(0.0, 1.0, size=(n_genes,)) * A_process
    return LinearEffectParams(slopes=a * pos)


def calculate_linear_effect(z: np.ndarray, params: LinearEffectParams) -> np.ndarray:
    """Calculates the linear effect using pre-planned parameters."""
    return (z[:, None]) * params.slopes


# --- Gene Assignment (Matrix A) ---
def calculate_combination_probabilities(
    process_probability, process_dependencies, perc_noisy_genes=0.1
):
    n_processes = len(process_probability)
    n_combinations = 2**n_processes
    base_scores = process_probability
    combination_scores = np.zeros(n_combinations)
    for i in range(n_combinations):
        combination_as_bools = (i & (1 << np.arange(n_processes))) > 0
        single_score = np.dot(combination_as_bools, base_scores)
        pairwise_score = 0
        if np.sum(combination_as_bools) > 1:
            active_pairs = np.outer(combination_as_bools, combination_as_bools)
            pairwise_score = np.sum(np.triu(active_pairs * process_dependencies, k=1))
        combination_scores[i] = single_score + pairwise_score
    stable_scores = combination_scores - np.max(combination_scores)
    probs = np.exp(stable_scores)
    probs /= probs.sum()
    if probs[1:].sum() > 1e-9:
        probs[0] = perc_noisy_genes
        probs[1:] = probs[1:] * (1 - perc_noisy_genes) / probs[1:].sum()
    else:
        probs.fill(0)
        probs[0] = 1.0
    return probs


def sample_from_combinations(
    n_genes,
    process_probability,
    process_dependencies,
    perc_noisy_genes=0.1,
    generator=np.random.default_rng(),
):
    n_processes = len(process_probability)
    p_combinations = calculate_combination_probabilities(
        process_probability, process_dependencies, perc_noisy_genes=perc_noisy_genes
    )
    combination_indices = generator.choice(2**n_processes, size=n_genes, p=p_combinations)
    A = ((combination_indices[:, None] & (1 << np.arange(n_processes))) > 0).T
    return A


# --- Core Simulation Flow ---
def plan_simulation(config: SimulationConfig) -> SimulationPlan:
    """
    Step 1: Generates the latent structure and parameters for the simulation.
    Does not compute the final expression matrix X.
    """
    generator = np.random.default_rng(seed=config.seed)

    # 1. Determine number of processes
    n_p = generator.poisson(config.poisson_lambda)
    n_cells = config.n_cells
    n_processes = int(np.clip(n_p, 1, config.max_processes))

    # 2. Generate latent cell states (Z)
    z_gen_output = generate_z_vectors(config.z_generation, generator, n_cells, n_processes)

    # 3. Plan gene-to-process assignments (A)
    cfg_a = config.assignment
    perc_noisy_genes = generator.uniform(cfg_a.perc_noisy_genes_min, cfg_a.perc_noisy_genes_max)
    overall_dependency = (
        cfg_a.overall_dependency_loc + cfg_a.overall_dependency_scale * generator.normal()
    )
    process_dependencies = (
        cfg_a.process_dependency_loc
        + cfg_a.process_dependency_scale * generator.normal(size=(n_processes, n_processes))
    )
    process_dependencies = np.triu(process_dependencies, k=1)
    process_dependencies += process_dependencies.T
    process_dependencies += overall_dependency
    process_probability = (
        cfg_a.process_probability_loc
        + cfg_a.process_probability_scale * generator.normal(size=n_processes)
    )
    A = sample_from_combinations(
        n_genes=config.n_genes,
        process_probability=process_probability,
        process_dependencies=process_dependencies,
        perc_noisy_genes=perc_noisy_genes,
        generator=generator,
    )
    P = np.any(A, axis=1)

    # 4. Plan each process effect
    process_definitions = []
    cfg_eff = config.effects
    effect_type_probabilities = np.array(cfg_eff.effect_type_probabilities)
    # pad to number of possible effect types
    effect_type_probabilities = reshape_with_zeros(
        effect_type_probabilities,
        (n_processes, len(EFFECT_TYPES)),
    )
    # Ensure probabilities are available for all processes
    prob_tiling = len(effect_type_probabilities)
    for k in range(n_processes):
        A_k = A[k, :]
        if not np.any(A_k):
            process_def = ProcessDefinition(type="none", params=NoEffectParams())
        else:
            probabilities_k = effect_type_probabilities[k % prob_tiling]
            # Ensure only two choices and renormalize if needed
            probs = np.array(probabilities_k) / np.sum(probabilities_k)
            chosen_effect_type = generator.choice(EFFECT_TYPES, p=probs)

            if chosen_effect_type == "spline":
                params = plan_spline_effect_params(config.n_genes, generator, A_k, cfg_eff.spline)
                process_def = ProcessDefinition(type="spline", params=params)
            elif chosen_effect_type == "linear":  # linear
                params = plan_linear_effect_params(config.n_genes, generator, A_k)
                process_def = ProcessDefinition(type="linear", params=params)
            elif chosen_effect_type == "modulespline":  # modulespline
                from . import modulesplines

                params = modulesplines.plan_spline_effect_params(
                    n_genes=config.n_genes,
                    generator=generator,
                    A_process=A_k,
                    config=cfg_eff.modulespline,
                )
                process_def = ProcessDefinition(type="modulespline", params=params)
            elif chosen_effect_type == "none":  # no effect
                process_def = ProcessDefinition(type="none", params=NoEffectParams())
            else:
                raise ValueError(f"Unknown effect type: {chosen_effect_type}")
        process_definitions.append(process_def)

    # 5. Plan noise and scaling parameters
    cfg_n = config.noise
    library_lambda = (
        generator.lognormal(mean=cfg_n.library_lambda_loc, sigma=0.1, size=(config.n_cells,))
        * config.n_genes
    )
    library_size = generator.poisson(library_lambda, size=(config.n_cells,))
    gene_baseline = (
        generator.weibull(cfg_n.gene_baseline_shape, config.n_genes) * cfg_n.gene_baseline_scale
    ) + cfg_n.gene_baseline_shift
    dispersion = generator.lognormal(
        mean=cfg_n.dispersion_loc, sigma=cfg_n.dispersion_scale, size=(config.n_genes,)
    )

    return SimulationPlan(
        config=config,
        n_processes=n_processes,
        Z=z_gen_output.Z,
        A=A,
        P=P,
        process_definitions=process_definitions,
        noise_params=NoiseAndScaleParams(
            gene_baseline=gene_baseline,
            dispersion=dispersion,
            library_size=library_size,
        ),
        transcriptome_seed=config.seed,
        fc_scale=config.effects.fc_scale,
        intermediates={"z_generation": z_gen_output},
    )


def _calculate_mu(plan: SimulationPlan) -> np.ndarray:
    """Helper to calculate the mean expression (mu) before noise."""
    n_cells = plan.Z.shape[1]
    n_genes = plan.A.shape[1]
    Z = plan.Z
    x = np.zeros((n_cells, n_genes))

    # 1. Sum the effects from all defined processes
    for k, process_def in enumerate(plan.process_definitions):
        if process_def.type == "spline":
            x += calculate_spline_effect(Z[k, :], process_def.params)
        elif process_def.type == "linear":
            x += calculate_linear_effect(Z[k, :], process_def.params)
        elif process_def.type == "modulespline":
            from . import modulesplines

            x += modulesplines.calculate_spline_effect(Z[k, :], process_def.params)
        elif process_def.type == "none":
            # No effect, skip
            continue
        else:
            raise ValueError(f"Unknown process type: {process_def.type}")

    # 2. Apply scaling
    x_pre_noise = x * plan.fc_scale
    beta = 1.0
    x_pre_noise = 1 / beta * np.log(1 + np.exp(beta * x_pre_noise)) + 1e-4
    x_pre_noise = x_pre_noise / x_pre_noise.mean(axis=0, keepdims=True)
    x_pre_noise *= plan.noise_params.gene_baseline[None, :]

    if x_pre_noise.max() > 1e5:
        raise ValueError(
            "mu has very high values, indicating an issue with the simulation parameters or calculations."
        )

    library_size_norm = (
        plan.noise_params.library_size[:, None] / plan.noise_params.library_size.mean()
    )
    mu = x_pre_noise * library_size_norm

    if np.any(np.isinf(mu)) or np.any(np.isnan(mu)):
        raise ValueError(
            "mu contains non-finite values (inf or nan). This indicates an issue with the simulation parameters or calculations."
        )

    # store for debugging
    plan.intermediates["mu"] = mu
    plan.intermediates["x_pre_noise"] = x_pre_noise
    return mu


def execute_simulation_plan(plan: SimulationPlan) -> SimulationResult:
    """
    Step 2: Takes a simulation plan and computes the final expression matrix X.
    """
    n_cells, n_genes = plan.Z.shape[1], plan.A.shape[1]
    mu = _calculate_mu(plan)
    dispersion = plan.noise_params.dispersion[None, :]

    transformed_params = negative_binomial2.transform_parameters(mu=mu, dispersion=dispersion)
    x_final = negative_binomial2.nb_sample(
        *transformed_params,
        _shape=(n_cells, n_genes),
        key=jax.random.PRNGKey(plan.transcriptome_seed),
    )

    output = SimulationOutput(X=x_final, Z=plan.Z, A=plan.A, P=plan.P)
    return SimulationResult(output=output, plan=plan)


@dataclass
class ProcessRemovalResult:
    """Holds the log likelihood ratios and the disrupted X values."""

    llrs: np.ndarray
    xs: np.ndarray


def calculate_log_likelihood_ratios(X, plan):
    """
    Calculate log likelihood ratios for the processes defined in the plan.
    This is useful for evaluating the significance of each process.
    """
    n_cells, n_genes = plan.Z.shape[1], plan.A.shape[1]
    mu = _calculate_mu(plan)
    dispersion = plan.noise_params.dispersion[None, :]

    transformed_params = negative_binomial2.transform_parameters(mu=mu, dispersion=dispersion)

    log_probs = negative_binomial2.nb_log_prob(
        value=X,
        total_count=transformed_params[0],
        logits=transformed_params[1],
    )

    llrs = np.zeros((len(plan.process_definitions), n_cells, n_genes))
    xs = np.zeros((len(plan.process_definitions), n_cells, n_genes))
    for k, process_def in enumerate(plan.process_definitions):
        import copy

        disrupted_plan = copy.deepcopy(plan)
        disrupted_plan.process_definitions[k] = ProcessDefinition(
            type="none", params=NoEffectParams()
        )

        disrupted_mu = _calculate_mu(disrupted_plan)
        disrupted_transformed_parameters = negative_binomial2.transform_parameters(
            mu=disrupted_mu, dispersion=disrupted_plan.noise_params.dispersion[None, :]
        )

        disrupted_log_probs = negative_binomial2.nb_log_prob(
            value=X,
            total_count=disrupted_transformed_parameters[0],
            logits=disrupted_transformed_parameters[1],
        )
        log_likelihood_ratios = log_probs - disrupted_log_probs
        llrs[k, :, :] = log_likelihood_ratios
        xs[k, :, :] = disrupted_plan.intermediates["x_pre_noise"]

    return ProcessRemovalResult(llrs=llrs, xs=xs)


@dataclass
class StackedSimulationResults:
    """
    Container for results from multiple simulations, padded and stacked into single tensors.

    This dataclass holds the results of several simulation runs, where each result is represented as an xarray DataArray.
    The arrays are padded as necessary and stacked along a new dimension to facilitate batch processing and analysis.

        X (xr.DataArray): Stacked observed data from all simulations.
        Z (xr.DataArray): Stacked latent process variables from all simulations.
        A (xr.DataArray): Stacked gene activity matrices from all simulations.
        P (xr.DataArray): Stacked process assignment matrices from all simulations.
        Amask (xr.DataArray): Boolean mask indicating real (non-padded) genes in A.
        Zmask (xr.DataArray): Boolean mask indicating real (non-padded) processes in Z.
        Zc (Optional[xr.DataArray]): Optional metadata or information about cells, if available.
        Ac (Optional[xr.DataArray]): Optional metadata or information about genes, if available.
        Xr (Optional[xr.DataArray]): Optional raw or reference observed data, if available.
        Zr (Optional[xr.DataArray]): Optional raw or reference latent process variables, if available.
        Ar (Optional[xr.DataArray]): Optional raw or reference gene activity matrices, if available.
        Zrc (Optional[xr.DataArray]): Optional reference information on cells, if available.
        Arc (Optional[xr.DataArray]): Optional reference information on genes, if available.
    """

    X: xr.DataArray
    Z: xr.DataArray
    A: xr.DataArray
    P: xr.DataArray
    Amask: xr.DataArray  # Mask for real genes in A
    Zmask: xr.DataArray  # Mask for real processes in Z
    Zc: Optional[xr.DataArray] = None  # Information on cells
    Ac: Optional[xr.DataArray] = None  # Information on genes

    Xr: Optional[xr.DataArray] = None
    Zr: Optional[xr.DataArray] = None
    Ar: Optional[xr.DataArray] = None
    Zrc: Optional[xr.DataArray] = None
    Arc: Optional[xr.DataArray] = None

    def to_zarr(self, folder):
        import pickle
        import torch
        import zarr

        keys = ["Xr", "Ar", "Zr", "Zrc", "P", "Arc", "X", "Z", "A", "P", "Amask", "Zmask", "Ac"]

        # remove all pkl, zarr and npy files in the output folder
        for file in folder.glob("*"):
            if file.suffix in [".pkl", ".zarr", ".npy"]:
                if file.suffix in [".zarr"]:
                    import shutil

                    shutil.rmtree(file)
                else:
                    file.unlink()

        import xarray as xr

        # store each key as a numpy array
        for k in keys:
            mapping = {}

            if k in mapping:
                name = mapping[k]
            else:
                name = k

            data = getattr(self, k, None)
            if isinstance(data, xr.DataArray):
                if k in ["X", "Z", "A", "P", "Zc"]:
                    encoding = {
                        k: {
                            "compressor": zarr.Blosc(clevel=5, shuffle=2, cname="zstd"),
                            "chunks": (1024, 128),
                        }
                    }
                else:
                    encoding = None

                data.name = k
                data.to_zarr(folder / f"{name}.zarr", mode="w", encoding=encoding)
            elif isinstance(data, torch.Tensor):
                data = data.cpu().numpy()
            elif isinstance(data, np.ndarray):
                np.save(folder / f"{name}.npy", data, allow_pickle=False)
            else:
                with open(folder / f"{name}.pkl", "wb") as f:
                    pickle.dump(data, f)

    @classmethod
    def from_zarr(cls, folder):
        import pickle

        keys = [
            "Xr",
            "Ar",
            "Zr",
            "Zrc",
            "P",
            "Arc",
            "X",
            "Z",
            "A",
            "P",
            "Amask",
            "Zmask",
            "Zc",
            "Ac",
        ]
        values = {}

        for k in keys:
            mapping = {}

            if k in mapping:
                name = mapping[k]
            else:
                name = k

            if (folder / f"{name}.zarr").exists():
                data = xr.open_zarr(folder / f"{name}.zarr", consolidated=False)[k]
            elif (folder / f"{name}.npy").exists():
                data = np.load(folder / f"{name}.npy")
            elif (folder / f"{name}.pkl").exists():
                with open(folder / f"{name}.pkl", "rb") as f:
                    data = pickle.load(f)
            else:
                continue

            values[k] = data

        return cls(**values)


from typing import List


def stack_simulation_results(
    all_results: List[SimulationResult], max_p=None, max_c=None, max_g=None
) -> StackedSimulationResults:
    """
    Pads and stacks results from multiple simulations into single NumPy arrays.

    This function iterates through a list of SimulationResult objects. It handles
    cases where the number of processes, cells, or genes varies between
    simulations by padding the arrays with zeros or False up to the maximum
    dimensions defined in the configuration of the first simulation.

    Args:
        all_results (List[SimulationResult]): A list of simulation result objects
            to be processed and stacked.

    Returns:
        StackedSimulationResults: A dataclass instance containing the stacked
            NumPy arrays (X, Z, A, P) and their corresponding masks (R, C).
    """
    if max_p is None:
        max_p = max(result.output.Z.shape[0] for result in all_results)
    if max_c is None:
        max_c = max(result.output.X.shape[0] for result in all_results)
    if max_g is None:
        max_g = max(result.output.X.shape[1] for result in all_results)

    # Initialize lists to hold the padded arrays from each simulation
    X_list, Z_list, A_list, P_list, Amask_list, Zmask_list = [], [], [], [], [], []

    # Iterate through simulations ONCE to create all padded arrays
    for result in all_results:
        output = result.output

        # Get actual dimensions from the simulation's plan and output
        n_cells_actual = output.X.shape[0]
        n_genes_actual = output.X.shape[1]

        # --- Pad X (Expression Matrix) and create R/C masks ---
        X = output.X
        if X.ndim == 2:
            X = X[..., np.newaxis]
        X_list.append(reshape_with_zeros(X, (max_c, max_g, 1)))

        # R is the cell mask (rows)
        Zmask = np.zeros(max_c, dtype=bool)
        Zmask[:n_cells_actual] = True
        Zmask_list.append(reshape_with_zeros(Zmask, (max_c,)))

        # C is the gene mask (columns)
        Amask = np.zeros(max_g, dtype=bool)
        Amask[:n_genes_actual] = True
        Amask_list.append(Amask)

        Z_list.append(reshape_with_zeros(output.Z[..., None], (max_p, max_c, 1)))

        A = np.stack(
            [
                output.A.astype(np.float32),
                result.output.process_removals.llrs.mean(1).astype(np.float32)
                if hasattr(result.output, "process_removals")
                else output.A.astype(np.float32),
            ],
            axis=-1,
        )

        A = reshape_with_zeros(A, (max_p, max_g, 2))
        A_list.append(A)

        P = np.stack(
            [
                output.P,
                result.output.process_removals.llrs.mean(-1).mean(-1)
                if hasattr(result.output, "process_removals")
                else output.P,
            ],
            axis=-1,
        )

        P_list.append(reshape_with_zeros(P, (max_p, 2)))

    # Stack the lists of padded arrays along a new 'simulation' dimension (axis=0)
    return StackedSimulationResults(
        X=xr.DataArray(
            np.stack(X_list, axis=0),
            dims=["simulation", "cell", "gene", "expression_feature"],
            coords={"expression_feature": ["count"]},
        ),
        Z=xr.DataArray(
            np.stack(Z_list, axis=0),
            dims=["simulation", "process", "cell", "cell_feature"],
            coords={"cell_feature": ["position"]},
        ),
        A=xr.DataArray(
            np.stack(A_list, axis=0),
            dims=["simulation", "process", "gene", "gene_feature"],
            coords={"gene_feature": ["assignment", "llr_removal"]},
        ),
        P=xr.DataArray(
            np.stack(P_list, axis=0),
            dims=["simulation", "process", "process_feature"],
            coords={"process_feature": ["active", "llr_removal"]},
        ),
        Amask=np.stack(Amask_list, axis=0),
        Zmask=np.stack(Zmask_list, axis=0),
    )
