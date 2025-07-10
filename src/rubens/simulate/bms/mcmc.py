import jax
import jax.numpy as jnp
from typing import Callable
import functools
from dataclasses import dataclass
from typing import Tuple
from rubens.simulate.bms import rbf
import blackjax
import numpy as np


def make_log_prob_fn(
    definition: rbf.Definition,
    parameters_a: jnp.ndarray,
    relative_smoothness: float = 1.0,
    kernel: str = "normal",
) -> Callable[[jnp.ndarray], float]:
    def log_prob_fn(x: jnp.ndarray) -> float:
        is_in_domain = jnp.all((x >= 0.0) & (x <= 1.0))
        x_batched = x.reshape(1, -1)
        weights = rbf.calculate_multiscale_weights(
            x_batched, definition.zooms, definition.dimensions, relative_smoothness, kernel=kernel
        )
        unnormalized_log_prob = jnp.dot(parameters_a, weights.T).squeeze()
        return jax.lax.cond(is_in_domain, lambda: unnormalized_log_prob, lambda: -jnp.inf)

    return log_prob_fn


# ==============================================================================
# SAMPLER FUNCTIONS (Now with multi-chain capability)
# ==============================================================================


@functools.partial(
    jax.jit,
    static_argnames=["log_prob_fn", "n_dimensions", "num_samples", "num_burnin"],
)
def sample_single_chain_nuts(
    rng_key: jax.random.PRNGKey,
    log_prob_fn: Callable,
    n_dimensions: int,
    num_samples: int,
    num_burnin: int,
    initial_position: jnp.ndarray,
    step_size: float = 1e-2,
):
    """This is the single-chain sampler from before, renamed for clarity."""
    inverse_mass_matrix = jnp.eye(n_dimensions)
    # nuts_kernel = blackjax.hmc(log_prob_fn, step_size, inverse_mass_matrix, 30)
    nuts_kernel = blackjax.nuts(log_prob_fn, step_size, inverse_mass_matrix)
    initial_state = nuts_kernel.init(initial_position)

    burnin_key, sampling_key = jax.random.split(rng_key)

    def inference_loop(state, key):
        new_state, _ = nuts_kernel.step(key, state)
        return new_state, new_state.position

    final_burnin_state, _ = jax.lax.scan(
        lambda s, k: (nuts_kernel.step(k, s)[0], None),
        initial_state,
        jax.random.split(burnin_key, num_burnin),
    )
    _, samples = jax.lax.scan(
        inference_loop, final_burnin_state, jax.random.split(sampling_key, num_samples)
    )

    return samples


def sample_multi_chain(
    rng_key: jax.random.PRNGKey,
    num_chains: int,
    log_prob_fn: Callable,
    n_dimensions: int,
    num_samples: int,
    num_burnin: int,
    step_size: float = 1e-2,
):
    """Runs multiple NUTS chains in parallel using vmap."""
    # 1. Create a batch of random keys and initial positions
    chain_keys = jax.random.split(rng_key, num_chains)
    initial_positions = jax.random.uniform(
        jax.random.split(rng_key, 1)[0],  # Use a different key for positions
        shape=(num_chains, n_dimensions),
    )

    # 2. Use vmap to parallelize the single-chain sampler
    # `in_axes` specifies how to map over the arguments:
    # 0: map over the first axis of `chain_keys`
    # None: broadcast this argument (it's the same for all chains)
    # 0: map over the first axis of `initial_positions`
    vectorized_sampler = jax.vmap(
        sample_single_chain_nuts, in_axes=(0, None, None, None, None, 0, None)
    )

    print(f"Running {num_chains} chains in parallel with vmap...")
    all_samples = vectorized_sampler(
        chain_keys,
        log_prob_fn,
        n_dimensions,
        num_samples,
        num_burnin,
        initial_positions,
        step_size,
    )

    return all_samples


def sample(
    a: jnp.ndarray,
    key: jax.random.PRNGKey,
    definition: rbf.Definition,
    shape: Tuple[int, ...] = (50000,),
    kernel: str = "normal",
    relative_smoothness: float = 1,
    num_chains: int = 100,
    num_burnin: int = 500,
) -> jnp.ndarray:
    log_prob_for_sampling = make_log_prob_fn(
        definition, a, relative_smoothness=relative_smoothness, kernel=kernel
    )
    total_samples = np.prod(shape)
    num_samples_per_chain = total_samples // num_chains

    print(
        f"Sampling {total_samples} points in total, {num_samples_per_chain} per chain, {num_chains} chains."
    )
    multi_chain_samples = sample_multi_chain(
        key,
        num_chains,
        log_prob_for_sampling,
        definition.n_dimensions,
        num_samples=num_samples_per_chain,
        num_burnin=num_burnin,
    )
    multi_chain_samples.block_until_ready()
    return multi_chain_samples.reshape(-1, definition.n_dimensions)[: shape[0], :]
