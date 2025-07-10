import functools
import itertools
from typing import Any, Tuple
import jax
import jax.numpy as jnp
import numpy as np
from .rbf import calculate_multiscale_weights

@functools.partial(jax.jit, static_argnames=["expdim", "n_dimensions"])
def calculate_likelihood(logits: jnp.ndarray, x: jnp.ndarray, expdim: int, n_dimensions: int) -> jnp.ndarray:
    """
    Calculates likelihood using nearest-neighbor lookup on a logit grid.

    This is a simple but coarse method. It discretizes the input space and finds
    the logit of the bin that each point `x` falls into.

    Args:
        logits: An N-dimensional array of log-probabilities.
        x: Input points, shape (n_points, n_dimensions).
        expdim: The zoom exponent of the logit grid.
        n_dimensions: The number of dimensions.

    Returns:
        The logit value for each point in `x`.
    """
    # Find the integer index of the bin for each point.
    bin_idx = (x // (1 / 2**expdim)).astype(int)

    # Convert multi-dimensional indices to flat indices for lookup.
    raveled_bin_idx = jnp.ravel_multi_index(
        bin_idx.T, [2**expdim] * n_dimensions, mode="clip", order="C"
    )
    # Perform the lookup.
    x_logit = logits.flatten().take(raveled_bin_idx)
    return x_logit


@functools.partial(jax.jit, static_argnames=["expdim", "n_dimensions"])
def calculate_likelihood_bilinear(logits: jnp.ndarray, x: jnp.ndarray, expdim: int, n_dimensions: int) -> jnp.ndarray:
    """
    Calculates likelihood using N-linear interpolation on a logit grid.

    This is a significant improvement over nearest-neighbor. It provides a
    continuous and smoother likelihood surface by interpolating between the
    vertices of the hypercube bin that each point `x` falls into.

    Args:
        logits: An N-dimensional array of log-probabilities.
        x: Input points, shape (n_points, n_dimensions).
        expdim: The zoom exponent of the logit grid.
        n_dimensions: The number of dimensions.

    Returns:
        The interpolated logit value for each point in `x`.
    """
    # Grid dimensions.
    widths = np.array([2**expdim for _ in range(n_dimensions)]) - 1

    # Find the integer index of the bottom-left-front... corner of the hypercube.
    bin_idx = jnp.clip((x * widths.astype(float)).astype(int), 0, widths - 1)

    # Get all 2^n_dimensions vertices of the hypercube for each point.
    hypercube_vertices = jnp.array(list(itertools.product([0, 1], repeat=n_dimensions)))
    idxs = bin_idx[:, None, :] + hypercube_vertices[None, :]
    # Ravel indices and look up the logit values at all vertices.
    idxs = jnp.ravel_multi_index(idxs.T, widths + 1, mode="clip", order="C").T
    f_hypercube = jnp.take(logits.flatten(), idxs)

    # Prepare for N-linear interpolation using Einstein summation.
    # This is a clever way to generalize interpolation to any number of dimensions.
    n_batch_dimensions = 1
    alphas = []
    for dim in range(n_dimensions):
        # Calculate the fractional distance of the point within its bin.
        X = x[:, dim] * widths[dim] - bin_idx[:, dim]
        # The interpolation weights are (1-X) and X.
        alphas.extend([jnp.stack([1 - X, X], -1), (0, dim + n_batch_dimensions)])

    # Perform the N-linear interpolation using einsum.
    interpolated = jax.numpy.einsum(
        f_hypercube.reshape(-1, *(2,) * n_dimensions),
        tuple(range(n_dimensions + n_batch_dimensions)),
        *alphas,
        (0,), # The output dimensions (just the batch dim).
    )
    return interpolated


def _calculate_logits(y: jnp.ndarray, n_dimensions: int, zoom: int) -> jnp.ndarray:
    """
    Normalizes an unnormalized log-density grid via numerical integration.

    This function computes the normalization constant (partition function) by
    performing trapezoidal integration over the grid. This step is extremely
    expensive and does not scale with `n_dimensions`.

    Args:
        y: The N-dimensional grid of unnormalized log-densities.
        n_dimensions: The number of dimensions.
        zoom: The zoom exponent of the grid.

    Returns:
        A normalized grid of log-probabilities (logits).
    """
    # Convert to probability space for integration.
    denominator = jnp.exp(y)
    # Sequentially integrate over each dimension.
    for dim in range(n_dimensions):
        denominator = jnp.trapezoid(denominator, dx=1 / (2**zoom), axis=0)
    # Convert back to log space and subtract the log normalization constant.
    logits = y - jnp.log(denominator)
    return logits


def _log_prob(value: jnp.ndarray, a: jnp.ndarray, weights: jnp.ndarray, zoom: int, n_dimensions: int) -> jnp.ndarray:
    """
    Full grid-based log-probability calculation pipeline.
    
    This function combines weight calculation, dot product with parameters,
    grid reshaping, normalization, and interpolation.
    """
    # Linear combination of parameters and weights gives the unnormalized log-density.
    y = jax.lax.dot(a, weights.T).reshape([2**zoom] * n_dimensions)
    # Normalize the grid to get true log-probabilities.
    logits = _calculate_logits(y, n_dimensions, zoom)
    # Interpolate to find the log-prob at the specific input `value`.
    log_prob = calculate_likelihood_bilinear(logits, value, zoom, n_dimensions)
    return log_prob


@functools.partial(jax.jit, static_argnames=["widths", "batch_shape"])
def _sample(logits: jnp.ndarray, widths: Tuple[int, ...], batch_shape: Tuple[int, ...], key: jax.random.PRNGKey) -> jnp.ndarray:
    """
    Samples from a discrete probability grid.

    This function performs categorical sampling on a flattened logit grid and then
    adds uniform noise to convert the discrete bin sample into a continuous sample.
    This also suffers from the curse of dimensionality due to the size of `logits`.
    """
    key1, key2 = jax.random.split(key)
    widths = np.array(widths)
    n_dimensions = len(widths)

    # `jax.random.choice` is often more efficient than `categorical` for large distributions.
    # We sample a flat index from the flattened probability grid.
    bin_idx = jax.random.choice(
        key1, len(logits.flatten()), p=jnp.exp(logits).flatten(), shape=batch_shape
    )

    # Convert the flat index back to a multi-dimensional bin position.
    bin_position = jnp.stack(jnp.unravel_index(bin_idx, widths), axis=-1)
    
    # Add uniform noise within the chosen bin to make the sample continuous.
    alpha = jax.random.uniform(key2, (*batch_shape, n_dimensions))

    sample = (bin_position + alpha) / widths
    return sample


def sample(
    a: jnp.ndarray,
    key: jax.random.PRNGKey,
    definition: Any, # Should be the Definition class
    shape: Any, # int or tuple of ints
    kernel: str = "normal",
    relative_smoothness: float = 1,
    zoom: int = 4,
    weights: jnp.ndarray = None,
) -> jnp.ndarray:
    """
    Top-level function for the grid-based sampling method.

    This function orchestrates the entire process of creating a grid, calculating
    logits on it, and then sampling from that grid.
    """
    n_dimensions = definition.n_dimensions
    
    # Pre-calculate the large weight matrix if not provided.
    if weights is None:
        x_positions = [jnp.linspace(0.0, 1.0, 2 ** (zoom)) for _ in range(n_dimensions)]
        x_value = jnp.stack(jnp.meshgrid(*x_positions, indexing="ij"), -1).reshape(
            -1, len(x_positions)
        )
        weights = calculate_multiscale_weights(
            x_value,
            definition.zooms,
            definition.dimensions,
            relative_smoothness=relative_smoothness,
            kernel=kernel,
        )
        
    # Create the evaluation grid. The resolution 'n' is reduced for higher dimensions
    # as a heuristic to avoid memory explosion.
    n = 100 if n_dimensions <= 3 else 5
    x_positions = [jnp.linspace(0.0, 1.0, n) for _ in range(n_dimensions)]
    x_value = jnp.stack(jnp.meshgrid(*x_positions, indexing="ij"), -1).reshape(
        -1, len(x_positions)
    )
    
    # Calculate the normalized log-probability grid.
    logits = _log_prob(x_value, a, weights, zoom, n_dimensions)
    
    widths = tuple([n for _ in range(n_dimensions)])
    if isinstance(shape, int):
        shape = (shape,)
        
    # Sample from the grid.
    y = _sample(logits.reshape(widths), widths, tuple(shape), key=key)
    return y