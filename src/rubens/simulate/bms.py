import jax
import jax.numpy as jnp
import numpy as np
import functools
import itertools
from dataclasses import dataclass
from typing import Tuple

@dataclass(frozen=True)
class Definition:
    n_dimensions: int
    components: Tuple[Tuple[int, Tuple[int, ...]], ...]

    @property
    def zooms(self) -> Tuple[int, ...]:
        return tuple(c[0] for c in self.components)

    @property
    def dimensions(self) -> Tuple[Tuple[int, ...], ...]:
        return tuple(c[1] for c in self.components)

    @property
    def num_basis_fns(self) -> int:
        return sum((2**zoom) ** len(dims) for zoom, dims in self.components)


def get_all_combinations(n):
    elements = list(range(n))
    all_combinations = []
    for k in range(1, n + 1):
        combinations_k = itertools.combinations(elements, k)
        all_combinations.extend(combinations_k)
    return all_combinations


def create_zooms(expdim, n_dimensions, expdim_min=1):
    zooms = []
    dimensions = []
    for combination in get_all_combinations(n_dimensions):
        for zoom in range(expdim_min, expdim + 1):
            zooms.append(zoom)
            dimensions.append(tuple(combination))
    zooms = tuple(zooms)
    dimensions = tuple(dimensions)
    return zooms, dimensions


def create_a_values(zooms, dimensions, n_dimensions):
    a_values = []
    for zoom, combination in zip(zooms, dimensions):
        a_dims = np.array([2**zoom if i in combination else 1 for i in range(n_dimensions)])

        a_value = jnp.zeros(a_dims)
        a_values.append(a_value)
    return a_values


def concatenate_a(a_split):
    a = []
    splits = []
    shapes = []
    for a_value in a_split:
        a.append(a_value.flatten())
        splits.append(jnp.size(a_value))
        shapes.append(tuple([int(i) for i in a_value.shape]))
    a = jnp.concatenate(a)
    splits = tuple(splits)
    shapes = tuple(shapes)
    return a, splits, shapes


@functools.partial(jax.jit, static_argnames=["cumsplits", "shapes"])
def split_a_values(a, cumsplits, shapes):
    a_values = []
    a_split = jnp.split(a, cumsplits)
    for value, shape in zip(a_split, shapes):
        a_values.append(value.reshape(shape))
    a_values = tuple(a_values)
    return a_values


def calculate_weights(
    knot_positions, x, relative_smoothness=1.0, kernel="normal", distance="euclidean"
):
    scale = len(knot_positions[0])
    knot_mesh = jnp.stack(jnp.meshgrid(*knot_positions, indexing="ij"), -1).reshape(
        -1, len(knot_positions)
    )

    # pairwise euclidean distance between all knots
    if distance == "euclidean":
        distances = (
            jnp.sqrt(jnp.sum((x[:, None] - knot_mesh[None]) ** 2, axis=-1))
            / relative_smoothness
            * scale
        )
    elif distance == "manhattan":
        distances = (
            jnp.sum(jnp.abs(x[:, None] - knot_mesh[None]), axis=-1) / relative_smoothness * scale
        )
    else:
        raise NotImplementedError

    # bump
    if kernel == "bump":
        weights = jnp.where(jnp.abs(distances) > 1, 0.0, jnp.exp(-1 / (1 - (distances) ** 2))) * 2
    elif kernel == "normal":
        weights = jnp.exp(-(distances**2))
    return weights


@functools.partial(
    jax.jit,
    static_argnames=["a_zooms", "a_dimensions", "relative_smoothness", "kernel", "distance"],
)
def calculate_multiscale_weights(
    x_value, a_zooms, a_dimensions, relative_smoothness=1.0, kernel="normal", distance="euclidean"
):
    weights = []
    for zoom, dimensions in zip(a_zooms, a_dimensions):
        knot_positions = [jnp.linspace(0.0, 1.0, 2**zoom) for _ in dimensions]
        weights_scale = calculate_weights(
            knot_positions,
            x_value[:, dimensions],
            relative_smoothness=relative_smoothness,
            kernel=kernel,
            distance=distance,
        )
        weights.append(weights_scale)
    weights = jnp.concatenate(weights, -1)
    return weights


@functools.partial(jax.jit, static_argnames=["expdim", "n_dimensions"])
def calculate_likelihood(logits, x, expdim, n_dimensions):
    bin_idx = (x // (1 / 2**expdim)).astype(int)

    raveled_bin_idx = jnp.ravel_multi_index(
        bin_idx.T, [2**expdim] * n_dimensions, mode="clip", order="C"
    )
    x_logit = logits.flatten().take(raveled_bin_idx)
    return x_logit


@functools.partial(jax.jit, static_argnames=["expdim", "n_dimensions"])
def calculate_likelihood_bilinear(logits, x, expdim, n_dimensions):
    logits = logits

    widths = np.array([2**expdim for _ in range(n_dimensions)]) - 1

    # assert n_dimensions == 2
    bin_idx = jnp.clip((x * widths.astype(float)).astype(int), 0, widths - 1)

    # bilinear interpolation
    hypercube_vertices = jnp.array(list(itertools.product([0, 1], repeat=n_dimensions)))
    idxs = bin_idx[:, None, :] + hypercube_vertices[None, :]
    idxs = jnp.ravel_multi_index(idxs.T, widths + 1, mode="clip", order="C").T
    f_hypercube = jnp.take(logits.flatten(), idxs)

    n_batch_dimensions = 1
    alphas = []
    for dim in range(n_dimensions):
        X = x[:, dim] * widths[dim] - bin_idx[:, dim]
        alphas.extend([jnp.stack([1 - X, X], -1), (0, dim + n_batch_dimensions)])

    interpolated = jax.numpy.einsum(
        f_hypercube.reshape(-1, *(2,) * n_dimensions),
        tuple(
            range(n_dimensions + n_batch_dimensions)
        ),  # if more batch dimensions, make sure to add here
        *alphas,
        (0,),
    )
    return interpolated


def _calculate_logits(y, n_dimensions, zoom):
    # trapz norm
    denominator = jnp.exp(y)
    for dim in range(n_dimensions):
        denominator = jnp.trapezoid(denominator, dx=1 / (2**zoom), axis=0)
    logits = y - jnp.log(denominator)
    return logits

def _log_prob(value, a, weights, zoom, n_dimensions):
    y = jax.lax.dot(a, weights.T).reshape([2**zoom] * n_dimensions)
    logits = _calculate_logits(y, n_dimensions, zoom)

    log_prob = calculate_likelihood_bilinear(logits, value, zoom, n_dimensions)
    return log_prob




@functools.partial(jax.jit, static_argnames=["widths", "batch_shape"])
def _sample(logits, widths, batch_shape, key):
    key1, key2 = jax.random.split(key)
    widths = np.array(widths)
    n_dimensions = len(widths)

    # categorical is slow because it will independently sample, leading to a massive tensor
    # random choice uses heuristic to sample from a single tensor
    # bin_idx = jax.random.categorical(key1, logits.flatten(), shape=(*batch_shape,))
    # bin_idx = jax.random.choice(key1, len(logits), p=jnp.exp(logits).flatten() ** (max(1, len(widths) - 1)), shape=batch_shape)
    # bin_idx = jax.random.choice(key1, len(logits), p=jnp.exp(logits).flatten(), shape=batch_shape)
    # bin_idx = jax.random.choice(key1, len(logits), p=jnp.exp(logits).flatten() ** 2 / 2, shape=batch_shape)
    bin_idx = jax.random.choice(
        key1, len(logits), p=jnp.exp(logits).flatten(), shape=batch_shape
    )

    bin_position = jnp.stack(jnp.unravel_index(bin_idx, widths), axis=-1)
    alpha = jax.random.uniform(key2, (*batch_shape, n_dimensions))

    sample = (bin_position + alpha) / widths
    return sample


def sample(
    a,
    key,
    definition,
    shape,
    kernel = "normal",
    relative_smoothness = 1,
    zoom = 4,
    weights = None,
):
    n_dimensions = definition.n_dimensions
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
    n = 100 if n_dimensions <= 3 else 5
    x_positions = [jnp.linspace(0.0, 1.0, n) for _ in range(n_dimensions)]
    x_value = jnp.stack(jnp.meshgrid(*x_positions, indexing="ij"), -1).reshape(
        -1, len(x_positions)
    )
    logits = _log_prob(x_value, a, weights, zoom, n_dimensions)
    widths = tuple([n for _ in range(n_dimensions)])
    if isinstance(shape, int):
        shape = (shape,)
    y = _sample(logits, widths, tuple(shape), key=key)
    return y