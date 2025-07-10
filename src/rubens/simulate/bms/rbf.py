import jax
import jax.numpy as jnp
import numpy as np
import functools
import itertools
from dataclasses import dataclass
from typing import Tuple, List, Sequence, Literal, Any

# ==============================================================================
# Model Definition and Parameter Handling
# ==============================================================================


@dataclass(frozen=True)
class Definition:
    """
    Defines the static structure of a multi-scale spline density model.

    This class specifies which dimensions are modeled and at what resolution ("zoom").
    It's "frozen" to be hashable, which is required for use in JIT-compiled
    JAX functions.

    Attributes:
        n_dimensions: The total dimensionality of the space the model lives in.
        components: A tuple of (zoom, dims) pairs. Each pair defines a basis
                    function grid. `zoom` is an integer determining the grid
                    resolution (2**zoom points per dim), and `dims` is a tuple
                    of dimension indices that this grid spans.
    """

    n_dimensions: int
    components: Tuple[Tuple[int, Tuple[int, ...]], ...]

    @property
    def zooms(self) -> Tuple[int, ...]:
        """A convenience property to get a flat tuple of all zoom levels."""
        return tuple(c[0] for c in self.components)

    @property
    def dimensions(self) -> Tuple[Tuple[int, ...], ...]:
        """A convenience property to get a flat tuple of all dimension combinations."""
        return tuple(c[1] for c in self.components)

    @property
    def num_basis_fns(self) -> int:
        """Calculates the total number of basis functions (knots) in the model."""
        return sum((2**zoom) ** len(dims) for zoom, dims in self.components)
    
from collections import namedtuple
Definition = namedtuple(
    "Definition",
    ["zooms", "dimensions", "n_dimensions"],
)

def get_all_combinations(n: int) -> List[Tuple[int, ...]]:
    """
    Generates all non-empty combinations of dimension indices from 0 to n-1.

    For n=3, returns [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)].
    This is used to create model components for all possible dimensional interactions.

    Args:
        n: The total number of dimensions.

    Returns:
        A list of tuples, where each tuple is a combination of dimension indices.
    """
    elements = list(range(n))
    all_combinations = []
    for k in range(1, n + 1):
        combinations_k = itertools.combinations(elements, k)
        all_combinations.extend(combinations_k)
    return all_combinations


def create_zooms(
    expdim: int, n_dimensions: int, expdim_min: int = 1
) -> Tuple[Tuple[int, ...], Tuple[Tuple[int, ...], ...]]:
    """
    Creates a full multi-scale definition for a given max zoom level.

    This function programmatically builds a model `Definition` that includes
    grids for all dimensional combinations at all zoom levels from `expdim_min`
    to `expdim`.

    Args:
        expdim: The maximum zoom exponent (e.g., 4 for a 16x16 grid).
        n_dimensions: The total dimensionality of the space.
        expdim_min: The minimum zoom exponent to start from.

    Returns:
        A tuple containing (zooms, dimensions), suitable for creating a `Definition`.
    """
    zooms = []
    dimensions = []
    for combination in get_all_combinations(n_dimensions):
        for zoom in range(expdim_min, expdim + 1):
            zooms.append(zoom)
            dimensions.append(tuple(combination))
    zooms = tuple(zooms)
    dimensions = tuple(dimensions)
    return zooms, dimensions


def create_a_values(
    zooms: Sequence[int], dimensions: Sequence[Tuple[int, ...]], n_dimensions: int
) -> List[jnp.ndarray]:
    """
    Creates a list of zero-initialized parameter tensors ('a' values).

    Each tensor in the list corresponds to one component of the model definition
    and has the correct shape for that component's grid. This "split" representation
    is intuitive but less efficient for JAX than a single flat vector.

    Args:
        zooms: Sequence of zoom levels for each component.
        dimensions: Sequence of dimension combinations for each component.
        n_dimensions: The total dimensionality of the space.

    Returns:
        A list of JAX arrays, each initialized to zeros with the appropriate shape.
    """
    a_values = []
    for zoom, combination in zip(zooms, dimensions):
        # The shape is (2**zoom) for dimensions in the combination, and 1 otherwise.
        a_dims = np.array([2**zoom if i in combination else 1 for i in range(n_dimensions)])
        a_value = jnp.zeros(a_dims)
        a_values.append(a_value)
    return a_values


def concatenate_a(
    a_split: List[jnp.ndarray],
) -> Tuple[jnp.ndarray, Tuple[int, ...], Tuple[Tuple[int, ...], ...]]:
    """
    Flattens a list of parameter tensors into a single vector for efficient processing.

    JAX works best with flat vectors for optimization and operations. This function
    also returns the metadata needed to reconstruct the original shapes.

    Args:
        a_split: A list of parameter tensors, as created by `create_a_values`.

    Returns:
        a: The single, flat JAX array of all parameters.
        splits: A tuple of integers indicating the size of each original tensor.
        shapes: A tuple of tuples indicating the shape of each original tensor.
    """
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
def split_a_values(
    a: jnp.ndarray, cumsplits: Tuple[int, ...], shapes: Tuple[Tuple[int, ...], ...]
) -> Tuple[jnp.ndarray, ...]:
    """
    Reconstructs the list of shaped parameter tensors from a single flat vector.

    This is the inverse operation of `concatenate_a`. It is JIT-compiled for speed.

    Args:
        a: The flat vector of all parameters.
        cumsplits: The cumulative sum of the sizes of the original tensors. Used by jnp.split.
        shapes: The original shapes to restore each split part to.

    Returns:
        A tuple of JAX arrays with their original, meaningful shapes.
    """
    a_values = []
    a_split = jnp.split(a, cumsplits)
    for value, shape in zip(a_split, shapes):
        a_values.append(value.reshape(shape))
    a_values = tuple(a_values)
    return a_values


# ==============================================================================
# Core Density Calculation (Radial Basis Functions)
# ==============================================================================


def calculate_weights(
    knot_positions: List[jnp.ndarray],
    x: jnp.ndarray,
    relative_smoothness: float = 1.0,
    kernel: Literal["normal", "bump"] = "normal",
    distance: Literal["euclidean", "manhattan"] = "euclidean",
) -> jnp.ndarray:
    """
    Calculates the influence (weights) of a grid of knots on input points `x`.

    This function implements a Radial Basis Function (RBF) layer. For each point in `x`,
    it computes a weight corresponding to each knot in the grid, based on the distance
    between the point and the knot.

    Args:
        knot_positions: A list of 1D arrays, where each array defines the knot
                        locations along one dimension.
        x: An array of input points, shape (n_points, n_dims_of_this_grid).
        relative_smoothness: A scaling factor for the kernel width. Higher values
                             make the basis functions wider and the resulting
                             density smoother.
        kernel: The type of RBF kernel to use. "normal" is a Gaussian.
        distance: The distance metric to use between points and knots.

    Returns:
        A weight matrix of shape (n_points, n_knots).
    """
    # The scale is determined by the number of knots along one dimension.
    # It's used to make the kernel width proportional to the inter-knot distance.
    scale = len(knot_positions[0])

    # Create the full multi-dimensional grid of knot locations.
    knot_mesh = jnp.stack(jnp.meshgrid(*knot_positions, indexing="ij"), -1).reshape(
        -1, len(knot_positions)
    )

    # Calculate pairwise distances between all input points and all knots.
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
        raise NotImplementedError(f"Distance '{distance}' not implemented.")

    # Apply the kernel function to transform distances into weights.
    if kernel == "bump":
        # A compactly supported C-infinity function. Weight is zero if distance > 1.
        weights = jnp.where(jnp.abs(distances) > 1, 0.0, jnp.exp(-1 / (1 - (distances) ** 2))) * 2
    elif kernel == "normal":
        # A standard Gaussian (squared exponential) kernel.
        weights = jnp.exp(-(distances**2))
    else:
        raise NotImplementedError(f"Kernel '{kernel}' not implemented.")

    return weights


@functools.partial(
    jax.jit,
    static_argnames=["a_zooms", "a_dimensions", "relative_smoothness", "kernel", "distance"],
)
def calculate_multiscale_weights(
    x_value: jnp.ndarray,
    a_zooms: Tuple[int, ...],
    a_dimensions: Tuple[Tuple[int, ...], ...],
    relative_smoothness: float = 1.0,
    kernel: Literal["normal", "bump"] = "normal",
    distance: Literal["euclidean", "manhattan"] = "euclidean",
) -> jnp.ndarray:
    """
    Calculates weights for all components of a multi-scale model and concatenates them.

    This function iterates through each component defined in `a_zooms` and `a_dimensions`,
    calculates the weights for that specific grid, and concatenates the results into a
    single weight vector for each input point.

    Args:
        x_value: An array of input points, shape (n_points, n_total_dims).
        a_zooms: Tuple of zoom levels for each model component.
        a_dimensions: Tuple of dimension combinations for each model component.
        All other args are passed to `calculate_weights`.

    Returns:
        A weight matrix of shape (n_points, total_num_basis_fns).
    """
    weights = []
    for zoom, dimensions in zip(a_zooms, a_dimensions):
        # Create the knot locations for the current component's grid.
        knot_positions = [jnp.linspace(0.0, 1.0, 2**zoom) for _ in dimensions]
        # Select the relevant dimensions from the input points.
        x_subset = x_value[:, dimensions]

        weights_scale = calculate_weights(
            knot_positions,
            x_subset,
            relative_smoothness=relative_smoothness,
            kernel=kernel,
            distance=distance,
        )
        weights.append(weights_scale)

    # Combine weights from all components into one large matrix.
    weights = jnp.concatenate(weights, -1)
    return weights
