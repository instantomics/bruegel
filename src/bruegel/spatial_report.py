from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from .plot import RectangleCollection


def compute_gene_module_scores(
    adata,
    modules: Mapping[str, Sequence[str]],
    *,
    layer: str | None = "counts",
    target_sum: float = 10_000.0,
    log1p: bool = True,
) -> pd.DataFrame:
    """Compute library-size-normalized sums for named gene modules."""

    if not modules:
        raise ValueError("modules must contain at least one named gene set")
    matrix = adata.layers[layer] if layer is not None else adata.X
    if matrix is None:
        raise ValueError("The requested expression matrix is absent")
    if target_sum <= 0 or not np.isfinite(target_sum):
        raise ValueError("target_sum must be a positive finite number")

    var_names = tuple(adata.var_names.astype(str))
    index_by_gene = {gene: index for index, gene in enumerate(var_names)}
    if "symbol" in adata.var:
        for index, symbol in enumerate(adata.var["symbol"].astype(str)):
            index_by_gene.setdefault(symbol, index)

    library_sizes = _row_sums(matrix)
    denominator = np.where(library_sizes > 0, library_sizes, 1.0)
    result: dict[str, np.ndarray] = {}
    found: dict[str, list[str]] = {}
    missing: dict[str, list[str]] = {}
    for name, genes in modules.items():
        if not isinstance(name, str) or not name:
            raise ValueError("module names must be non-empty strings")
        requested = tuple(dict.fromkeys(str(gene) for gene in genes))
        indices = [index_by_gene[gene] for gene in requested if gene in index_by_gene]
        found[name] = [gene for gene in requested if gene in index_by_gene]
        missing[name] = [gene for gene in requested if gene not in index_by_gene]
        values = np.zeros(adata.n_obs, dtype=np.float64)
        if indices:
            values = _row_sums(matrix[:, indices]) / denominator * target_sum
        if log1p:
            values = np.log1p(values)
        result[name] = values

    frame = pd.DataFrame(result, index=adata.obs_names.copy())
    frame.attrs["genes_found"] = found
    frame.attrs["genes_missing"] = missing
    frame.attrs["normalization"] = {
        "target_sum": float(target_sum),
        "log1p": bool(log1p),
        "layer": layer,
    }
    return frame


def select_zoom_extent(
    coordinates,
    values,
    *,
    width: float,
    height: float | None = None,
    candidate_count: int = 128,
) -> np.ndarray:
    """Select an axis-aligned zoom containing strong local module signal."""

    coordinates = _coordinates(coordinates)
    values = _values(values, len(coordinates))
    height = width if height is None else height
    if width <= 0 or height <= 0:
        raise ValueError("zoom width and height must be positive")
    finite_values = np.where(np.isfinite(values), values, -np.inf)
    count = min(max(1, int(candidate_count)), len(values))
    candidates = np.argpartition(finite_values, -count)[-count:]
    best_center = coordinates[int(np.nanargmax(finite_values))]
    best_score = -np.inf
    half = np.asarray([width / 2, height / 2])
    for candidate in candidates:
        center = coordinates[candidate]
        inside = np.all(np.abs(coordinates - center) <= half, axis=1)
        score = float(np.clip(values[inside], 0, None).sum())
        if score > best_score:
            best_score = score
            best_center = center
    return np.asarray(
        [
            [best_center[0] - width / 2, best_center[0] + width / 2],
            [best_center[1] - height / 2, best_center[1] + height / 2],
        ]
    )


def plot_spatial_values(
    coordinates,
    values,
    *,
    title: str | None = None,
    label: str | None = None,
    bin_size: float = 1.0,
    extents=None,
    cmap="viridis",
    vmax_quantile: float = 0.99,
    rotation: float = 0.0,
    remove_zeros: bool = False,
    figsize=(6.0, 5.0),
):
    """Plot continuous values as physical square spatial bins."""

    coordinates = _coordinates(coordinates)
    values = _values(values, len(coordinates))
    extents = _extents(extents, coordinates, padding=bin_size / 2)
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    artist = _draw_spatial_values(
        ax,
        coordinates,
        values,
        bin_size=bin_size,
        extents=extents,
        cmap=cmap,
        vmax_quantile=vmax_quantile,
        rotation=rotation,
        remove_zeros=remove_zeros,
    )
    if artist is not None:
        fig.colorbar(artist, ax=ax, label=label, shrink=0.72)
    _format_spatial_axis(ax, extents, title)
    return fig


def plot_module_grid(
    coordinates,
    scores: pd.DataFrame,
    *,
    bin_size: float,
    extents=None,
    ncols: int = 3,
    cmap="magma",
    vmax_quantile: float = 0.99,
    rotation: float = 0.0,
):
    """Plot a reusable grid of named spatial module scores."""

    coordinates = _coordinates(coordinates)
    if len(scores) != len(coordinates):
        raise ValueError("scores and coordinates must have matching rows")
    if scores.shape[1] == 0:
        raise ValueError("scores must have at least one column")
    extents = _extents(extents, coordinates, padding=bin_size / 2)
    ncols = min(max(1, int(ncols)), scores.shape[1])
    nrows = int(np.ceil(scores.shape[1] / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.0 * ncols, 4.2 * nrows),
        constrained_layout=True,
        squeeze=False,
    )
    for ax, name in zip(axes.flat, scores.columns, strict=False):
        artist = _draw_spatial_values(
            ax,
            coordinates,
            scores[name].to_numpy(),
            bin_size=bin_size,
            extents=extents,
            cmap=cmap,
            vmax_quantile=vmax_quantile,
            rotation=rotation,
            remove_zeros=False,
        )
        _format_spatial_axis(ax, extents, str(name))
        if artist is not None:
            fig.colorbar(artist, ax=ax, shrink=0.7)
    for ax in axes.flat[scores.shape[1] :]:
        ax.remove()
    return fig


def plot_registered_spatial_values(
    image_path: str | Path,
    registered_pixel_coordinates,
    values,
    *,
    microns_per_pixel: float,
    bin_size: float,
    extents,
    title: str | None = None,
    label: str | None = None,
    cmap="magma",
    vmax_quantile: float = 0.99,
    rotation: float = 0.0,
    alpha_image: float = 0.75,
    alpha_bins: float = 0.72,
    grayscale: bool = True,
    figsize=(6.0, 6.0),
):
    """Overlay continuous spatial values on a registered pyramidal TIFF region."""

    if microns_per_pixel <= 0:
        raise ValueError("microns_per_pixel must be positive")
    pixel_coordinates = _coordinates(registered_pixel_coordinates)
    coordinates = pixel_coordinates * microns_per_pixel
    values = _values(values, len(coordinates))
    extents = _extents(extents, coordinates)
    image, image_extents = _read_tiff_region(
        image_path,
        extents / microns_per_pixel,
        microns_per_pixel=microns_per_pixel,
    )
    if grayscale:
        image_dtype = image.dtype
        gray = np.asarray(image[..., :3], dtype=np.float32).mean(axis=2)
        image = np.repeat(gray[..., None], 3, axis=2)
        if np.issubdtype(image_dtype, np.integer):
            image = np.rint(image).astype(image_dtype)

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.imshow(
        image,
        extent=[image_extents[0, 0], image_extents[0, 1], image_extents[1, 1], image_extents[1, 0]],
        alpha=alpha_image,
    )
    artist = _draw_spatial_values(
        ax,
        coordinates,
        values,
        bin_size=bin_size,
        extents=extents,
        cmap=cmap,
        vmax_quantile=vmax_quantile,
        rotation=rotation,
        remove_zeros=True,
        alpha=alpha_bins,
    )
    if artist is not None:
        fig.colorbar(artist, ax=ax, label=label, shrink=0.72)
    _format_spatial_axis(ax, extents, title)
    return fig


def plot_registered_spatial_categories(
    image_path: str | Path,
    registered_pixel_coordinates,
    categories,
    *,
    category_colors: Mapping[str, str],
    microns_per_pixel: float,
    bin_size: float,
    extents,
    title: str | None = None,
    rotation: float = 0.0,
    alpha_image: float = 1.0,
    alpha_bins: float = 0.55,
    figsize=(6.0, 6.0),
):
    """Overlay named categorical spatial supports on a registered TIFF region."""

    if microns_per_pixel <= 0:
        raise ValueError("microns_per_pixel must be positive")
    pixel_coordinates = _coordinates(registered_pixel_coordinates)
    coordinates = pixel_coordinates * microns_per_pixel
    labels = np.asarray(categories, dtype=object)
    if labels.shape != (len(coordinates),):
        raise ValueError("categories must contain one value per coordinate")
    unknown = set(labels.astype(str)).difference(category_colors)
    if unknown:
        raise ValueError(f"category_colors are missing labels: {sorted(unknown)}")
    extents = _extents(extents, coordinates)
    image, image_extents = _read_tiff_region(
        image_path,
        extents / microns_per_pixel,
        microns_per_pixel=microns_per_pixel,
    )

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.imshow(
        image,
        extent=[image_extents[0, 0], image_extents[0, 1], image_extents[1, 1], image_extents[1, 0]],
        alpha=alpha_image,
    )
    handles = []
    for label, color in category_colors.items():
        if mpl.colors.to_rgba(color)[3] == 0:
            continue
        selected = labels.astype(str) == label
        selected &= (
            (coordinates[:, 0] >= extents[0, 0] - bin_size)
            & (coordinates[:, 0] <= extents[0, 1] + bin_size)
            & (coordinates[:, 1] >= extents[1, 0] - bin_size)
            & (coordinates[:, 1] <= extents[1, 1] + bin_size)
        )
        if not selected.any():
            continue
        collection = RectangleCollection(
            widths=np.full(selected.sum(), float(bin_size) * 1.01),
            heights=np.full(selected.sum(), float(bin_size) * 1.01),
            angles=np.full(selected.sum(), float(rotation)),
            facecolors=color,
            edgecolors="none",
            units="xy",
            offsets=coordinates[selected],
            transOffset=ax.transData,
            alpha=alpha_bins,
            rasterized=True,
        )
        ax.add_collection(collection)
        handles.append(mpl.patches.Patch(facecolor=color, alpha=alpha_bins, label=label))
    if handles:
        ax.legend(handles=handles, frameon=False, loc="upper right")
    _format_spatial_axis(ax, extents, title)
    return fig


def plot_registered_transcript_categories(
    image,
    transcript_coordinates,
    transcript_categories,
    *,
    category_colors: Mapping[str, str],
    image_origin_um: Sequence[float],
    pixel_size_um: Sequence[float],
    extents=None,
    point_sizes: float | Mapping[str, float] = 5.0,
    title: str | None = None,
    alpha_image: float = 0.9,
    alpha_points: float = 0.8,
    figsize=(6.0, 6.0),
    ax=None,
):
    """Plot selected transcript categories on a registered microscopy image."""

    coordinates = _coordinates(transcript_coordinates)
    categories = np.asarray(transcript_categories, dtype=object).astype(str)
    if categories.shape != (len(coordinates),):
        raise ValueError("transcript_categories must contain one value per coordinate")
    if not category_colors:
        raise ValueError("category_colors must contain at least one category")
    colors = {str(category): color for category, color in category_colors.items()}
    for color in colors.values():
        mpl.colors.to_rgba(color)
    if isinstance(point_sizes, Mapping):
        sizes = {str(category): float(size) for category, size in point_sizes.items()}
        if set(colors).difference(sizes):
            raise ValueError("point_sizes are missing selected categories")
    else:
        sizes = {category: float(point_sizes) for category in colors}
    if any(not np.isfinite(size) or size <= 0 for size in sizes.values()):
        raise ValueError("point sizes must be positive and finite")

    image = np.asarray(image)
    if image.ndim == 3 and image.shape[0] in {1, 2, 3, 4}:
        image = np.moveaxis(image, 0, -1)
    if image.ndim not in {2, 3} or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image must have non-empty y, x dimensions")
    origin = np.asarray(image_origin_um, dtype=np.float64)
    pixel_size = np.asarray(pixel_size_um, dtype=np.float64)
    if origin.shape != (2,) or pixel_size.shape != (2,) or np.any(pixel_size <= 0):
        raise ValueError("image origin and pixel size must contain valid x, y values")
    image_extents = np.asarray(
        [
            [origin[0], origin[0] + image.shape[1] * pixel_size[0]],
            [origin[1], origin[1] + image.shape[0] * pixel_size[1]],
        ]
    )
    extents = _extents(image_extents if extents is None else extents, coordinates)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    else:
        fig = ax.figure
    finite = image[np.isfinite(image)]
    if image.ndim == 2 and len(finite):
        low, high = np.quantile(finite, [0.01, 0.995])
        high = high if high > low else low + 1.0
        ax.imshow(
            image,
            cmap="gray",
            vmin=low,
            vmax=high,
            extent=[
                image_extents[0, 0],
                image_extents[0, 1],
                image_extents[1, 1],
                image_extents[1, 0],
            ],
            alpha=alpha_image,
        )
    else:
        ax.imshow(
            image,
            extent=[
                image_extents[0, 0],
                image_extents[0, 1],
                image_extents[1, 1],
                image_extents[1, 0],
            ],
            alpha=alpha_image,
        )
    for category, color in colors.items():
        selected = categories == category
        selected &= (
            (coordinates[:, 0] >= extents[0, 0])
            & (coordinates[:, 0] <= extents[0, 1])
            & (coordinates[:, 1] >= extents[1, 0])
            & (coordinates[:, 1] <= extents[1, 1])
        )
        if selected.any():
            ax.scatter(
                coordinates[selected, 0],
                coordinates[selected, 1],
                s=sizes[category],
                color=color,
                label=category,
                linewidths=0,
                alpha=alpha_points,
                rasterized=True,
            )
    if ax.collections:
        ax.legend(frameon=False, loc="upper right", markerscale=1.6)
    _format_spatial_axis(ax, extents, title)
    return fig


def plot_exclusion_support(
    coordinates,
    allowed_mask,
    *,
    bin_size: float,
    title: str = "Allowed and excluded regions",
    extents=None,
):
    """Plot a binary support mask using physical square bins."""

    coordinates = _coordinates(coordinates)
    allowed = np.asarray(allowed_mask)
    if allowed.dtype.kind != "b" or allowed.shape != (len(coordinates),):
        raise ValueError("allowed_mask must be Boolean with one value per coordinate")
    values = allowed.astype(np.int8)
    cmap = mpl.colors.ListedColormap(["#d8d8d8", "#d55e00"])
    fig = plot_spatial_values(
        coordinates,
        values,
        title=title,
        bin_size=bin_size,
        extents=extents,
        cmap=cmap,
        vmax_quantile=1.0,
    )
    return fig


def plot_mosaic_splits(
    coordinates,
    split_labels,
    *,
    included_mask=None,
    support_mask=None,
    split_colors: Mapping[str, str] | None = None,
):
    """Plot repeating mosaic assignments and optional biological support."""

    coordinates = _coordinates(coordinates)
    labels = np.asarray(split_labels, dtype=object)
    if labels.shape != (len(coordinates),):
        raise ValueError("split_labels must contain one value per coordinate")
    included = (
        np.ones(len(coordinates), dtype=bool)
        if included_mask is None
        else np.asarray(included_mask, dtype=bool)
    )
    if included.shape != (len(coordinates),):
        raise ValueError("included_mask must contain one value per coordinate")
    ordered_labels = tuple(dict.fromkeys(str(value) for value in labels))
    colors = dict(split_colors or {"train": "#4477aa", "validation": "#ee6677", "test": "#228833"})
    fig, axes = plt.subplots(
        1,
        2 if support_mask is not None else 1,
        figsize=(12 if support_mask is not None else 6, 5.5),
        constrained_layout=True,
        squeeze=False,
    )
    split_ax = axes[0, 0]
    for index, label in enumerate(ordered_labels):
        mask = included & (labels.astype(str) == label)
        split_ax.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=4,
            color=colors.get(label, mpl.colormaps["tab10"](index)),
            label=label,
            linewidths=0,
            rasterized=True,
        )
    split_ax.legend(frameon=False)
    _format_spatial_axis(split_ax, _extents(None, coordinates), "Mosaic splits")

    if support_mask is not None:
        support = np.asarray(support_mask, dtype=bool)
        if support.shape != (len(coordinates),):
            raise ValueError("support_mask must contain one value per coordinate")
        support_ax = axes[0, 1]
        support_ax.scatter(
            coordinates[included, 0],
            coordinates[included, 1],
            s=4,
            color="#d8d8d8",
            linewidths=0,
            rasterized=True,
        )
        support_ax.scatter(
            coordinates[included & support, 0],
            coordinates[included & support, 1],
            s=5,
            color="#d55e00",
            linewidths=0,
            rasterized=True,
        )
        _format_spatial_axis(
            support_ax,
            _extents(None, coordinates),
            "Biological support retained",
        )
    return fig


def _draw_spatial_values(
    ax,
    coordinates,
    values,
    *,
    bin_size,
    extents,
    cmap,
    vmax_quantile,
    rotation,
    remove_zeros,
    alpha=1.0,
):
    inside = (
        (coordinates[:, 0] >= extents[0, 0] - bin_size)
        & (coordinates[:, 0] <= extents[0, 1] + bin_size)
        & (coordinates[:, 1] >= extents[1, 0] - bin_size)
        & (coordinates[:, 1] <= extents[1, 1] + bin_size)
        & np.isfinite(values)
    )
    if remove_zeros:
        inside &= values > 0
    selected_values = values[inside]
    if not len(selected_values):
        return None
    if not 0 < vmax_quantile <= 1:
        raise ValueError("vmax_quantile must be in (0, 1]")
    positive = selected_values[selected_values > 0]
    vmax = float(np.quantile(positive if len(positive) else selected_values, vmax_quantile))
    vmax = max(vmax, np.finfo(float).eps)
    norm = mpl.colors.Normalize(vmin=0, vmax=vmax, clip=True)
    cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    facecolors = cmap(norm(selected_values))
    collection = RectangleCollection(
        widths=np.full(inside.sum(), float(bin_size) * 1.01),
        heights=np.full(inside.sum(), float(bin_size) * 1.01),
        angles=np.full(inside.sum(), float(rotation)),
        facecolors=facecolors,
        edgecolors="none",
        units="xy",
        offsets=coordinates[inside],
        transOffset=ax.transData,
        alpha=alpha,
        rasterized=True,
    )
    ax.add_collection(collection)
    return mpl.cm.ScalarMappable(norm=norm, cmap=cmap)


def _read_tiff_region(path, pixel_extents, *, microns_per_pixel, max_pixels=1800):
    import tiffslide

    pixel_extents = np.asarray(pixel_extents, dtype=np.float64)
    slide = tiffslide.TiffSlide(path)
    width, height = slide.dimensions
    clipped = pixel_extents.copy()
    clipped[0] = np.clip(clipped[0], 0, width)
    clipped[1] = np.clip(clipped[1], 0, height)
    span = np.diff(clipped, axis=1).ravel()
    if np.any(span <= 0):
        raise ValueError("Requested image region is outside the slide")
    downsample = max(1.0, float(span.max() / max_pixels))
    level = slide.get_best_level_for_downsample(downsample)
    level_downsample = float(slide.level_downsamples[level])
    size = tuple(np.maximum(1, np.ceil(span / level_downsample).astype(int)))
    image = slide.read_region(
        location=tuple(np.floor(clipped[:, 0]).astype(int)),
        level=level,
        size=size,
        as_array=True,
    )
    image_extents = clipped * microns_per_pixel
    return image, image_extents


def _row_sums(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
    return np.asarray(matrix, dtype=np.float64).sum(axis=1)


def _coordinates(values) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 2 or not len(result):
        raise ValueError("coordinates must have shape [n, 2]")
    if not np.isfinite(result).all():
        raise ValueError("coordinates must be finite")
    return result


def _values(values, size: int) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (size,):
        raise ValueError("values must contain one scalar per coordinate")
    return result


def _extents(values, coordinates, padding=0.0) -> np.ndarray:
    if values is None:
        result = np.column_stack(
            (coordinates.min(axis=0) - padding, coordinates.max(axis=0) + padding)
        )
    else:
        result = np.asarray(values, dtype=np.float64)
    if (
        result.shape != (2, 2)
        or not np.isfinite(result).all()
        or np.any(result[:, 1] <= result[:, 0])
    ):
        raise ValueError("extents must have shape [2, 2] with increasing finite bounds")
    return result


def _format_spatial_axis(ax, extents, title) -> None:
    ax.set_xlim(*extents[0])
    ax.set_ylim(*extents[1][::-1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    if title:
        ax.set_title(title)


__all__ = [
    "compute_gene_module_scores",
    "plot_exclusion_support",
    "plot_module_grid",
    "plot_mosaic_splits",
    "plot_registered_spatial_categories",
    "plot_registered_spatial_values",
    "plot_registered_transcript_categories",
    "plot_spatial_values",
    "select_zoom_extent",
]
