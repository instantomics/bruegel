from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import rankdata


@dataclass(frozen=True)
class HNEVeinRegions:
    """H&E-derived vein regions and their local zonation classification."""

    observations: pd.DataFrame
    components: pd.DataFrame
    analysis_microns_per_pixel: float
    parameters: dict[str, float | int]
    analysis_lumen_mask: np.ndarray
    analysis_downsample: float


def segment_hne_lumen_pixels(
    image: str | Path | np.ndarray,
    *,
    microns_per_pixel: float,
    analysis_microns_per_pixel: float = 4.0,
    white_brightness_min: float = 0.68,
    white_saturation_max: float = 0.22,
    red_intensity_min: float = 0.42,
    red_over_blue_min: float = 0.035,
    red_over_green_min: float = 0.12,
) -> tuple[np.ndarray, float]:
    """Segment lumen-like H&E pixels at a bounded analysis resolution."""
    white_pixels, red_pixels, downsample = _segment_hne_pixels(
        image,
        microns_per_pixel=microns_per_pixel,
        analysis_microns_per_pixel=analysis_microns_per_pixel,
        white_brightness_min=white_brightness_min,
        white_saturation_max=white_saturation_max,
        red_intensity_min=red_intensity_min,
        red_over_blue_min=red_over_blue_min,
        red_over_green_min=red_over_green_min,
    )
    return white_pixels | red_pixels, downsample


def _segment_hne_pixels(
    image: str | Path | np.ndarray,
    *,
    microns_per_pixel: float,
    analysis_microns_per_pixel: float,
    white_brightness_min: float,
    white_saturation_max: float,
    red_intensity_min: float,
    red_over_blue_min: float,
    red_over_green_min: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    if microns_per_pixel <= 0 or analysis_microns_per_pixel <= 0:
        raise ValueError("microns-per-pixel values must be positive")
    rgb, downsample = _read_analysis_image(
        image,
        microns_per_pixel=microns_per_pixel,
        target_microns_per_pixel=analysis_microns_per_pixel,
    )
    actual_mpp = microns_per_pixel * downsample
    sigma = max(0.5, 2.0 / actual_mpp)
    smooth = np.stack(
        [ndimage.gaussian_filter(rgb[..., channel], sigma=sigma) for channel in range(3)],
        axis=-1,
    )
    brightness = smooth.mean(axis=2)
    saturation = smooth.max(axis=2) - smooth.min(axis=2)
    white_pixels = (brightness >= white_brightness_min) & (saturation <= white_saturation_max)
    red_pixels = (
        (smooth[..., 0] >= red_intensity_min)
        & (smooth[..., 0] - smooth[..., 2] >= red_over_blue_min)
        & (smooth[..., 0] - smooth[..., 1] >= red_over_green_min)
    )
    return white_pixels, red_pixels, float(downsample)


def detect_hne_vein_regions(
    image: str | Path | np.ndarray,
    registered_pixel_coordinates,
    grid_indices,
    portal_scores,
    central_scores,
    *,
    microns_per_pixel: float,
    bin_size_um: float,
    eligible_mask=None,
    analysis_microns_per_pixel: float = 4.0,
    white_brightness_min: float = 0.68,
    white_saturation_max: float = 0.22,
    red_intensity_min: float = 0.42,
    red_over_blue_min: float = 0.035,
    red_over_green_min: float = 0.12,
    white_fraction_min: float = 0.20,
    red_fraction_min: float = 0.30,
    min_component_bins: int = 2,
    inclusion_radius_um: float = 96.0,
    zonation_inner_radius_um: float = 32.0,
    zonation_outer_radius_um: float = 192.0,
) -> HNEVeinRegions:
    """Detect large white or erythrocyte-filled veins and classify their zonation.

    The detector samples white and eosin-red pixel fractions over each spatial bin,
    retains connected components on the supplied regular grid, and classifies each
    component from portal versus central expression in a surrounding annulus.
    Thresholds are explicit because staining and scanning vary between experiments.
    """

    if microns_per_pixel <= 0 or bin_size_um <= 0:
        raise ValueError("microns_per_pixel and bin_size_um must be positive")
    if analysis_microns_per_pixel <= 0:
        raise ValueError("analysis_microns_per_pixel must be positive")
    if min_component_bins < 1:
        raise ValueError("min_component_bins must be at least one")
    if not 0 <= white_fraction_min <= 1 or not 0 <= red_fraction_min <= 1:
        raise ValueError("pixel-fraction thresholds must be in [0, 1]")
    if not 0 <= white_saturation_max <= 1:
        raise ValueError("white_saturation_max must be in [0, 1]")
    if not 0 <= zonation_inner_radius_um < zonation_outer_radius_um:
        raise ValueError("zonation radii must be increasing and non-negative")
    if inclusion_radius_um < 0:
        raise ValueError("inclusion_radius_um must be non-negative")

    pixel_coordinates = _coordinates(registered_pixel_coordinates, "registered_pixel_coordinates")
    grid = np.asarray(grid_indices)
    if grid.shape != pixel_coordinates.shape or grid.dtype.kind not in "iu":
        raise ValueError("grid_indices must be an integer array with shape [n, 2]")
    if len(np.unique(grid, axis=0)) != len(grid):
        raise ValueError("grid_indices must be unique")
    portal = _values(portal_scores, len(grid), "portal_scores")
    central = _values(central_scores, len(grid), "central_scores")
    eligible = (
        np.ones(len(grid), dtype=bool)
        if eligible_mask is None
        else np.asarray(eligible_mask)
    )
    if eligible.dtype.kind != "b" or eligible.shape != (len(grid),):
        raise ValueError("eligible_mask must be Boolean with one value per coordinate")

    white_pixels, red_pixels, downsample = _segment_hne_pixels(
        image,
        microns_per_pixel=microns_per_pixel,
        analysis_microns_per_pixel=analysis_microns_per_pixel,
        white_brightness_min=white_brightness_min,
        white_saturation_max=white_saturation_max,
        red_intensity_min=red_intensity_min,
        red_over_blue_min=red_over_blue_min,
        red_over_green_min=red_over_green_min,
    )
    lumen_pixels = white_pixels | red_pixels
    analysis_mpp = microns_per_pixel * downsample
    sampled_coordinates = np.rint(pixel_coordinates / downsample).astype(np.int64)
    sampled_coordinates[:, 0] = np.clip(
        sampled_coordinates[:, 0], 0, lumen_pixels.shape[1] - 1
    )
    sampled_coordinates[:, 1] = np.clip(
        sampled_coordinates[:, 1], 0, lumen_pixels.shape[0] - 1
    )
    patch_size = max(1, int(round(bin_size_um / analysis_mpp)))
    if patch_size % 2 == 0:
        patch_size += 1
    x = sampled_coordinates[:, 0]
    y = sampled_coordinates[:, 1]
    white_fraction = ndimage.uniform_filter(
        white_pixels.astype(np.float32), size=patch_size, mode="nearest"
    )[y, x]
    red_fraction = ndimage.uniform_filter(
        red_pixels.astype(np.float32), size=patch_size, mode="nearest"
    )[y, x]
    candidates = eligible & (
        (white_fraction >= white_fraction_min) | (red_fraction >= red_fraction_min)
    )

    grid_offset = grid.min(axis=0)
    shifted = grid - grid_offset
    shape = tuple((shifted.max(axis=0) + 1).astype(int))
    occupied_grid = np.zeros(shape, dtype=bool)
    occupied_grid[shifted[:, 0], shifted[:, 1]] = True
    candidate_grid = np.zeros(shape, dtype=bool)
    candidate_grid[shifted[candidates, 0], shifted[candidates, 1]] = True
    raw_labels, _ = ndimage.label(candidate_grid, structure=np.ones((3, 3), dtype=bool))
    raw_sizes = np.bincount(raw_labels.ravel())
    retained = np.flatnonzero(raw_sizes >= min_component_bins)
    retained = retained[retained != 0]
    if not len(retained):
        raise ValueError("No H&E vein components passed the requested thresholds")
    core_grid = np.isin(raw_labels, retained)
    labels, component_count = ndimage.label(core_grid, structure=np.ones((3, 3), dtype=bool))

    core = core_grid[shifted[:, 0], shifted[:, 1]]
    component_id = labels[shifted[:, 0], shifted[:, 1]]
    portal_rank = rankdata(portal, method="average") / len(portal)
    central_rank = rankdata(central, method="average") / len(central)
    zonation_contrast = portal_rank - central_rank

    component_rows = []
    component_types = np.full(component_count + 1, "none", dtype=object)
    physical_coordinates = pixel_coordinates * microns_per_pixel
    for identifier in range(1, component_count + 1):
        component_grid = labels == identifier
        distance_um = ndimage.distance_transform_edt(~component_grid) * bin_size_um
        annulus_grid = (
            occupied_grid
            & ~core_grid
            & (distance_um >= zonation_inner_radius_um)
            & (distance_um <= zonation_outer_radius_um)
        )
        annulus = annulus_grid[shifted[:, 0], shifted[:, 1]]
        if not annulus.any():
            raise ValueError(f"Vein component {identifier} has no occupied zonation annulus")
        local_contrast = float(np.mean(zonation_contrast[annulus]))
        vein_type = "portal" if local_contrast >= 0 else "central"
        component_types[identifier] = vein_type
        member = component_id == identifier
        component_rows.append(
            {
                "vein_id": identifier,
                "vein_type": vein_type,
                "n_core_bins": int(member.sum()),
                "centroid_x_um": float(physical_coordinates[member, 0].mean()),
                "centroid_y_um": float(physical_coordinates[member, 1].mean()),
                "mean_white_fraction": float(white_fraction[member].mean()),
                "mean_red_fraction": float(red_fraction[member].mean()),
                "annulus_bin_count": int(annulus.sum()),
                "portal_score": float(portal[annulus].mean()),
                "central_score": float(central[annulus].mean()),
                "portal_central_rank_contrast": local_contrast,
            }
        )

    distance_bins, nearest = ndimage.distance_transform_edt(~core_grid, return_indices=True)
    nearest_component_grid = labels[tuple(nearest)]
    vascular_grid = occupied_grid & (distance_bins * bin_size_um <= inclusion_radius_um)
    nearest_component = nearest_component_grid[shifted[:, 0], shifted[:, 1]]
    vascular_allowed = vascular_grid[shifted[:, 0], shifted[:, 1]]
    nearest_type = component_types[nearest_component]
    nearest_type[~vascular_allowed] = "none"

    observations = pd.DataFrame(
        {
            "hne_white_fraction": white_fraction,
            "hne_red_fraction": red_fraction,
            "vein_core": core,
            "vein_id": np.where(core, component_id, 0),
            "nearest_vein_id": np.where(vascular_allowed, nearest_component, 0),
            "nearest_vein_type": nearest_type,
            "vascular_allowed": vascular_allowed,
            "portal_vein_allowed": vascular_allowed & (nearest_type == "portal"),
            "central_vein_allowed": vascular_allowed & (nearest_type == "central"),
        }
    )
    components = pd.DataFrame(component_rows).set_index("vein_id", drop=False)
    parameters: dict[str, float | int] = {
        "white_brightness_min": white_brightness_min,
        "white_saturation_max": white_saturation_max,
        "red_intensity_min": red_intensity_min,
        "red_over_blue_min": red_over_blue_min,
        "red_over_green_min": red_over_green_min,
        "white_fraction_min": white_fraction_min,
        "red_fraction_min": red_fraction_min,
        "min_component_bins": min_component_bins,
        "inclusion_radius_um": inclusion_radius_um,
        "zonation_inner_radius_um": zonation_inner_radius_um,
        "zonation_outer_radius_um": zonation_outer_radius_um,
    }
    return HNEVeinRegions(
        observations,
        components,
        analysis_mpp,
        parameters,
        lumen_pixels,
        downsample,
    )


def _read_analysis_image(image, *, microns_per_pixel, target_microns_per_pixel):
    if isinstance(image, np.ndarray):
        return _normalize_rgb(image), 1.0

    import tiffslide

    slide = tiffslide.TiffSlide(image)
    target_downsample = target_microns_per_pixel / microns_per_pixel
    level = slide.get_best_level_for_downsample(target_downsample)
    width, height = slide.level_dimensions[level]
    rgb = slide.read_region((0, 0), level, (width, height), as_array=True)
    return _normalize_rgb(rgb), float(slide.level_downsamples[level])


def _normalize_rgb(image):
    result = np.asarray(image)
    if result.ndim != 3 or result.shape[2] < 3:
        raise ValueError("image must be an RGB array")
    result = result[..., :3]
    if np.issubdtype(result.dtype, np.integer):
        result = result.astype(np.float32) / np.iinfo(result.dtype).max
    else:
        result = result.astype(np.float32)
        if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
            raise ValueError("floating-point RGB images must contain finite values in [0, 1]")
    return result


def _coordinates(values, name):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 2 or not len(result):
        raise ValueError(f"{name} must have shape [n, 2]")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def _values(values, size, name):
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain one finite value per coordinate")
    return result


def detect_nuclear_clusters(
    image: np.ndarray,
    *,
    microns_per_pixel: float,
    radius_um: tuple[float, float] = (30.0, 60.0),
    radius_step_um: float = 5.0,
    analysis_microns_per_pixel: float = 2.0,
    density_sigma_um: float = 6.0,
    background_sigma_um: float = 150.0,
    min_contrast: float = 1.25,
    tissue_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Find compact patches of densely packed nuclei in a nuclear-stain image.

    Nuclear density is the smoothed stain intensity relative to its broad
    surroundings, which removes tile seams and tissue-wide gradients. Patches
    are scale-normalized Laplacian-of-Gaussian maxima within the radius range.
    A patch is kept when its core is at least `min_contrast` times denser than
    the ring around it. Kidney glomeruli and lymphoid aggregates have this
    appearance in DAPI. Coordinates are micrometres from the image origin.
    """

    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("image must be a single-channel 2D array")
    if microns_per_pixel <= 0 or analysis_microns_per_pixel < microns_per_pixel:
        raise ValueError("analysis resolution must be no finer than the image resolution")
    low, high = radius_um
    if not 0 < low <= high:
        raise ValueError("radius_um must be an increasing positive range")
    scale = microns_per_pixel / analysis_microns_per_pixel
    reduced = ndimage.zoom(ndimage.uniform_filter(image, max(1, round(1 / scale))), scale, order=1)
    pixel = microns_per_pixel / scale
    density = ndimage.gaussian_filter(reduced, density_sigma_um / pixel)
    background = ndimage.gaussian_filter(reduced, background_sigma_um / pixel)
    relative = density / np.maximum(background, np.finfo(np.float32).eps)
    if tissue_mask is not None:
        tissue = np.asarray(tissue_mask, dtype=bool)
        if tissue.shape != image.shape:
            raise ValueError("tissue_mask must match the image shape")
        tissue = (
            ndimage.zoom(tissue.astype(np.float32), np.divide(reduced.shape, tissue.shape), order=0)
            > 0.5
        )
        tissue = np.pad(
            tissue,
            [(0, max(0, n - m)) for n, m in zip(reduced.shape, tissue.shape, strict=True)],
        )[: reduced.shape[0], : reduced.shape[1]]
        relative = np.where(tissue, relative, 0.0)
    else:
        tissue = np.ones_like(relative, dtype=bool)

    radii = np.arange(low, high + radius_step_um / 2, radius_step_um)
    responses = np.stack(
        [
            -((radius / np.sqrt(2) / pixel) ** 2)
            * ndimage.gaussian_laplace(relative, radius / np.sqrt(2) / pixel)
            for radius in radii
        ]
    )
    best = responses.max(axis=0)
    best_radius = radii[responses.argmax(axis=0)]
    window = max(3, int(2 * low / pixel) | 1)
    peaks = (best == ndimage.maximum_filter(best, size=window)) & (best > 0) & tissue
    rows, cols = np.nonzero(peaks)
    order = np.argsort(-best[rows, cols])
    rows, cols = rows[order], cols[order]

    yy, xx = np.indices(relative.shape)
    kept = []
    for row, col in zip(rows, cols, strict=True):
        radius = float(best_radius[row, col])
        if any(
            np.hypot((row - r) * pixel, (col - c) * pixel) < 0.8 * (radius + rr)
            for r, c, rr, _ in kept
        ):
            continue
        r0, r1 = max(0, int(row - 2 * radius / pixel)), int(row + 2 * radius / pixel) + 1
        c0, c1 = max(0, int(col - 2 * radius / pixel)), int(col + 2 * radius / pixel) + 1
        distance = np.hypot((yy[r0:r1, c0:c1] - row) * pixel, (xx[r0:r1, c0:c1] - col) * pixel)
        window_values = relative[r0:r1, c0:c1]
        window_tissue = tissue[r0:r1, c0:c1]
        core = window_values[(distance <= 0.8 * radius) & window_tissue]
        ring = window_values[
            (distance >= 1.2 * radius) & (distance <= 1.8 * radius) & window_tissue
        ]
        if not len(core) or not len(ring):
            continue
        contrast = float(core.mean() / max(ring.mean(), np.finfo(np.float32).eps))
        if contrast >= min_contrast:
            kept.append((row, col, radius, contrast))
    return pd.DataFrame(
        {
            "x_um": [(col + 0.5) * pixel for _, col, _, _ in kept],
            "y_um": [(row + 0.5) * pixel for row, _, _, _ in kept],
            "radius_um": [radius for _, _, radius, _ in kept],
            "contrast": [contrast for _, _, _, contrast in kept],
        }
    )


def distance_to_clusters(coordinates, clusters: pd.DataFrame) -> np.ndarray:
    """Signed distance in micrometres from each coordinate to the nearest cluster edge (negative inside)."""

    coordinates = _coordinates(coordinates, "coordinates")
    if not len(clusters):
        return np.full(len(coordinates), np.inf)
    from scipy.spatial import cKDTree

    centres = clusters[["x_um", "y_um"]].to_numpy(dtype=np.float64)
    radii = clusters["radius_um"].to_numpy(dtype=np.float64)
    neighbours = min(len(centres), 8)
    distances, indices = cKDTree(centres).query(coordinates, k=neighbours)
    distances = distances.reshape(len(coordinates), neighbours)
    indices = indices.reshape(len(coordinates), neighbours)
    return (distances - radii[indices]).min(axis=1)


def stain_texture_features(
    image: np.ndarray,
    *,
    microns_per_pixel: float,
    grid_shape: tuple[int, int],
    bin_um: float,
    scales_um: tuple[float, ...] = (3.0, 6.0, 12.0, 24.0, 48.0),
    blob_radii_um: tuple[float, ...] = (20.0, 30.0, 40.0, 50.0),
    background_sigma_um: float = 150.0,
) -> pd.DataFrame:
    """Multi-scale nuclear-stain texture sampled at the centres of a square bin grid.

    The image and grid share the coordinate origin. Features are relative stain
    intensity, stained coverage (pixels above half the broad local level),
    local intensity variation and blob responses of both, so a classifier can
    learn tissue structures such as glomeruli from the stain alone. Rows follow
    the grid in row-major order.
    """

    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("image must be a single-channel 2D array")
    if microns_per_pixel <= 0 or bin_um <= 0:
        raise ValueError("pixel and bin sizes must be positive")
    background = ndimage.gaussian_filter(image, background_sigma_um / microns_per_pixel)
    relative = image / np.maximum(background, np.finfo(np.float32).eps)
    stained = (image > 0.5 * background).astype(np.float32)
    features: dict[str, np.ndarray] = {}
    for scale in scales_um:
        sigma = scale / microns_per_pixel
        features[f"intensity_{scale:g}um"] = ndimage.gaussian_filter(relative, sigma)
        features[f"coverage_{scale:g}um"] = ndimage.gaussian_filter(stained, sigma)
    for scale in scales_um[1:3]:
        sigma = scale / microns_per_pixel
        mean = ndimage.gaussian_filter(relative, sigma)
        features[f"variation_{scale:g}um"] = np.sqrt(
            np.maximum(ndimage.gaussian_filter(relative**2, sigma) - mean**2, 0)
        )
    for radius in blob_radii_um:
        sigma = radius / np.sqrt(2) / microns_per_pixel
        features[f"intensity_blob_{radius:g}um"] = -(sigma**2) * ndimage.gaussian_laplace(
            relative, sigma
        )
        features[f"coverage_blob_{radius:g}um"] = -(sigma**2) * ndimage.gaussian_laplace(
            stained, sigma
        )
    rows = np.minimum(
        ((np.arange(grid_shape[0]) + 0.5) * bin_um / microns_per_pixel).astype(int),
        image.shape[0] - 1,
    )
    cols = np.minimum(
        ((np.arange(grid_shape[1]) + 0.5) * bin_um / microns_per_pixel).astype(int),
        image.shape[1] - 1,
    )
    return pd.DataFrame(
        {name: values[np.ix_(rows, cols)].ravel() for name, values in features.items()}
    )


__all__ = [
    "HNEVeinRegions",
    "detect_hne_vein_regions",
    "detect_nuclear_clusters",
    "distance_to_clusters",
    "segment_hne_lumen_pixels",
    "stain_texture_features",
]
