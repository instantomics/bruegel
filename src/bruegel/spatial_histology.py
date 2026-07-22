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


__all__ = ["HNEVeinRegions", "detect_hne_vein_regions", "segment_hne_lumen_pixels"]
