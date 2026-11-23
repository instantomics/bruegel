"""Build annotation displays for small imaging-transcriptomics fields.

Sources prepare raw crops of stains and transcripts; these helpers turn them into
what an annotator sees in Bruegel: contrast-stretched display pyramids, transcript
depth slices shown with their nearest DAPI plane, a smoothed transcript density,
stain composites that make cell boundaries easier to see, read-only nucleus
proposal outlines, and the ``bruegel.toml`` manifest. Display aids are never truth.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numcodecs import Blosc
from scipy import ndimage as ndi

from ._zarr import create_array, open_group_v2

CHUNK = 512
MIN_LEVEL_SIZE = 256
COMPRESSOR = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
# Planes holding fewer transcripts than this lie outside the section and are only haze.
MIN_PLANE_TRANSCRIPT_FRACTION = 0.01
# Transcript z is continuous, so depth steps through thin transcript slices; DAPI shows its nearest plane.
SLICE_UM = 1.0
MIN_SLICE_TRANSCRIPT_FRACTION = 0.005
# Stain composites written by `boundary_aids`: (raster id, label, RGB?)
BOUNDARY_AIDS = (
    ("cytoplasm_blocks", "Aid: cytoplasm blocks (18S x autofluorescence; dark seams = borders)", False),
    ("boundary_edges", "Aid: boundary edges (membrane ridges + cytoplasm seams; cyan nuclei)", True),
    ("membrane_cytoplasm", "Aid: membrane (pink) + cytoplasm (green) + DAPI (blue)", True),
)


def contrast(values: np.ndarray, sample: np.ndarray | None = None) -> np.ndarray:
    """Stretch the 1-99.5% quantiles of the positive signal to uint8."""
    sample = values if sample is None else sample
    positive = sample[sample > 0]
    if not positive.size:
        raise ValueError("display image has no positive signal")
    low, high = np.quantile(positive, [0.01, 0.995])
    high = max(float(high), float(low) + 1.0)
    return np.round(255 * np.clip((values.astype(np.float32) - low) / (high - low), 0, 1)).astype(np.uint8)


def write_pyramid(path: Path, pixels: np.ndarray, name: str, *, depth: bool = False) -> None:
    """uint8 pyramid in display-pixel units; leading axes are (c) or (c, z)."""
    height, width = pixels.shape[-2:]
    levels = 1
    while max(height, width) / 2**levels >= MIN_LEVEL_SIZE:
        levels += 1
    multiple = 2 ** (levels - 1)
    padded = np.zeros(pixels.shape[:-2] + (-(-height // multiple) * multiple, -(-width // multiple) * multiple), np.uint8)
    padded[..., :height, :width] = pixels
    root = open_group_v2(str(path))
    lead = pixels.ndim - 2
    datasets = []
    level_pixels = padded
    for level in range(levels):
        create_array(root,
            str(level),
            data=level_pixels,
            chunks=(1,) * lead + (min(CHUNK, level_pixels.shape[-2]), min(CHUNK, level_pixels.shape[-1])),
            compressor=COMPRESSOR,
        )
        datasets.append(
            {
                "path": str(level),
                "coordinateTransformations": [{"type": "scale", "scale": [1.0] * lead + [float(2**level)] * 2}],
            }
        )
        if level == levels - 1:
            break
        shape = level_pixels.shape
        level_pixels = (
            level_pixels.reshape(shape[:-2] + (shape[-2] // 2, 2, shape[-1] // 2, 2)).astype(np.uint16).sum(axis=(-3, -1)) + 2
        ) // 4
        level_pixels = level_pixels.astype(np.uint8)
    axes = [{"name": "c", "type": "channel"}] * (lead - depth) + [{"name": "z", "type": "space", "unit": "plane"}] * depth
    root.attrs["multiscales"] = [
        {"version": "0.4", "name": name, "axes": axes + [{"name": "y", "type": "space"}, {"name": "x", "type": "space"}], "datasets": datasets}
    ]
    root.attrs["bruegel"] = {"original_shape_yx": [height, width], "display_range": [0.0, 255.0]} | (
        {"depth_unit": "plane"} if depth else {}
    )


def resample_rgb(level: Any, image_to_grid: np.ndarray, window: tuple[int, int, int, int]) -> np.ndarray:
    """Bilinearly resample an RGB image onto pixels [x0, x1) x [y0, y1) of a target grid.

    `level` is a lazily sliceable (y, x, rgb) array, such as one level of a registered
    H&E, and `image_to_grid` the 3x3 affine from its pixels to target-grid pixels.
    Pixels outside the image are white. Returns uint8 (rgb, y, x).
    """
    x0, y0, x1, y1 = window
    inverse = np.linalg.inv(np.asarray(image_to_grid, dtype=np.float64))
    cols, rows = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
    he_x = inverse[0, 0] * cols + inverse[0, 1] * rows + inverse[0, 2]
    he_y = inverse[1, 0] * cols + inverse[1, 1] * rows + inverse[1, 2]
    height, width = level.shape[:2]
    left, top = max(int(np.floor(he_x.min())) - 1, 0), max(int(np.floor(he_y.min())) - 1, 0)
    right, bottom = min(int(np.ceil(he_x.max())) + 2, width), min(int(np.ceil(he_y.max())) + 2, height)
    if left >= right or top >= bottom:
        raise ValueError("window lies outside the image")
    patch = np.asarray(level[top:bottom, left:right], dtype=np.float32)
    u, v = he_x - left, he_y - top
    u0 = np.clip(np.floor(u).astype(np.int64), 0, patch.shape[1] - 2)
    v0 = np.clip(np.floor(v).astype(np.int64), 0, patch.shape[0] - 2)
    du, dv = np.clip(u - u0, 0, 1)[..., None], np.clip(v - v0, 0, 1)[..., None]
    rgb = (
        patch[v0, u0] * (1 - du) * (1 - dv)
        + patch[v0, u0 + 1] * du * (1 - dv)
        + patch[v0 + 1, u0] * (1 - du) * dv
        + patch[v0 + 1, u0 + 1] * du * dv
    )
    outside = (he_x < 0) | (he_y < 0) | (he_x > width - 1) | (he_y > height - 1)
    rgb[outside] = 255
    return np.moveaxis(np.round(rgb).astype(np.uint8), -1, 0)


def depth_slices(z: np.ndarray, plane_um: np.ndarray, plane_sharpness: np.ndarray) -> dict[str, Any]:
    """Thin transcript slices through the section, each paired with its nearest DAPI plane.

    `z` holds transcript depths and `plane_um` the depths of the imaged DAPI planes in
    the same frame. Planes and slices that hold almost no transcripts lie outside the
    section and are dropped. The outer slice edges reach the extreme transcripts, so
    the full range always shows every molecule.
    """
    nearest = np.abs(z[:, None] - plane_um[None, :]).argmin(axis=1)
    occupied = np.bincount(nearest, minlength=len(plane_um)) / len(z) >= MIN_PLANE_TRANSCRIPT_FRACTION
    keep = np.flatnonzero(occupied)
    planes = np.arange(keep.min(), keep.max() + 1)
    kept_um = plane_um[planes]
    centres = np.arange(np.floor(z.min() / SLICE_UM), np.ceil(z.max() / SLICE_UM) + 1) * SLICE_UM
    share = np.bincount(np.abs(z[:, None] - centres[None, :]).argmin(axis=1), minlength=len(centres)) / len(z)
    occupied = np.flatnonzero(share >= MIN_SLICE_TRANSCRIPT_FRACTION)
    centres = centres[occupied.min() : occupied.max() + 1]
    nearest_plane = np.abs(centres[:, None] - kept_um[None, :]).argmin(axis=1)
    edges = [
        min(float(z.min()), centres[0] - SLICE_UM / 2),
        *(centres[:-1] + SLICE_UM / 2).tolist(),
        max(float(z.max()), centres[-1] + SLICE_UM / 2),
    ]
    sharpest = int(np.argmax(np.asarray(plane_sharpness)[planes]))
    return {
        "planes": planes,
        "nearest_plane": nearest_plane,
        "depth_planes_um": centres.tolist(),
        "dapi_plane_um_per_slice": kept_um[nearest_plane].tolist(),
        "transcript_edges_um": edges,
        # Start on the slice nearest the sharpest DAPI plane.
        "focus_plane": int(np.abs(centres - kept_um[sharpest]).argmin()),
    }


def transcript_density(x_pixel: np.ndarray, y_pixel: np.ndarray, shape_yx: tuple[int, int], sigma_pixels: float) -> np.ndarray:
    """Gaussian-smoothed count of transcripts per display pixel."""
    height, width = shape_yx
    density = np.zeros((height, width), np.float32)
    np.add.at(density, (np.clip(y_pixel.astype(int), 0, height - 1), np.clip(x_pixel.astype(int), 0, width - 1)), 1)
    return ndi.gaussian_filter(density, sigma_pixels)


def _norm(values: np.ndarray, low: float = 1, high: float = 99.7) -> np.ndarray:
    positive = values[values > 0]
    lo, hi = np.percentile(positive, [low, high])
    return np.clip((values - lo) / (hi - lo + 1e-9), 0, 1)


def boundary_aids(
    dapi: np.ndarray, membrane: np.ndarray, rna: np.ndarray, stromal: np.ndarray, pixel_um: float
) -> dict[str, np.ndarray]:
    """Stain composites that make cell boundaries easier to see, keyed as in `BOUNDARY_AIDS`.

    `rna` is a cytoplasmic stain such as 18S rRNA and `stromal` a channel whose
    autofluorescence also fills cell bodies; their product darkens the seams between
    cells. Requires scikit-image.
    """
    from skimage import exposure, filters

    nucleus = _norm(dapi, 5, 99.5)
    near_nucleus = ndi.binary_dilation(_norm(ndi.gaussian_filter(dapi, 1)) > 0.25, iterations=round(1.2 / pixel_um))
    tissue = _norm(ndi.gaussian_filter(rna, 8)) > 0.12
    cytoplasm = np.sqrt(_norm(ndi.gaussian_filter(rna, 0.8)) * _norm(ndi.gaussian_filter(stromal, 0.8)))
    cytoplasm = exposure.equalize_adapthist(cytoplasm, clip_limit=0.015, kernel_size=96)
    membrane_eq = exposure.equalize_adapthist(_norm(membrane), clip_limit=0.02, kernel_size=64)
    membrane_lines = _norm(filters.sato(membrane_eq, sigmas=[1.2, 2.0], black_ridges=False), 60, 99.6)
    seams = filters.sato(cytoplasm, sigmas=[1.5, 2.5, 3.5], black_ridges=True)
    seams[near_nucleus | ~tissue] = 0
    edges = np.maximum(membrane_lines, _norm(seams, 70, 99.6))
    base = 0.28 * cytoplasm
    edge_map = np.stack([base + edges, base + 0.75 * edges, base + 0.1 * edges], -1)
    edge_map = edge_map * (1 - 0.85 * nucleus[..., None]) + np.stack([0.05 * nucleus, 0.8 * nucleus, 0.95 * nucleus], -1)
    classic = np.stack(
        [0.9 * np.maximum(0.6 * membrane_eq, membrane_lines), 0.45 * cytoplasm + 0.3 * membrane_lines, 0.55 * nucleus + 0.6 * membrane_lines],
        -1,
    )
    to_uint8 = lambda image: np.round(255 * np.clip(image, 0, 1)).astype(np.uint8)
    return {
        "cytoplasm_blocks": to_uint8(cytoplasm),
        "boundary_edges": np.moveaxis(to_uint8(edge_map), -1, 0),
        "membrane_cytoplasm": np.moveaxis(to_uint8(classic), -1, 0),
    }


def mask_polygons(mask: np.ndarray, simplify_pixels: float = 1.0) -> list[Any]:
    """Shapely outlines, in (x, y) pixel coordinates, of mask labels that do not touch the edge.

    Requires scikit-image.
    """
    from shapely import make_valid
    from shapely.geometry import MultiPolygon, Polygon
    from skimage.measure import find_contours

    polygons: list[Polygon] = []
    height, width = mask.shape
    for label in np.unique(mask):
        if label == 0:
            continue
        rows, cols = np.nonzero(mask == label)
        if rows.min() == 0 or cols.min() == 0 or rows.max() == height - 1 or cols.max() == width - 1:
            continue
        contours = find_contours(mask == label, 0.5, fully_connected="high")
        rings = [[(float(c) + 0.5, float(r) + 0.5) for r, c in contour] for contour in contours if len(contour) >= 4]
        if not rings:
            continue
        rings.sort(key=lambda ring: Polygon(ring).area, reverse=True)
        exterior = Polygon(rings[0])
        holes = [ring for ring in rings[1:] if exterior.covers(Polygon(ring).representative_point())]
        geometry = make_valid(Polygon(rings[0], holes).simplify(simplify_pixels, preserve_topology=True))
        if isinstance(geometry, Polygon | MultiPolygon):
            polygons += [geometry] if isinstance(geometry, Polygon) else [part for part in geometry.geoms if not part.is_empty]
    return polygons


def _toml(value: Any) -> str:
    return json.dumps(value) if not isinstance(value, dict) else "{ " + ", ".join(f"{k} = {_toml(v)}" for k, v in value.items()) + " }"


def write_manifest(path: Path, projects: list[dict[str, Any]]) -> Path:
    """Write and validate a ``bruegel.toml`` holding `projects`."""
    from .annotation_projects import load_manifest

    lines = ["schema_version = 1", ""]
    for project in projects:
        lines.append("[[projects]]")
        tables = {key: value for key, value in project.items() if isinstance(value, list) and value and isinstance(value[0], dict)}
        for key, value in project.items():
            if key not in tables:
                lines.append(f"{key} = {_toml(value)}")
        for key, items in tables.items():
            for item in items:
                lines.append("")
                lines.append(f"[[projects.{key}]]")
                nested = {k: v for k, v in item.items() if isinstance(v, list) and v and isinstance(v[0], dict)}
                lines += [f"{k} = {_toml(v)}" for k, v in item.items() if k not in nested]
                for nested_key, nested_items in nested.items():
                    for nested_item in nested_items:
                        lines += ["", f"[[projects.{key}.{nested_key}]]"]
                        lines += [f"{k} = {_toml(v)}" for k, v in nested_item.items()]
        lines.append("")
    path.write_text("\n".join(lines))
    load_manifest(path)
    return path
