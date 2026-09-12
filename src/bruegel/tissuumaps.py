"""Portable TissUUmaps projects and source-bound annotation returns.

This module operates on already selected, co-registered 2D crops. Source code
owns acquisition, field selection, Z policy, biological interpretation and truth
publication. No TissUUmaps installation or web server is needed on the exporter.
"""

from __future__ import annotations

import colorsys
import hashlib
import html
import json
import re
import shutil
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from shapely import STRtree, union_all
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box

from .annotations import VectorAnnotation, validate_annotations_geojson

BUNDLE_SCHEMA = "bruegel.tissuumaps.bundle/v1"
RETURN_SCHEMA = "bruegel.tissuumaps.return/v1"
DEFAULT_CLASSES = ("cell", "nucleus", "cell_no_visible_nucleus", "uncertain")
MAX_RETURN_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True)
class TissUUmapsBundle:
    directory: Path
    bundle_id: str

    @property
    def archive(self) -> Path:
        return self.directory / "bundle.zip"

    @property
    def manifest(self) -> Path:
        return self.directory / "manifest.json"


@dataclass(frozen=True)
class CellCompartments:
    cells: tuple[VectorAnnotation, ...]
    nuclei: tuple[VectorAnnotation, ...]
    cytoplasm: tuple[VectorAnnotation, ...]
    uncertain: tuple[VectorAnnotation, ...]


def export_tissuumaps_bundle(
    destination: str | Path,
    *,
    project_id: str,
    title: str,
    images: Mapping[str, np.ndarray],
    transcripts: pd.DataFrame,
    pixel_to_world: Sequence[Sequence[float]],
    coordinate_unit: str,
    provenance: Mapping[str, Any],
    annotation_classes: Sequence[str] = DEFAULT_CLASSES,
    gene_colors: Mapping[str, str] | None = None,
    annotation_bounds_world: Sequence[float] | None = None,
) -> TissUUmapsBundle:
    """Atomically create an immutable directory with a ZIP and trusted manifest.

    ``images`` share one full-resolution pixel grid; the first is the initially
    visible background. ``transcripts`` contains unique ``transcript_id`` and
    ``gene`` strings and finite world-coordinate ``x``, ``y`` (optional ``z``).
    All genes and rows are exported. Selection/colour controls remain editable
    in TissUUmaps. ``pixel_to_world`` is a nonsingular homogeneous 3x3 affine in
    (x, y) order, including translation, rotation, reflection or anisotropy.

    These are bounded crops, not a streaming whole-slide exporter. Image pixels
    are preserved in uint8/uint16 TIFFs. Never pass confidential absolute paths
    in ``provenance``: it is included in the downloadable manifest.
    """
    import tifffile

    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    _nonempty(project_id, "project_id")
    _nonempty(title, "title")
    _nonempty(coordinate_unit, "coordinate_unit")
    transform = _affine(pixel_to_world)
    classes = list(annotation_classes)
    if not classes or len(classes) != len(set(classes)):
        raise ValueError("annotation_classes must be nonempty and unique")
    for value in classes:
        _nonempty(value, "annotation class")
    if not images:
        raise ValueError("at least one image is required")
    image_shape = None
    for name, pixels in images.items():
        _nonempty(name, "image name")
        if not isinstance(pixels, np.ndarray) or pixels.ndim != 2 or not pixels.size:
            raise ValueError("images must be nonempty 2D numpy arrays")
        if pixels.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
            raise ValueError("images must contain uint8 or uint16 pixels")
        if image_shape is not None and pixels.shape != image_shape:
            raise ValueError("images must share one registered pixel grid")
        image_shape = pixels.shape
    height, width = image_shape
    frame = box(0, 0, width, height)
    world_frame = _transform_geometry(frame, transform)
    bounds = None
    if annotation_bounds_world is not None:
        bounds = np.asarray(annotation_bounds_world, dtype=float)
        if bounds.shape != (4,) or not np.isfinite(bounds).all():
            raise ValueError("annotation_bounds_world must contain four finite coordinates")
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError("annotation_bounds_world must have positive width and height")
        if not world_frame.buffer(1e-8).covers(box(*bounds)):
            raise ValueError("annotation bounds exceed the image footprint")
        bounds = bounds.tolist()
    table = _display_transcripts(transcripts, transform, frame)
    genes = sorted(table["gene"].unique())
    colors = _gene_colors(genes, gene_colors or {})
    _json_bytes(dict(provenance))
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        content = staging / "project"
        content.mkdir()
        layers = []
        for index, (name, pixels) in enumerate(images.items()):
            filename = f"image-{index:02d}.tif"
            tifffile.imwrite(content / filename, pixels, photometric="minisblack", metadata=None)
            layers.append({"name": name, "tileSource": filename + ".dzi"})
        table.to_csv(content / "transcripts.csv", index=False, lineterminator="\n")
        project = {
            "schemaVersion": "1.3",
            "filename": html.escape(title),
            "description": "Draw regions, export GeoJSON, then open RETURN.html to prepare an upload.",
            "layers": layers,
            "layerVisibilities": {str(i): i == 0 for i in range(len(layers))},
            "layerOpacities": {str(i): 1.0 for i in range(len(layers))},
            "backgroundColor": "#000000",
            "compositeMode": "lighter",
            "filters": ["Brightness", "Contrast"],
            "markerFiles": [
                {
                    "title": "Load transcripts",
                    "name": "Genes",
                    "path": "transcripts.csv",
                    "autoLoad": True,
                    "hideSettings": False,
                    "expectedHeader": {
                        "X": "x",
                        "Y": "y",
                        "gb_col": "gene",
                        "cb_gr_dict": json.dumps(colors),
                        "shape_fixed": "disc",
                        "scale_factor": 0.5,
                        "opacity": 0.7,
                    },
                    "expectedRadios": {
                        "cb_gr": True,
                        "cb_gr_dict": True,
                        "cb_gr_key": False,
                        "cb_gr_rand": False,
                        "shape_fixed": True,
                        "shape_gr": False,
                        "_no_outline": True,
                    },
                }
            ],
        }
        # Only advertise a micrometre scale bar when it is geometrically valid.
        linear = transform[:2, :2]
        gram = linear.T @ linear
        if coordinate_unit == "micrometer" and np.allclose(gram, np.eye(2) * gram[0, 0]):
            project["mpp"] = float(np.sqrt(gram[0, 0]))
        _write_json(content / "project.tmap", project)
        files = {p.name: _sha256_file(p) for p in sorted(content.iterdir())}
        manifest = {
            "schema": BUNDLE_SCHEMA,
            "project_id": project_id,
            "title": title,
            "image_shape_yx": [height, width],
            "pixel_to_world": transform.tolist(),
            "coordinate_unit": coordinate_unit,
            "annotation_bounds_world": bounds,
            "annotation_classes": classes,
            "provenance": dict(provenance),
            "transcript_count": len(table),
            "genes": genes,
            "files_sha256": files,
            "viewer": {"name": "TissUUmaps", "project_schema": "1.3"},
        }
        manifest["bundle_id"] = _digest(manifest)
        _write_json(content / "manifest.json", manifest)
        (content / "RETURN.html").write_text(_return_page(manifest), encoding="utf-8")
        (content / "START_HERE.txt").write_text(_instructions(manifest), encoding="utf-8")
        with zipfile.ZipFile(staging / "bundle.zip", "w", compression=zipfile.ZIP_DEFLATED) as out:
            for path in sorted(content.iterdir()):
                info = zipfile.ZipInfo(path.name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                with path.open("rb") as source, out.open(info, "w", force_zip64=True) as target:
                    shutil.copyfileobj(source, target)
        shutil.copyfile(content / "manifest.json", staging / "manifest.json")
        shutil.rmtree(content)
        # Same-filesystem publication; an existing directory is never replaced.
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return TissUUmapsBundle(destination, manifest["bundle_id"])


def read_tissuumaps_return(
    path: str | Path,
    *,
    manifest: str | Path | Mapping[str, Any],
) -> tuple[VectorAnnotation, ...]:
    """Validate a RETURN.html upload against the source's retained manifest.

    Returned annotations are in world coordinates. Unlike ordinary Bruegel
    image annotations, callers must retain the manifest's coordinate unit when
    serializing them. TissUUmaps' visible region names are the stable IDs because
    its GeoJSON exporter does not retain feature IDs/custom metadata reliably.
    Import produces drafts; source review and truth admission are separate.
    """
    expected = _read_manifest(manifest)
    payload = _read_json_limited(Path(path))
    if not isinstance(payload, dict) or payload.get("schema") != RETURN_SCHEMA:
        raise ValueError("not a Bruegel annotation return; use the bundle's RETURN.html")
    if payload.get("bundle_id") != expected["bundle_id"]:
        raise ValueError("return belongs to a different annotation bundle")
    if payload.get("project_id") != expected["project_id"]:
        raise ValueError("return belongs to a different project")
    annotator = payload.get("annotator")
    _nonempty(annotator, "annotator")
    geojson = payload.get("annotations")
    if not isinstance(geojson, dict) or geojson.get("type") != "FeatureCollection":
        raise ValueError("annotations must be a GeoJSON FeatureCollection")
    features = geojson.get("features")
    if not isinstance(features, list) or not features:
        raise ValueError("return must contain at least one annotation")
    if len(features) > 100_000:
        raise ValueError("too many annotations in one crop")
    normalized = []
    for feature in features:
        if not isinstance(feature, dict) or feature.get("type") != "Feature":
            raise ValueError("every annotation must be a GeoJSON Feature")
        props = feature.get("properties")
        if not isinstance(props, dict):
            raise TypeError("annotation properties must be an object")
        name = props.get("name")
        _nonempty(name, "region name")
        classification = props.get("classification")
        label = classification.get("name") if isinstance(classification, dict) else classification
        if label not in expected["annotation_classes"]:
            raise ValueError(f"region {name!r} has an unsupported class: {label!r}")
        if props.get("collectionIndex", 0) != 0:
            raise ValueError("draw annotations on the first image layer (collectionIndex 0)")
        normalized.append(
            {
                "type": "Feature",
                "id": name,
                "geometry": feature.get("geometry"),
                "properties": {
                    "classification": label,
                    "annotator": annotator,
                    "review_status": "draft",
                    "annotation_source": "manual_tissuumaps",
                    "bundle_id": expected["bundle_id"],
                    "project_id": expected["project_id"],
                },
            }
        )
    annotations = validate_annotations_geojson(
        {"type": "FeatureCollection", "features": normalized}, geometry_types="polygon"
    )
    transform = _affine(expected["pixel_to_world"])
    height, width = expected["image_shape_yx"]
    frame = box(0, 0, width, height)
    bounds = expected.get("annotation_bounds_world")
    result = []
    for annotation in annotations:
        if annotation.geometry.has_z:
            raise ValueError("annotation geometry must be 2D")
        if not frame.covers(annotation.geometry):
            raise ValueError(f"region {annotation.instance_id!r} exceeds the image bounds")
        geometry = _transform_geometry(annotation.geometry, transform)
        if bounds is not None and not box(*bounds).buffer(1e-8).covers(geometry):
            raise ValueError(f"region {annotation.instance_id!r} exceeds the annotation field")
        result.append(VectorAnnotation(geometry, annotation.instance_id, annotation.properties))
    return tuple(result)


def derive_cell_compartments(annotations: Sequence[VectorAnnotation]) -> CellCompartments:
    """Link contained nuclei and derive cytoplasm without inventing missing nuclei.

    Supports independent nucleus-only annotations and multiple nuclei per cell.
    Cells/nuclei within each track must be disjoint. Crossing a cell boundary is
    an error. A 'cell' lacking annotated nuclei is retained as unannotated and
    has no derived cytoplasm. 'cell_no_visible_nucleus' is an explicit 2D claim.
    """
    groups = {name: [] for name in DEFAULT_CLASSES}
    ids = set()
    for annotation in annotations:
        if (
            annotation.geometry.geom_type not in ("Polygon", "MultiPolygon")
            or annotation.geometry.has_z
        ):
            raise ValueError("compartments must be 2D polygons")
        if annotation.instance_id in ids:
            raise ValueError("annotation IDs must be unique")
        ids.add(annotation.instance_id)
        label = annotation.properties.get("classification")
        if label not in groups:
            raise ValueError(f"unsupported compartment class: {label!r}")
        groups[label].append(annotation)
    cells = groups["cell"] + groups["cell_no_visible_nucleus"]
    nuclei = groups["nucleus"]
    _require_disjoint(cells, "cell")
    _require_disjoint(nuclei, "nucleus")
    by_cell: dict[str, list[VectorAnnotation]] = {cell.instance_id: [] for cell in cells}
    cell_tree = STRtree([cell.geometry for cell in cells])
    linked = []
    for nucleus in nuclei:
        hits = [cells[int(i)] for i in cell_tree.query(nucleus.geometry, predicate="intersects")]
        parents = [cell for cell in hits if cell.geometry.covers(nucleus.geometry)]
        crossing = [cell for cell in hits if cell.geometry.intersection(nucleus.geometry).area > 0]
        if len(parents) > 1 or (crossing and len(parents) != 1):
            raise ValueError(f"nucleus {nucleus.instance_id!r} crosses a cell boundary")
        parent = parents[0] if parents else None
        if parent and parent.properties["classification"] == "cell_no_visible_nucleus":
            raise ValueError(
                f"cell {parent.instance_id!r} is labelled as having no visible nucleus"
            )
        props = {**nucleus.properties, "parent_cell_id": parent.instance_id if parent else None}
        linked.append(VectorAnnotation(nucleus.geometry, nucleus.instance_id, props))
        if parent:
            by_cell[parent.instance_id].append(nucleus)
    updated_cells, cytoplasm = [], []
    for cell in cells:
        children = by_cell[cell.instance_id]
        status = (
            "annotated"
            if children
            else "no_visible_nucleus"
            if cell.properties["classification"] == "cell_no_visible_nucleus"
            else "unannotated"
        )
        props = {
            **cell.properties,
            "nucleus_status": status,
            "nucleus_ids": sorted(child.instance_id for child in children),
        }
        updated_cells.append(VectorAnnotation(cell.geometry, cell.instance_id, props))
        if status == "unannotated":
            continue
        geometry = cell.geometry.difference(union_all([child.geometry for child in children]))
        if geometry.is_empty or geometry.area <= 0:
            raise ValueError(f"cell {cell.instance_id!r} has no cytoplasm after subtraction")
        cytoplasm.append(
            VectorAnnotation(
                geometry,
                f"cytoplasm:{cell.instance_id}",
                {
                    **props,
                    "classification": "cytoplasm",
                    "parent_cell_id": cell.instance_id,
                    "annotation_source": "derived_cell_minus_nuclei",
                },
            )
        )
    return CellCompartments(
        tuple(updated_cells), tuple(linked), tuple(cytoplasm), tuple(groups["uncertain"])
    )


def _read_manifest(value: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    data = dict(value) if isinstance(value, Mapping) else _read_json_limited(Path(value))
    if not isinstance(data, dict) or data.get("schema") != BUNDLE_SCHEMA:
        raise ValueError("unsupported annotation bundle manifest")
    unsigned = {key: item for key, item in data.items() if key != "bundle_id"}
    if data.get("bundle_id") != _digest(unsigned):
        raise ValueError("annotation manifest identity is invalid")
    return data


def _display_transcripts(
    table: pd.DataFrame, transform: np.ndarray, frame: Polygon
) -> pd.DataFrame:
    columns = ["transcript_id", "gene", "x", "y"]
    if not isinstance(table, pd.DataFrame) or not set(columns).issubset(table.columns):
        raise ValueError("transcripts need transcript_id, gene, x and y columns")
    if not len(table):
        raise ValueError("transcripts must be nonempty")
    if "z" in table:
        columns.append("z")
    result = table[columns].copy()
    for column in ("transcript_id", "gene"):
        if (
            not result[column]
            .map(lambda value: isinstance(value, str) and bool(value.strip()))
            .all()
        ):
            raise ValueError(f"{column} must contain nonempty strings")
    if result["transcript_id"].duplicated().any():
        raise ValueError("transcript IDs must be unique")
    coords = result[["x", "y"]].to_numpy(dtype=float)
    if not np.isfinite(coords).all() or (
        "z" in result and not np.isfinite(result["z"].to_numpy(dtype=float)).all()
    ):
        raise ValueError("transcript coordinates must be finite")
    pixels = np.column_stack([coords, np.ones(len(coords))]) @ np.linalg.inv(transform).T
    xmin, ymin, xmax, ymax = frame.bounds
    if (
        (pixels[:, 0] < xmin).any()
        or (pixels[:, 0] > xmax).any()
        or (pixels[:, 1] < ymin).any()
        or (pixels[:, 1] > ymax).any()
    ):
        raise ValueError("transcripts exceed the registered image footprint")
    result["x"], result["y"] = pixels[:, 0], pixels[:, 1]
    return result


def _gene_colors(genes: Sequence[str], supplied: Mapping[str, str]) -> dict[str, str]:
    if set(supplied) - set(genes):
        raise ValueError("gene_colors contains genes absent from this crop")
    colors = {}
    for index, gene in enumerate(genes):
        rgb = colorsys.hsv_to_rgb((index * 0.61803398875) % 1, 0.65, 1.0)
        color = supplied.get(gene, "#" + "".join(f"{round(v * 255):02x}" for v in rgb))
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError("gene colours must use #RRGGBB")
        colors[gene] = color
    return colors


def _require_disjoint(items: Sequence[VectorAnnotation], track: str) -> None:
    tree = STRtree([item.geometry for item in items])
    for index, item in enumerate(items):
        for other in tree.query(item.geometry, predicate="intersects"):
            if other > index and item.geometry.intersection(items[int(other)].geometry).area > 1e-9:
                raise ValueError(
                    f"overlapping {track} annotations: {item.instance_id}, {items[int(other)].instance_id}"
                )


def _affine(value: Any) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if (
        result.shape != (3, 3)
        or not np.isfinite(result).all()
        or not np.allclose(result[2], [0, 0, 1])
        or abs(np.linalg.det(result[:2, :2])) < 1e-15
    ):
        raise ValueError("pixel_to_world must be a finite, nonsingular 2D affine")
    return result


def _transform_geometry(geometry: Any, matrix: np.ndarray) -> Any:
    return affine_transform(
        geometry,
        [matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]],
    )


def _nonempty(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.write_bytes(_json_bytes(value))


def _digest(value: Any) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read_json_limited(path: Path) -> Any:
    with path.open("rb") as handle:
        data = handle.read(MAX_RETURN_BYTES + 1)
    if len(data) > MAX_RETURN_BYTES:
        raise ValueError("annotation JSON exceeds the 50 MiB limit")
    return json.loads(
        data,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"invalid JSON number: {value}")
        ),
    )


def _instructions(manifest: Mapping[str, Any]) -> str:
    return f"""{manifest["title"]}

1. Install the TissUUmaps 3.2 desktop application once:
   https://tissuumaps.github.io/TissUUmaps-docs/docs/intro/installation.html
2. Unzip the entire bundle. Open project.tmap in TissUUmaps (not a web browser).
   Keep the TIFFs and transcripts.csv next to the project. Image pyramids may be
   generated locally on first open; the original TIFF pixels are preserved.
3. In Genes, check one or several genes and click each colour swatch. Use the
   marker size/opacity and image brightness/contrast controls. The first image
   starts visible; other co-registered images can be enabled in Image layers.
4. Draw on the FIRST image layer. In Regions use freehand, polygon or brush.
   Give every region a unique name and one of these classes:
   {", ".join(manifest["annotation_classes"])}
   Draw outer whole-cell boundaries and nuclei separately. Multiple nuclei per
   cell are allowed. Do not draw the cytoplasm twice: import derives cell minus
   nuclei. A cell without an annotated nucleus does not imply nucleus absence;
   use cell_no_visible_nucleus only when that is your explicit 2D observation.
   Use uncertain for ambiguous material. Unannotated cells remain unannotated.
5. Save the project to resume later. Export Regions as GeoJSON (.json/.geojson).
6. Open RETURN.html in your browser, choose the exported GeoJSON, enter your
   name, and click Prepare upload. Upload the resulting .annotations.json file
   to the source operator. Images do not need to be uploaded again.

Project: {manifest["project_id"]}
Bundle: {manifest["bundle_id"]}
The source retains the matching manifest and validates geometry/coordinates.
Imported annotations are drafts until reviewed; import does not publish truth.
"""


def _return_page(manifest: Mapping[str, Any]) -> str:
    config = json.dumps(
        {
            "schema": RETURN_SCHEMA,
            "bundle_id": manifest["bundle_id"],
            "project_id": manifest["project_id"],
            "classes": manifest["annotation_classes"],
        }
    ).replace("<", "\\u003c")
    title = html.escape(manifest["title"])
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prepare annotation upload</title>
<style>body{font:17px system-ui;max-width:720px;margin:48px auto;padding:0 24px;
color:#20312b;background:#f5f8f6}h1{font-size:30px}label{display:block;margin:24px 0 8px}
input,button{font:inherit;padding:12px}input[type=text]{width:90%;max-width:420px}
button{margin-top:24px;background:#246b50;color:white;border:0;border-radius:6px;
cursor:pointer}#status{white-space:pre-wrap}small{color:#53685f}</style>
<h1>Prepare your annotation upload</h1><p>__TITLE__</p>
<p>Export your regions as GeoJSON from TissUUmaps, then select that file below.
This page works locally and creates a small file you can upload.</p>
<form id="return-form"><label for="annotator">Your name</label>
<input id="annotator" type="text" required autocomplete="name">
<label for="regions">Exported regions (.geojson or .json)</label>
<input id="regions" type="file" accept=".geojson,.json,application/json" required>
<br><button type="submit">Prepare upload</button></form>
<p id="status" role="status" aria-live="polite"></p>
<small>Keep your saved TissUUmaps project to continue editing later.</small>
<script>
"use strict";
const config = __CONFIG__;
function makeReturn(regions, annotator) {
  if (!annotator.trim()) throw new Error("Please enter your name.");
  if (!regions || regions.type !== "FeatureCollection" || !Array.isArray(regions.features)
      || !regions.features.length) throw new Error("Select a nonempty GeoJSON region export.");
  const names = new Set();
  for (const feature of regions.features) {
    const p = feature.properties || {};
    const name = p.name;
    const label = typeof p.classification === "string" ? p.classification : p.classification?.name;
    if (typeof name !== "string" || !name.trim()) throw new Error("Every region needs a name in TissUUmaps.");
    if (names.has(name)) throw new Error("Duplicate region name: " + name);
    names.add(name);
    if (!config.classes.includes(label)) throw new Error("Set the class for " + name + " to one of: " + config.classes.join(", "));
    if (!["Polygon", "MultiPolygon"].includes(feature.geometry?.type)) throw new Error("Regions must be polygons.");
  }
  return {schema: config.schema, bundle_id: config.bundle_id, project_id: config.project_id,
          annotator: annotator.trim(), annotations: regions};
}
document.getElementById("return-form").addEventListener("submit", async event => {
  event.preventDefault();
  const status = document.getElementById("status");
  try {
    const file = document.getElementById("regions").files[0];
    if (!file || file.size > 50 * 1024 * 1024) throw new Error("Choose a GeoJSON file smaller than 50 MiB.");
    const result = makeReturn(JSON.parse(await file.text()), document.getElementById("annotator").value);
    const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], {type:"application/json"}));
    const link = document.createElement("a"); link.href = url;
    link.download = config.bundle_id.slice(0, 16) + ".annotations.json";
    document.body.appendChild(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    status.textContent = "Ready: upload the downloaded .annotations.json file. It contains " + result.annotations.features.length + " regions.";
  } catch (error) { status.textContent = error.message; }
});
</script></html>""".replace("__TITLE__", title).replace("__CONFIG__", config)


__all__ = [
    "CellCompartments",
    "TissUUmapsBundle",
    "derive_cell_compartments",
    "export_tissuumaps_bundle",
    "read_tissuumaps_return",
]
