## Bruegel

Bruegel provides shared spatial transcriptomics utilities. The source I/O APIs
are intentionally dataset-neutral and keep provenance checks at the boundary.
Python 3.12 or newer is required, consistently with the supported Scanpy
release.

### Reproducible acquisition

Describe each immutable HTTP artifact with its expected byte size and MD5, then
acquire all or a named subset. Files are downloaded to a sibling `.part` file,
verified, and atomically renamed. The JSON inventory contains no timestamps and
is therefore reproducible.

```python
from bruegel import DownloadSpec, acquire_downloads

specs = [
    DownloadSpec(
        filename="sample.tar.gz",
        url="https://example.org/sample.tar.gz",
        size_bytes=1234,
        md5="0123456789abcdef0123456789abcdef",
    )
]
inventory = acquire_downloads(
    specs,
    "downloads",
    select={"sample.tar.gz"},  # omit for all files
    verify_only=False,
    force=False,
)
```

`verify_only=True` never downloads or writes an inventory. `force=True`
redownloads selected files; it cannot be combined with verify-only mode.

### Safe archives

```python
from bruegel import extract_tar_gz

marker = extract_tar_gz("downloads/sample.tar.gz", "raw/sample")
```

Extraction rejects absolute and parent-traversing paths, symbolic links,
devices, and other special members. Tar hard links are accepted only when both
the member and target are safe relative POSIX paths and the target is a declared
regular file in the same archive. Regular files are extracted before hard links,
which are created with `os.link` only after the target exists as a non-symlink
regular file in staging. It stages the complete tree in `raw/sample.part`,
writes an atomic, versioned marker containing the archive size, MD5, format,
marker name, and hard-link-aware extraction policy, and then renames the
directory. A changed archive, changed extraction policy, or incomplete
destination is not silently accepted or replaced without `force=True`.

### Visium HD

```python
from bruegel import load_visium_hd

adata = load_visium_hd(
    "outs/binned_outputs/square_008um/filtered_feature_bc_matrix.h5",
    "outs/binned_outputs/square_008um/spatial/tissue_positions.parquet",
)
# Set gene_expression_only=False to retain non-gene feature types.
```

The loader supports 2, 8, and 16 um bins. It aligns H5 barcodes to in-tissue
positions and, by default, filters to `feature_type == "Gene Expression"`
before collapsing duplicate symbols. Counts are stored exactly once in
`adata.layers["counts"]`; `adata.X` and `adata.raw` remain unset. The sorted CSR
matrix uses int32 when exact and promotes to int64 rather than overflowing when
duplicate sums exceed the int32 range.

`adata.obsm["spatial"]` and `adata.obsm["spaceranger_fullres_pixels"]` are
Space Ranger full-resolution image pixel centers in `(x, y)` order. They are
not micrometers. `adata.obsm["spatial_um"]` contains idealized bin centers in
micrometers, also `(x, y)`, derived from `(array_col, array_row)` and the bin
size. These contracts are repeated in `adata.uns["coordinate_semantics"]`.
Pass `bin_size_um` explicitly when it cannot be inferred from either input path.

### QuPath GeoJSON

```python
from bruegel import iter_rasterized_qupath_chunks, read_qupath_geojson

annotations = read_qupath_geojson("annotations.geojson")
for annotation, chunk in iter_rasterized_qupath_chunks(
    annotations,
    adata.obs,
    bin_size=4.0,
    chunk_size=100_000,
    include_metadata=False,
):
    write_annotation_chunk(annotation.instance_id, chunk)
```

Each feature must be a valid Polygon or MultiPolygon and include
`classification`, `instance_id` (a GeoJSON feature `id` is accepted),
`confidence` (a probability in `[0, 1]` or a categorical label),
`completeness`, `orientation`, `annotator`,
`review_status`, and `annotation_source`. Metadata may be in `properties` or
`properties.metadata`; QuPath's `classification.name` form is supported.

Rasterization computes exact polygon-square intersection fractions, including
holes. Signed boundary distance is measured from the bin center in the input
coordinate units: positive inside, negative outside (including holes), and zero
on a boundary. `iter_rasterized_qupath_chunks` is the bounded-memory primitive:
it yields `(annotation, chunk)` pairs in annotation-major order and never
concatenates more than `chunk_size` bins. With `include_metadata=False`, chunks
contain only `bin_id`, `coverage_fraction`, and `signed_boundary_distance`; the
separately yielded annotation carries metadata once rather than repeating
object columns millions of times.

`rasterize_qupath_annotation` returns one annotation's all-bin table,
`iter_rasterized_qupath_annotations` yields one materialized table per
annotation, and `rasterize_qupath_annotations` returns the fully materialized
long table. These compatibility APIs also accept `include_metadata=False`.

Square-bin centers and `bin_size` must use the same coordinate system. To map
physical square bins into image coordinates, pass `bin_to_image_affine` as a
homogeneous 3x3 matrix or six Shapely-order values
`(a, b, d, e, xoff, yoff)`. Coverage uses the exact transformed footprint, so
rotation, shear, reflection, and anisotropic scale are supported. Alternatively,
omit centers and size and pass exact image-coordinate `bin_polygons`; polygon
centroids define signed-distance sample points. `bin_polygons` may contain valid
Polygon or MultiPolygon geometries, including holes.

### Image annotation application

Convert a full-resolution tiled TIFF or BigTIFF to an OME-NGFF Zarr v2 pyramid
without materializing the slide. The OME-NGFF 0.4 arrays use conformant `(c, y, x)`
axis order. Level 0 is padded with white pixels on the bottom and right until both
dimensions are divisible by `2 ** (n_levels - 1)`. Source pixels are unchanged in
`[0:original_height, 0:original_width]`, and every lower level is exactly half the
height and width of its parent. Annotation coordinates always remain in the
original full-resolution image grid; the added padding does not shift or rescale
them. Original and padded dimensions are recorded in the root metadata and
completion marker. Conversion is staged in `<destination>.part` and published
only after a marker keyed by source size, source MD5, and all conversion settings
has been written. Interrupted staging stores are rebuilt cleanly. A mismatched
completed store is rejected unless `force=True`.

```python
from bruegel import AnnotationField, convert_tiff_to_ome_ngff

convert_tiff_to_ome_ngff(
    "histology.btf",
    "histology.ome.zarr",
    chunk_shape=(1024, 1024),
    min_level_size=512,
)

fields = [
    AnnotationField("classification", str, required=True),
    AnnotationField(
        "review_status",
        str,
        choices=("draft", "reviewed"),
        default="draft",
        required=True,
    ),
    AnnotationField("confidence", float, required=True),
]
```

Install the browser application separately so importing Bruegel for neutral data
operations does not start or import the web stack:

```bash
uv sync --extra annotation
```

Source repositories declare one or more projects in `bruegel.toml`. Manifests
contain only paths, layer metadata, field schemas, and validation rules; the
server never imports source-repository Python. The example below exposes one
OME-Zarr raster and one group that supports polygons, points, and paths:

```toml
schema_version = 1

[[projects]]
project_id = "sample-001"
title = "Sample 001 histology"
dataset_id = "sample-001"
output_path = "output/annotation_projects/sample-001"
coordinate_extent = [0.0, 0.0, 12000.0, 8000.0]

[[projects.rasters]]
raster_id = "histology"
path = "output/annotation_projects/sample-001/histology.ome.zarr"

[[projects.groups]]
group_id = "regions"
label = "Reviewed regions and landmarks"
geometry_types = ["polygon", "point", "path"]
editable = true
draft_path = "output/annotation_projects/sample-001/drafts/regions.geojson"
reviewed_path = "annotations/sample-001/reviewed/regions.geojson"
export_path = "annotations/sample-001/reviewed/regions.geojson"
reviewed_field = "review_status"
reviewed_value = "reviewed"
fixed_properties = { source = "sample-001" }

[[projects.groups.fields]]
name = "review_status"
value_type = "str"
choices = ["draft", "reviewed"]
default = "draft"
required = true

[[projects.groups.fields]]
name = "confidence"
value_type = "float"
minimum = 0.0
maximum = 1.0
required = true
```

Start the server from any directory and supply one or more roots. Discovery is
recursive and duplicate project IDs fail closed:

```bash
bruegel annotations serve real_datasets
bruegel annotations serve real_datasets --project sample-001
```

The FastAPI/Uvicorn server binds to loopback by default. Writes use a single-
writer project lock, CSRF and origin checks, and optimistic SHA256 revisions.
Drafts fall back to reviewed GeoJSON when absent. Reviewed export is staged and
atomically replaces its destination only after geometry, fields, numeric bounds,
and review requirements pass.

The React/OpenLayers frontend is built from `frontend/` and packaged in the
Python wheel. Rebuild it with `npm ci && npm run build` from that directory. The
tool-neutral `VectorAnnotation`, `read_annotations_geojson`, and
`write_annotations_geojson` APIs store Point/MultiPoint,
LineString/MultiLineString, and Polygon/MultiPolygon geometry in full-resolution
image `(x, y)` coordinates. `Annotation` and `PolygonAnnotation` remain aliases
for source code constructing neutral annotation objects. Existing strict
`QuPathAnnotation`, `read_qupath_geojson`, and rasterization APIs remain
available unchanged.

### Portable transcript annotation with TissUUmaps

`export_tissuumaps_bundle` creates a downloadable ZIP for a selected 2D crop.
The annotator installs **TissUUmaps 3.2** once, unzips the bundle and opens
`project.tmap`. The project loads individually selectable and colourable genes
over the first image (normally DAPI); additional registered images such as polyT
can be enabled independently. Marker size/opacity and image brightness/contrast
remain adjustable. The server/export environment does not need TissUUmaps.

```python
from bruegel import export_tissuumaps_bundle

bundle = export_tissuumaps_bundle(
    "exports/field-01",  # new immutable directory
    project_id="field-01",
    title="Field 01",
    images={"DAPI": dapi_uint16, "polyT": polyt_uint16},
    # Pandas DataFrame: transcript_id, gene, x, y, optionally z.
    # Unique transcript IDs, all coordinates in the source's world space.
    transcripts=transcripts,
    pixel_to_world=[[0.108, 0, 3600], [0, 0.108, 2400], [0, 0, 1]],
    coordinate_unit="micrometer",
    provenance={"source_id": "example", "preparation_id": "immutable-preparation"},
    gene_colors={"GeneA": "#00ff00", "GeneB": "#ff00ff"},
)
print(bundle.archive)  # exports/field-01/bundle.zip: download this file
print(bundle.manifest)  # retain this trusted copy in the source
```

All genes are exported; `gene_colors` only presets display colours. No gene or
transcript is filtered, aggregated or renamed. TIFF pixel values are preserved.
Images must be nonempty uint8/uint16 arrays on the same pixel grid. This API is
for selected crops that fit in memory, not for loading an entire slide. The
3x3 transform maps image `(x, y)` to source coordinates; rotation, anisotropic
scale, reflection, and translation are supported. An optional
`annotation_bounds_world=[xmin, ymin, xmax, ymax]` restricts accepted drawings
to the source field. Only isotropic micrometer grids get a physical scale bar.
Sources own co-registration and the image/transcript Z convention. Provenance
is downloaded with the bundle and should not contain confidential local paths.

The ZIP contains `project.tmap`, the TIFFs, `transcripts.csv`, `manifest.json`,
`START_HERE.txt`, and **`RETURN.html`**. Keep these together after extraction.
In TissUUmaps, draw on the first image layer and give each region a unique name
and a class: `cell`, `nucleus`, `cell_no_visible_nucleus`, or `uncertain`.
Draw whole-cell outer boundaries and nuclei separately. Save the TissUUmaps
project to resume later, and export Regions as GeoJSON. Open `RETURN.html` in a
browser, choose that GeoJSON, enter the annotator name and click **Prepare
upload**. This entirely local page downloads a small `.annotations.json` file;
the images do not need to be uploaded again. It does not send data anywhere.

```python
from bruegel import read_tissuumaps_return, derive_cell_compartments

annotations = read_tissuumaps_return(
    "uploaded.annotations.json", manifest=bundle.manifest,
)
compartments = derive_cell_compartments(annotations)
# compartments.cells / nuclei / cytoplasm / uncertain
```

The source must use its retained manifest, not a manifest supplied by the
annotator. Imports validate the bundle/project identity, names, classes,
polygon validity and extent, then restore world coordinates. TissUUmaps exports
visible region names but does not reliably preserve custom IDs/metadata; names
therefore serve as IDs. The first-image restriction prevents ambiguity from
independent image-layer transforms. Do not transform image layers while
annotating. The upload form binds the file to the selected project; it cannot
establish that a person chose the correct GeoJSON from another session, so the
field overlay still needs visual review.

Compartment derivation rejects overlapping cells/nuclei and nuclei crossing
cell boundaries. It links contained nuclei to cells, allows multiple nuclei
per cell, and retains standalone nuclei without inventing a parent. Cytoplasm
is cell minus the union of its nuclei, with polygon holes preserved. A `cell`
with no annotated nucleus gets `nucleus_status="unannotated"` and no derived
cytoplasm. Only the explicit `cell_no_visible_nucleus` class produces cytoplasm
equal to the cell in that 2D view. Uncertain annotations remain separate.

Returned `VectorAnnotation` objects from this importer use **world coordinates**;
when serializing with `annotations_to_geojson`, replace its default
`coordinateSystem` description with the source's actual units. Import sets
`review_status="draft"`. It does not infer cell type, assign unannotated material
to background, publish task truth or modify a benchmark contribution. Source
scripts retain revisions, perform scientific review, and adapt accepted
geometries to any task-specific schema (including its treatment of holes).

Compatibility checks use TissUUmaps' upstream 1.3 project schema and actual
`properties.name` / `properties.classification.name` GeoJSON format. The Node
test exercises the offline page's return-file construction. Run:

```bash
uv sync --extra test
uv run pytest tests/test_tissuumaps.py tests/test_annotation_geometry.py
```
