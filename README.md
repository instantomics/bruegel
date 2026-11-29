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

### 10x in situ outputs (Atera, Xenium)

`bruegel.tenx_insitu` reads an outs folder's zarr zips in place: the transcripts as batches
for the transcript index (genes and negative control codewords, the quality as the
certainty, the depth in whole µm as the plane), 10x's outlines as GeoParquet with its cell
ids (`aaaabcde-1`), the matrix's clusters and labels as tables of types and its UMAP as a
table of positions:

```python
from bruegel import tenx_insitu as tx
from bruegel.transcript_index import build_transcript_index_from

batches, blanks = tx.transcript_batches("outs/transcripts.zarr.zip")
build_transcript_index_from(batches, "index/transcripts", transform_xy=(4.706, 4.706, 0, 0),
                            has_z=True, has_score=True, blank=lambda n: n in blanks)
tx.write_cells("outs/cells.zarr.zip", "cells.parquet")
tx.write_cell_tables("outs/cell_feature_matrix.zarr.zip", "tables")
```

Transcript indexes are built a band of tile rows at a time, so a section of a billion
transcripts needs the memory of a band, not of the section. A cell layer may name
`embeddings` (a table of cell ids and `x`, `y`: a UMAP of all cells, or a zoom of some);
the viewer shows one beside the map, linked to it.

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

Candidate comparisons are read-only inspection of model predictions against the
current saved manual cells. Geometric matches are one-to-one at IoU at least
0.5; typing agreement means the predicted top label belongs to the manual
annotation's accepted label set. Full submitted probabilities remain available
alongside hard-label agreement. Ambiguous manual labels use their union of
accepted types, with any cross-taxonomy mapping supplied by the evidence owner.
Unmatched predictions in a partially annotated field are not established false
positives. This live comparison includes all manual cells and is not an immutable
benchmark evaluation or a reconstruction of its eligibility rules.

Area-wise typing agreement compares predicted top types with accepted manual
types wherever their regions overlap, independently of cell matching. Conflicting
manual typing and missing counterparts remain distinct from type disagreement.
Its unweighted area fractions are not the benchmark's probability-weighted score.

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
and review requirements pass. Every saved polygon is clipped one pixel inside
`coordinate_extent`, which is an integer pixel window that may overhang its
field by up to a pixel, so saved annotations stay inside the field without a
source-side step. Reviewed export also makes same-kind polygons other than type
regions disjoint, larger shapes winning; `bruegel annotations normalize` applies
both once to files saved before this rule.

The React/OpenLayers frontend is built from `frontend/` and packaged in the
Python wheel. Rebuild it with `npm ci && npm run build` from that directory. The
tool-neutral `VectorAnnotation`, `read_annotations_geojson`, and
`write_annotations_geojson` APIs store Point/MultiPoint,
LineString/MultiLineString, and Polygon/MultiPolygon geometry in full-resolution
image `(x, y)` coordinates. `Annotation` and `PolygonAnnotation` remain aliases
for source code constructing neutral annotation objects. Existing strict
`QuPathAnnotation`, `read_qupath_geojson`, and rasterization APIs remain
available unchanged.

To send an annotator through specific areas, link a project with
`?regions=x0,y0,x1,y1:label;x0,y0,x1,y1:label`. Boxes are in the same
full-resolution image pixels as the annotations (y pointing down), labels are
optional and URL-encoded. The page outlines every box, zooms to the first, and
steps through them with its region control or the `[` and `]` keys.

Transcript panels name cell types (or other transcript programmes) with their
marker genes and drive the annotation sidebar's transcript colours, the live
cell-type suggestions and the automatic annotation checks. Each panel is one
TOML file in a `bruegel_panels` directory next to a source's `bruegel.toml`;
the file name is the panel ID and the file lists the projects it is offered
to, so a project can have several panels and a panel can serve projects from
other sources. Fields are defined by `Panel` in
`src/bruegel/annotation_panels.py`. Bruegel reads the files on every request
and writes edits from the sidebar or the `/panels/` page back to them; commit
them in their source repository like any other change. Which genes are hidden
and how large they are drawn stays in each browser.

Panels can follow histological zones, because a marker shared by two cell
types still separates them where only one of them occurs. A `cell_nucleus`
profile may name a `zone_group_id`: an editable polygon group with a `zone`
choice field, drawn and corrected like other shapes (its
`generated_initial_path` seeds the draft and may be absent). A panel lists the
`zones` it serves, and within a project each zone follows at most one panel;
conflicting claims are refused on save and block that project's panels until
resolved. Where zones overlap, the smallest zone containing a point wins.
Zones are drawn by hand or proposed by a model and can be wrong, so they only
apply when the sidebar's panel choice is Auto. Then each transcript dot takes
the colour of its own zone's panel, genes missing from that panel are not drawn
there, the sidebar shows the panel of the zone at the selected shape or the
view centre, and suggestions and annotation checks score each cell with the
panel of the saved zone at its centroid (or an interior point when the centroid
lies outside it), with the panel chosen before Auto elsewhere. Choosing a panel
instead applies it to every transcript and every cell. Zones are not cells:
they are excluded from cell tables, checks, comparisons and the cell export.
