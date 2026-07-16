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
