from __future__ import annotations

import hashlib
import io
import json
import tarfile

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from bruegel import (
    DownloadSpec,
    acquire_downloads,
    collapse_gene_symbols,
    extract_tar_gz,
    iter_rasterized_qupath_chunks,
    iter_rasterized_qupath_annotations,
    load_visium_hd,
    rasterize_qupath_annotation,
    rasterize_qupath_annotations,
    validate_qupath_geojson,
)
from shapely.geometry import Polygon


def test_acquire_downloads_is_atomic_selectable_and_reproducible(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    first = sources / "first.txt"
    second = sources / "second.txt"
    first.write_bytes(b"first source\n")
    second.write_bytes(b"second source\n")
    specs = tuple(
        DownloadSpec(
            filename=path.name,
            url=path.as_uri(),
            size_bytes=path.stat().st_size,
            md5=hashlib.md5(path.read_bytes()).hexdigest(),
        )
        for path in (first, second)
    )

    destination = tmp_path / "downloads"
    inventory = acquire_downloads(specs, destination, select={"second.txt"})
    assert [record["filename"] for record in inventory["files"]] == ["second.txt"]
    assert (destination / "second.txt").read_bytes() == b"second source\n"
    assert not (destination / "second.txt.part").exists()
    assert json.loads((destination / "downloads.json").read_text()) == inventory
    assert acquire_downloads(
        specs, destination, select="second.txt", verify_only=True
    ) == inventory

    (destination / "second.txt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Unexpected size"):
        acquire_downloads(specs, destination, select="second.txt", verify_only=True)
    acquire_downloads(specs, destination, select="second.txt", force=True)
    assert (destination / "second.txt").read_bytes() == b"second source\n"


def test_extract_tar_gz_is_safe_and_marks_atomic_completion(tmp_path):
    archive_path = tmp_path / "data.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        content = b"payload\n"
        member = tarfile.TarInfo("nested/data.txt")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))

    destination = tmp_path / "extracted"
    marker = extract_tar_gz(archive_path, destination)
    assert (destination / "nested/data.txt").read_bytes() == b"payload\n"
    assert marker == destination / ".complete.json"
    assert extract_tar_gz(archive_path, destination) == marker
    assert not (tmp_path / "extracted.part").exists()
    marker_payload = json.loads(marker.read_text())
    assert marker_payload["archive"]["digest"]["algorithm"] == "md5"
    assert marker_payload["archive"]["digest"]["value"] == hashlib.md5(
        archive_path.read_bytes()
    ).hexdigest()
    assert marker_payload["schema_version"] == 3
    assert marker_payload["extraction"]["member_policy"].endswith("-v2")

    with tarfile.open(archive_path, "w:gz") as archive:
        changed = b"changed\n"
        member = tarfile.TarInfo("nested/data.txt")
        member.size = len(changed)
        archive.addfile(member, io.BytesIO(changed))
    with pytest.raises(ValueError, match="Completion marker does not match archive"):
        extract_tar_gz(archive_path, destination)
    assert (destination / "nested/data.txt").read_bytes() == b"payload\n"

    unsafe_path = tmp_path / "unsafe.tar.gz"
    with tarfile.open(unsafe_path, "w:gz") as archive:
        member = tarfile.TarInfo("../escaped.txt")
        member.size = 1
        archive.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="Unsafe tar member"):
        extract_tar_gz(unsafe_path, tmp_path / "unsafe")
    assert not (tmp_path / "escaped.txt").exists()
    assert not (tmp_path / "unsafe").exists()


def test_extract_tar_gz_supports_declared_regular_file_hardlinks(tmp_path):
    archive_path = tmp_path / "hardlink.tar.gz"
    target_name = "square_002um/spatial/aligned_fiducials.jpg"
    link_name = "square_008um/spatial/aligned_fiducials.jpg"
    with tarfile.open(archive_path, "w:gz") as archive:
        hardlink = tarfile.TarInfo(link_name)
        hardlink.type = tarfile.LNKTYPE
        hardlink.linkname = target_name
        archive.addfile(hardlink)

        content = b"jpeg payload"
        target = tarfile.TarInfo(target_name)
        target.size = len(content)
        archive.addfile(target, io.BytesIO(content))

    destination = tmp_path / "hardlink"
    extract_tar_gz(archive_path, destination)

    target_path = destination / target_name
    link_path = destination / link_name
    assert link_path.read_bytes() == b"jpeg payload"
    assert target_path.is_file() and not target_path.is_symlink()
    assert link_path.is_file() and not link_path.is_symlink()
    assert target_path.stat().st_ino == link_path.stat().st_ino


def test_extract_tar_gz_rejects_hardlink_target_traversal(tmp_path):
    archive_path = tmp_path / "hardlink-traversal.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        hardlink = tarfile.TarInfo("safe/link.txt")
        hardlink.type = tarfile.LNKTYPE
        hardlink.linkname = "../outside.txt"
        archive.addfile(hardlink)

    destination = tmp_path / "hardlink-traversal"
    with pytest.raises(ValueError, match="Unsafe tar hard-link target path"):
        extract_tar_gz(archive_path, destination)
    assert not destination.exists()
    assert not (tmp_path / "outside.txt").exists()


def test_extract_tar_gz_rejects_undeclared_hardlink_target(tmp_path):
    archive_path = tmp_path / "hardlink-undeclared.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        hardlink = tarfile.TarInfo("safe/link.txt")
        hardlink.type = tarfile.LNKTYPE
        hardlink.linkname = "safe/missing.txt"
        archive.addfile(hardlink)

    destination = tmp_path / "hardlink-undeclared"
    with pytest.raises(ValueError, match="must name a declared regular file"):
        extract_tar_gz(archive_path, destination)
    assert not destination.exists()


def test_extract_tar_gz_still_rejects_symbolic_links(tmp_path):
    archive_path = tmp_path / "symlink.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        symlink = tarfile.TarInfo("safe/link.txt")
        symlink.type = tarfile.SYMTYPE
        symlink.linkname = "safe/target.txt"
        archive.addfile(symlink)

    destination = tmp_path / "symlink"
    with pytest.raises(ValueError, match="Unsupported tar member type"):
        extract_tar_gz(archive_path, destination)
    assert not destination.exists()


@pytest.mark.parametrize("bin_size_um", [2, 8, 16])
def test_load_visium_hd_collapses_symbols_and_aligns_in_tissue(tmp_path, bin_size_um):
    matrix_path = tmp_path / f"square_{bin_size_um:03d}um_filtered_feature_bc_matrix.h5"
    feature_by_barcode = sparse.csc_matrix(
        np.asarray(
            [[1, 2, 3], [4, 5, 6], [7, 8, 9], [100, 200, 300]], dtype=np.int32
        )
    )
    with h5py.File(matrix_path, "w") as handle:
        matrix = handle.create_group("matrix")
        matrix.create_dataset("data", data=feature_by_barcode.data)
        matrix.create_dataset("indices", data=feature_by_barcode.indices)
        matrix.create_dataset("indptr", data=feature_by_barcode.indptr)
        matrix.create_dataset("shape", data=feature_by_barcode.shape)
        matrix.create_dataset("barcodes", data=np.asarray([b"b1", b"b2", b"b3"]))
        features = matrix.create_group("features")
        features.create_dataset("id", data=np.asarray([b"e1", b"e2", b"e3", b"adt1"]))
        features.create_dataset(
            "name", data=np.asarray([b"GeneA", b"GeneA", b"GeneB", b"GeneA"])
        )
        features.create_dataset(
            "feature_type",
            data=np.asarray(
                [
                    b"Gene Expression",
                    b"Gene Expression",
                    b"Gene Expression",
                    b"Antibody Capture",
                ]
            ),
        )
    positions_path = tmp_path / "tissue_positions.csv"
    pd.DataFrame(
        {
            "barcode": ["b3", "b1", "b2"],
            "in_tissue": [1, 1, 0],
            "array_row": [2, 0, 1],
            "array_col": [3, 1, 2],
            "pxl_row_in_fullres": [25.0, 5.0, 15.0],
            "pxl_col_in_fullres": [35.0, 15.0, 25.0],
        }
    ).to_csv(positions_path, index=False)

    adata = load_visium_hd(matrix_path, positions_path)

    assert adata.X is None
    assert adata.raw is None
    assert list(adata.layers) == ["counts"]
    assert sparse.isspmatrix_csr(adata.layers["counts"])
    assert adata.layers["counts"].dtype == np.int32
    assert adata.obs_names.tolist() == ["b1", "b3"]
    assert adata.var_names.tolist() == ["GeneA", "GeneB"]
    np.testing.assert_array_equal(adata.layers["counts"].toarray(), [[5, 7], [9, 9]])
    np.testing.assert_array_equal(adata.obsm["spatial"], [[15, 5], [35, 25]])
    np.testing.assert_array_equal(
        adata.obsm["spatial_um"],
        [[1.5 * bin_size_um, 0.5 * bin_size_um], [3.5 * bin_size_um, 2.5 * bin_size_um]],
    )
    assert adata.uns["feature_type_filter"] == "Gene Expression"
    assert "full-resolution image pixels" in adata.uns["coordinate_semantics"]["spatial"]

    all_features = load_visium_hd(
        matrix_path,
        positions_path,
        gene_expression_only=False,
    )
    np.testing.assert_array_equal(
        all_features.layers["counts"].toarray(), [[105, 7], [309, 9]]
    )
    all_features.write_h5ad(tmp_path / f"all_features_{bin_size_um}.h5ad")


def test_duplicate_symbol_collapse_promotes_before_int32_overflow():
    counts = sparse.csr_matrix(
        np.asarray([[np.iinfo(np.int32).max, 1]], dtype=np.int64)
    )
    features = pd.DataFrame(
        {
            "ensembl_id": ["e1", "e2"],
            "symbol": ["GeneA", "GeneA"],
            "feature_type": ["Gene Expression", "Gene Expression"],
        }
    )

    collapsed, var = collapse_gene_symbols(
        counts, features, feature_type="Gene Expression"
    )

    assert collapsed.dtype == np.int64
    assert collapsed[0, 0] == np.iinfo(np.int32).max + 1
    assert var.index.tolist() == ["GeneA"]


def _feature(geometry, instance_id, classification="region"):
    return {
        "type": "Feature",
        "id": instance_id,
        "geometry": geometry,
        "properties": {
            "objectType": "annotation",
            "classification": {"name": classification, "color": [1, 2, 3]},
            "confidence": 0.9,
            "completeness": "complete",
            "orientation": "native",
            "annotator": "tester",
            "review_status": "reviewed",
            "annotation_source": "synthetic",
        },
    }


def test_qupath_multipolygons_holes_metadata_coverage_and_signed_distance():
    polygon_with_hole = {
        "type": "Polygon",
        "coordinates": [
            [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]],
            [[1, 1], [1, 3], [3, 3], [3, 1], [1, 1]],
        ],
    }
    multipolygon = {
        "type": "MultiPolygon",
        "coordinates": [
            [[[10, 0], [11, 0], [11, 1], [10, 1], [10, 0]]],
            [[[12, 0], [13, 0], [13, 1], [12, 1], [12, 0]]],
        ],
    }
    annotations = validate_qupath_geojson(
        {
            "type": "FeatureCollection",
            "features": [
                _feature(polygon_with_hole, "region-1"),
                _feature(multipolygon, "region-2", classification="islands"),
            ],
        }
    )

    result = rasterize_qupath_annotations(
        annotations,
        np.asarray([[0.5, 0.5], [2.0, 2.0], [10.5, 0.5], [11.5, 0.5]]),
        bin_size=1,
        bin_ids=["shell", "hole", "island", "between"],
    )

    first = result[result["instance_id"] == "region-1"].set_index("bin_id")
    assert first.loc["shell", "coverage_fraction"] == pytest.approx(1)
    assert first.loc["shell", "signed_boundary_distance"] == pytest.approx(0.5)
    assert first.loc["hole", "coverage_fraction"] == pytest.approx(0)
    assert first.loc["hole", "signed_boundary_distance"] == pytest.approx(-1)
    second = result[result["instance_id"] == "region-2"].set_index("bin_id")
    assert second.loc["island", "coverage_fraction"] == pytest.approx(1)
    assert second.loc["between", "coverage_fraction"] == pytest.approx(0)
    assert set(result["classification"]) == {"region", "islands"}
    for column in (
        "confidence",
        "completeness",
        "orientation",
        "annotator",
        "review_status",
        "annotation_source",
    ):
        assert result[column].notna().all()

    streamed = iter_rasterized_qupath_annotations(
        annotations,
        np.asarray([[0.5, 0.5], [2.0, 2.0], [10.5, 0.5], [11.5, 0.5]]),
        bin_size=1,
        bin_ids=["shell", "hole", "island", "between"],
    )
    first_streamed = next(streamed)
    second_streamed = next(streamed)
    with pytest.raises(StopIteration):
        next(streamed)
    assert set(first_streamed["instance_id"]) == {"region-1"}
    assert set(second_streamed["instance_id"]) == {"region-2"}
    single = rasterize_qupath_annotation(
        annotations[0],
        np.asarray([[0.5, 0.5], [2.0, 2.0], [10.5, 0.5], [11.5, 0.5]]),
        bin_size=1,
        bin_ids=["shell", "hole", "island", "between"],
    )
    pd.testing.assert_frame_equal(single, first_streamed)

    chunks = list(
        iter_rasterized_qupath_chunks(
            annotations,
            np.asarray([[0.5, 0.5], [2.0, 2.0], [10.5, 0.5], [11.5, 0.5]]),
            bin_size=1,
            bin_ids=["shell", "hole", "island", "between"],
            chunk_size=2,
            include_metadata=False,
        )
    )
    assert len(chunks) == 4
    assert [annotation.instance_id for annotation, _ in chunks] == [
        "region-1",
        "region-1",
        "region-2",
        "region-2",
    ]
    assert all(len(chunk) <= 2 for _, chunk in chunks)
    assert all(
        list(chunk) == ["bin_id", "coverage_fraction", "signed_boundary_distance"]
        for _, chunk in chunks
    )


def test_rasterization_supports_exact_and_affine_rotated_bin_footprints():
    angle = np.deg2rad(45)
    cosine, sine = np.cos(angle), np.sin(angle)
    affine = np.asarray(
        [[cosine, -sine, 10.0], [sine, cosine, 20.0], [0.0, 0.0, 1.0]]
    )
    physical_corners = np.asarray(
        [[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], dtype=float
    )
    image_corners = physical_corners @ affine[:2, :2].T + affine[:2, 2]
    annotation = validate_qupath_geojson(
        {
            "type": "FeatureCollection",
            "features": [
                _feature(
                    {"type": "Polygon", "coordinates": [image_corners.tolist()]},
                    "rotated",
                )
            ],
        }
    )[0]

    _, rotated = next(
        iter_rasterized_qupath_chunks(
            annotation,
            np.asarray([[0.0, 0.0]]),
            bin_size=2,
            bin_to_image_affine=affine,
            include_metadata=False,
        )
    )
    assert rotated.loc[0, "coverage_fraction"] == pytest.approx(1.0)

    triangle = Polygon([(0, 0), (2, 0), (0, 2)])
    triangle_annotation = validate_qupath_geojson(
        {
            "type": "FeatureCollection",
            "features": [
                _feature(
                    {
                        "type": "Polygon",
                        "coordinates": [[list(point) for point in triangle.exterior.coords]],
                    },
                    "triangle",
                )
            ],
        }
    )[0]
    exact = rasterize_qupath_annotation(
        triangle_annotation,
        bin_polygons=[triangle],
        include_metadata=False,
    )
    assert exact.loc[0, "coverage_fraction"] == pytest.approx(1.0)


def test_qupath_validation_rejects_invalid_polygon_and_missing_contract_metadata():
    feature = _feature(
        {
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 1], [0, 1], [1, 0], [0, 0]]],
        },
        "invalid",
    )
    with pytest.raises(ValueError, match="invalid geometry"):
        validate_qupath_geojson({"type": "FeatureCollection", "features": [feature]})

    feature = _feature(
        {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
        "missing",
    )
    del feature["properties"]["annotator"]
    with pytest.raises(ValueError, match="missing metadata"):
        validate_qupath_geojson({"type": "FeatureCollection", "features": [feature]})


def test_qupath_preserves_categorical_confidence():
    feature = _feature(
        {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
        "categorical",
    )
    feature["properties"]["confidence"] = "high"
    annotation = validate_qupath_geojson(
        {"type": "FeatureCollection", "features": [feature]}
    )[0]
    assert annotation.confidence == "high"
