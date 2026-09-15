from __future__ import annotations

import json
import subprocess
import sys

import pytest
from shapely.geometry import (
    LineString,
    MultiLineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
)

from bruegel import (
    Annotation,
    AnnotationField,
    AnnotationSession,
    PolygonAnnotation,
    VectorAnnotation,
    annotations_to_geojson,
    read_annotations_geojson,
    validate_annotations_geojson,
    write_annotations_geojson,
)


def test_annotation_api_does_not_import_unrelated_image_modules() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, bruegel; "
                "assert bruegel.annotations.normalize_polygon_annotations; "
                "from bruegel import normalize_polygon_annotations; "
                "assert normalize_polygon_annotations.__module__ == 'bruegel.annotations'; "
                "assert 'bruegel.pyramid' not in sys.modules; "
                "assert 'bruegel.spatial_report' not in sys.modules; "
                "assert len(dir(bruegel)) == len(set(dir(bruegel)))"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("geometry_type", "geometry"),
    [
        ("point", Point(1.25, 2.5)),
        ("point", MultiPoint([(1.25, 2.5), (3.75, 4.5)])),
        ("path", LineString([(0.0, 1.0), (2.5, 3.0), (4.0, 2.0)])),
        (
            "path",
            MultiLineString([[(0.0, 1.0), (2.5, 3.0)], [(4.0, 2.0), (5.0, 6.0)]]),
        ),
        (
            "polygon",
            Polygon(
                [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)],
                holes=[[(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 1.0)]],
            ),
        ),
        (
            "polygon",
            MultiPolygon(
                [
                    Polygon([(0.0, 0.0), (2.0, 0.0), (1.0, 2.0)]),
                    Polygon([(4.0, 4.0), (6.0, 4.0), (5.0, 6.0)]),
                ]
            ),
        ),
    ],
    ids=["point", "multipoint", "path", "multipath", "polygon", "multipolygon"],
)
def test_vector_geometry_geojson_round_trip_is_exact(tmp_path, geometry_type, geometry):
    annotation = VectorAnnotation(geometry, f"{geometry_type}-1", {"label": geometry_type})
    path = tmp_path / f"{geometry_type}.geojson"

    write_annotations_geojson([annotation], path, geometry_types=geometry_type)
    restored = read_annotations_geojson(path, geometry_types=(geometry_type,))

    assert len(restored) == 1
    assert type(restored[0].geometry) is type(geometry)
    assert restored[0].geometry.equals_exact(geometry, tolerance=0)
    assert restored[0].properties == annotation.properties


def test_annotation_aliases_remain_construction_compatible():
    polygon = Polygon([(0, 0), (2, 0), (1, 2)])

    assert Annotation is VectorAnnotation
    assert PolygonAnnotation is VectorAnnotation
    assert PolygonAnnotation(polygon, "polygon-1", {}).geometry.equals_exact(polygon, tolerance=0)


def test_geometry_type_contract_defaults_to_polygon_and_is_threaded_through_session(tmp_path):
    point = VectorAnnotation(Point(1, 2), "point-1", {})
    with pytest.raises(ValueError, match="geometry type 'point' is not allowed"):
        annotations_to_geojson([point])

    point_payload = annotations_to_geojson([point], geometry_types="point")
    with pytest.raises(ValueError, match="geometry type 'point' is not allowed"):
        validate_annotations_geojson(point_payload)
    assert validate_annotations_geojson(point_payload, geometry_types=("point",))[0] == point

    session_path = tmp_path / "vectors.geojson"
    fields = [
        AnnotationField(
            "review_status",
            str,
            choices=("draft", "reviewed"),
            default="draft",
            required=True,
        )
    ]
    session = AnnotationSession(
        session_path,
        fields=fields,
        mode="landmark",
        source="sample-1",
        geometry_types=("point", "path"),
    )
    session.add(Point(3, 4), instance_id="point-2")
    session.add(
        LineString([(0, 0), (2, 1)]),
        {"review_status": "reviewed"},
        instance_id="path-1",
    )
    with pytest.raises(ValueError, match="geometry type 'polygon' is not allowed"):
        session.add(Polygon([(0, 0), (2, 0), (1, 2)]))

    reloaded = AnnotationSession.load(
        session_path,
        fields=fields,
        mode="landmark",
        source="sample-1",
        geometry_types=("point", "path"),
    )
    assert [annotation.instance_id for annotation in reloaded.annotations] == [
        "path-1",
        "point-2",
    ]

    reviewed_path = tmp_path / "reviewed.geojson"
    reloaded.export_reviewed(reviewed_path)
    reviewed = read_annotations_geojson(
        reviewed_path,
        fields=fields,
        fixed_properties={"mode": "landmark", "source": "sample-1"},
        geometry_types=("point", "path"),
    )
    assert [annotation.instance_id for annotation in reviewed] == ["path-1"]


@pytest.mark.parametrize(
    "geometry",
    [
        Point(),
        Point(float("nan"), 1),
        LineString([(0, 0), (0, 0)]),
        Polygon([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)]),
    ],
    ids=["empty", "non-finite", "zero-length-path", "invalid-polygon"],
)
def test_vector_annotation_rejects_invalid_geometry(geometry):
    with pytest.raises(ValueError):
        VectorAnnotation(geometry, "invalid", {})


def test_annotation_field_numeric_constraints_are_validated_and_enforced(tmp_path):
    confidence = AnnotationField(
        "confidence",
        float,
        default=0.5,
        minimum=0.0,
        maximum=1.0,
        required=True,
    )
    count = AnnotationField("count", int, minimum=1, maximum=3)
    session = AnnotationSession(
        tmp_path / "bounded.geojson",
        fields=[confidence, count],
        mode="review",
        source="sample-1",
    )
    annotation = session.add(
        Polygon([(0, 0), (2, 0), (1, 2)]),
        {"count": 2},
        instance_id="polygon-1",
    )

    with pytest.raises(ValueError, match="at least 0.0"):
        session.update_metadata(annotation.instance_id, {"confidence": -0.01})
    with pytest.raises(ValueError, match="at most 3"):
        session.update_metadata(annotation.instance_id, {"count": 4})

    with pytest.raises(ValueError, match="minimum must not exceed maximum"):
        AnnotationField("score", float, minimum=2, maximum=1)
    with pytest.raises(ValueError, match="requires an int or float field"):
        AnnotationField("label", str, minimum=0)
    with pytest.raises(ValueError, match="at most 1.0"):
        AnnotationField("score", float, default=1.5, maximum=1.0)
    with pytest.raises(ValueError, match="at most 1"):
        AnnotationField("score", int, choices=(0, 2), maximum=1)

    payload = json.loads((tmp_path / "bounded.geojson").read_text())
    payload["features"][0]["properties"]["confidence"] = 2.0
    with pytest.raises(ValueError, match="at most 1.0"):
        validate_annotations_geojson(
            payload,
            fields=[confidence, count],
            fixed_properties={"mode": "review", "source": "sample-1"},
        )


def test_multiple_annotation_field_validates_elements_and_round_trips(tmp_path):
    field = AnnotationField(
        "candidates",
        str,
        choices=("alpha", "beta"),
        default=[],
        required=True,
        multiple=True,
    )
    annotation = VectorAnnotation(
        Polygon([(0, 0), (2, 0), (1, 2)]),
        "polygon-1",
        {"candidates": ["beta", "alpha"]},
    )
    path = tmp_path / "multiple.geojson"

    write_annotations_geojson([annotation], path, fields=[field])
    restored = read_annotations_geojson(path, fields=[field])
    assert restored[0].properties["candidates"] == ["beta", "alpha"]

    payload = json.loads(path.read_text())
    payload["features"][0]["properties"]["candidates"] = ["alpha", "alpha"]
    with pytest.raises(ValueError, match="must not contain duplicates"):
        validate_annotations_geojson(payload, fields=[field])
    payload["features"][0]["properties"]["candidates"] = "alpha"
    with pytest.raises(TypeError, match="must be an array"):
        validate_annotations_geojson(payload, fields=[field])
    payload["features"][0]["properties"]["candidates"] = ["unknown"]
    with pytest.raises(ValueError, match="must be one of"):
        validate_annotations_geojson(payload, fields=[field])
    payload["features"][0]["properties"]["candidates"] = []
    with pytest.raises(ValueError, match="required property 'candidates' is incomplete"):
        validate_annotations_geojson(payload, fields=[field])
    assert validate_annotations_geojson(payload, fields=[field], require_complete=False)
