"""Transcripts as puncta (transcript_index.py): every transcript kept and found by tile and gene,
zoomed out sampled per gene with how many of how many, all of them at once sampled per tile;
the server's tiles and the picture of a view."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from bruegel import transcript_index as ti
from bruegel import view
from bruegel._zarr import create_array, open_group_v2
from bruegel.annotation_projects import project_from_config
from bruegel.annotation_server import create_annotation_app

SIDE = 2048  # project pixels: 4 x 4 tiles at level 0, 3 levels


def _table(path: Path) -> pd.DataFrame:
    """Alpha everywhere (2,000), Beta in the left half (300), Rare at one spot (3); x, y in µm,
    0.5 µm a pixel; planes 0 to 3."""
    rng = np.random.default_rng(0)
    parts = []
    for gene, n, x_hi in (("Alpha", 2000, SIDE), ("Beta", 300, SIDE / 2)):
        parts.append(pd.DataFrame({"x": rng.uniform(0, x_hi, n) / 2, "y": rng.uniform(0, SIDE, n) / 2,
                                   "z": rng.integers(0, 4, n).astype(float), "gene": gene}))
    parts.append(pd.DataFrame({"x": [100.0, 100.5, 101.0], "y": [100.0] * 3, "z": [1.0] * 3,
                               "gene": "Rare"}))
    table = pd.concat(parts, ignore_index=True)
    table.to_parquet(path, row_group_size=500)
    return table


@pytest.fixture
def index(tmp_path):
    table = _table(tmp_path / "t.parquet")
    about = ti.build_transcript_index(tmp_path / "t.parquet", tmp_path / "index", x="x", y="y",
                                      z="z", gene="gene", transform_xy=(2, 2, 0, 0),
                                      extent_xy=(SIDE, SIDE))
    return table, about, ti.open_index(tmp_path / "index")


def test_every_transcript_is_found_by_tile_and_gene(index):
    table, about, ix = index
    assert about["transcripts"] == len(table) and about["genes"] == 3
    assert ix.names == ["Alpha", "Beta", "Rare"] and about["levels"] == 3
    assert about["planes"] == [0.0, 1.0, 2.0, 3.0]
    beta = ix.find("beta")
    got = [ix.tile(0, tx, ty, [beta]) for ty in range(4) for tx in range(4)]
    assert sum(len(p.x) for p in got) == 300
    xs = np.concatenate([p.x for p in got])
    assert xs.max() < SIDE / 2 and (np.concatenate([p.gene for p in got]) == beta).all()
    # all of a level-0 tile: every gene there
    all_tiles = [ix.tile(0, tx, ty, None) for ty in range(4) for tx in range(4)]
    assert sum(len(p.x) for p in all_tiles) == len(table)
    rare = ix.tile(0, 0, 0, [ix.find("Rare")])
    assert np.allclose(sorted(rare.x), [200, 201, 202]) and rare.counts[ix.find("Rare")] == (3, 3)
    # planes
    only = ix.tile(0, 0, 0, [beta], zrange=(1, 1))
    assert len(only.x) and (only.z == 1).all()
    assert ix.search("b") == [beta] and ix.search("")[:1] == [ix.find("Alpha")]


def test_zoomed_out_a_gene_is_sampled_and_says_how_much(index, monkeypatch):
    _, _, ix = index
    monkeypatch.setattr(ti, "GENE_CAP", 100)
    alpha, rare = ix.find("Alpha"), ix.find("Rare")
    top = ix.tile(2, 0, 0, [alpha, rare])  # one tile: the whole section
    shown, total = top.counts[alpha]
    assert total == 2000 and 80 <= shown <= 120  # a share of each run, rounded at random
    assert top.counts[rare] == (3, 3)  # a rare gene keeps all its puncta
    assert (top.gene == rare).sum() == 3
    # the sample is spread over the section, not one corner
    a = top.x[top.gene == alpha]
    assert a.min() < SIDE / 4 and a.max() > 3 * SIDE / 4


def _hot(path: Path) -> None:
    """Hot: 4,000 in one 512-pixel corner (a vein), 1,600 spread over the rest; 0.5 µm a
    pixel."""
    rng = np.random.default_rng(1)
    spot = pd.DataFrame({"x": rng.uniform(0, 512, 4000) / 2, "y": rng.uniform(0, 512, 4000) / 2})
    rest = pd.DataFrame({"x": rng.uniform(0, SIDE, 6000) / 2, "y": rng.uniform(0, SIDE, 6000) / 2})
    rest = rest[(rest.x >= 256) | (rest.y >= 256)].iloc[:1600]
    table = pd.concat([spot, rest], ignore_index=True)
    table["gene"] = "Hot"
    table.to_parquet(path)


def test_every_tile_of_a_level_shows_the_same_share(tmp_path, monkeypatch):
    """A gene denser in one tile shows the same share of it in every tile of a level, so the
    tiles meet without an edge; rounding each run up would draw sparse corners denser."""
    monkeypatch.setattr(ti, "GENE_CAP", 400)
    _hot(tmp_path / "t.parquet")
    ti.build_transcript_index(tmp_path / "t.parquet", tmp_path / "index", x="x", y="y",
                              gene="gene", transform_xy=(2, 2, 0, 0), extent_xy=(SIDE, SIDE))
    ix = ti.TranscriptIndex(tmp_path / "index")
    hot = ix.find("Hot")
    tiles = [ix.tile(1, tx, ty, [hot]).counts[hot] for ty in range(2) for tx in range(2)]
    densest = max(total for _, total in tiles)
    assert ix.share(hot, 1) == pytest.approx(400 / densest)
    for shown, total in tiles:  # the hot corner's tile and the quiet ones alike
        assert shown == pytest.approx(total * ix.share(hot, 1), abs=0.25 * total ** 0.5 + 4)
    # every transcript at full resolution, a coarser level a subset of a finer one
    assert ix.share(hot, 0) == 1.0 and ix.share(hot, 2) <= ix.share(hot, 1)
    # all transcripts: the same stride everywhere
    monkeypatch.setattr(ti, "ALL_CAP", 300)
    ix = ti.TranscriptIndex(tmp_path / "index")
    step = ix.step(1)
    for ty in range(2):
        for tx in range(2):
            shown, held = ix.tile(1, tx, ty, None).shown_of
            assert shown == pytest.approx(held / step, abs=0.25 * (held / step) ** 0.5 + 4)


def test_all_transcripts_zoomed_out_are_a_sample(tmp_path, monkeypatch):
    monkeypatch.setattr(ti, "ALL_CAP", 50)
    _table(tmp_path / "t.parquet")
    ti.build_transcript_index(tmp_path / "t.parquet", tmp_path / "index", x="x", y="y",
                              gene="gene", transform_xy=(2, 2, 0, 0), extent_xy=(SIDE, SIDE))
    ix = ti.TranscriptIndex(tmp_path / "index")
    top = ix.tile(2, 0, 0, None)
    assert 40 <= len(top.x) <= 60 and top.shown_of == (len(top.x), 2303)
    assert set(top.gene.tolist()) >= {ix.find("Alpha"), ix.find("Beta")}
    assert len(ix.tile(0, 0, 0, None).x) == ix.held_in(0, 0, 0)  # every one at level 0


def _scored(path: Path) -> pd.DataFrame:
    """Gene A (10 barcodes' worth: A0..A9) and two blank barcodes; the decoder's score from 0.9
    to 1. Blanks score low: the stricter the score, the fewer are misidentified."""
    rng = np.random.default_rng(2)
    parts = []
    for i in range(10):
        parts.append(pd.DataFrame({"gene": f"A{i}", "score": rng.uniform(0.9, 1.0, 1000)}))
    for i in range(2):
        parts.append(pd.DataFrame({"gene": f"Blank-{i}", "score": rng.uniform(0.9, 0.95, 50)}))
    table = pd.concat(parts, ignore_index=True)
    table["x"] = rng.uniform(0, SIDE, len(table)) / 2
    table["y"] = rng.uniform(0, SIDE, len(table)) / 2
    table.to_parquet(path)
    return table


def test_transcripts_at_or_above_a_certainty(tmp_path):
    table = _scored(tmp_path / "t.parquet")
    about = ti.build_transcript_index(tmp_path / "t.parquet", tmp_path / "index", x="x", y="y",
                                      gene="gene", score="score", transform_xy=(2, 2, 0, 0),
                                      extent_xy=(SIDE, SIDE))
    ix = ti.TranscriptIndex(tmp_path / "index")
    # all of them: 50 a blank barcode, 1,000 a gene's: 5% likely misidentified
    choices = ti.certainty_choices(about)
    assert choices[0] == {"score": None, "kept": 1.0, "misidentified": pytest.approx(0.05)}
    assert len(choices) == 1 + len(ti.MISIDENTIFIED) - 1  # 4% down to 0.25%
    assert all(c["misidentified"] <= t for c, t in zip(choices[1:], ti.MISIDENTIFIED[1:]))
    assert [c["score"] for c in choices[1:]] == sorted(c["score"] for c in choices[1:])
    strict = choices[-1]  # the blanks all score below 0.95: about half the genes' are kept
    assert 0.945 <= strict["score"] <= 0.951 and strict["kept"] == pytest.approx(0.5, abs=0.05)
    # a tile at full resolution: those at or above the score, counted as shown
    a0 = ix.find("A0")
    every = [ix.tile(0, tx, ty, [a0], score=0.97) for ty in range(4) for tx in range(4)]
    kept = int((table[table.gene == "A0"].score >= 0.97).sum())
    assert sum(len(p.x) for p in every) == kept
    assert sum(p.counts[a0][0] for p in every if a0 in p.counts) == kept
    assert sum(p.counts[a0][1] for p in every if a0 in p.counts) == 1000
    all_ = ix.tile(2, 0, 0, None, score=0.96)
    assert all_.shown_of[1] == len(table) and all_.shown_of[0] == len(all_.x) < len(table)
    # an index without scores offers no choice and ignores one
    _table(tmp_path / "plain.parquet")
    plain = ti.build_transcript_index(tmp_path / "plain.parquet", tmp_path / "plain", x="x",
                                      y="y", gene="gene", transform_xy=(2, 2, 0, 0))
    assert ti.certainty_choices(plain) == []
    p = ti.TranscriptIndex(tmp_path / "plain")
    assert len(p.tile(0, 0, 0, None, score=0.99).x) == p.held_in(0, 0, 0)


def _project(tmp_path: Path, genes: list[dict] | None = None):
    _table(tmp_path / "t.parquet")
    root = tmp_path / "section"
    ti.build_transcript_index(tmp_path / "t.parquet", root / "transcripts", x="x", y="y",
                              z="z", gene="gene", transform_xy=(2, 2, 0, 0),
                              extent_xy=(SIDE, SIDE))
    raster = open_group_v2(str(root / "image.zarr"))
    create_array(raster, "0", data=np.zeros((3, 64, 64), dtype=np.uint8), chunks=(3, 64, 64))
    raster.attrs["multiscales"] = [{"version": "0.4", "axes": [
        {"name": "c", "type": "channel"}, {"name": "y", "type": "space"},
        {"name": "x", "type": "space"}], "datasets": [{"path": "0"}]}]
    return project_from_config({
        "project_id": "p", "title": "P", "dataset_id": "p", "output_path": ".",
        "coordinate_extent": [0.0, 0.0, float(SIDE), float(SIDE)],
        "rasters": [{"raster_id": "image", "path": "image.zarr"}],
        "transcripts": [{"layer_id": "puncta", "label": "Transcripts",
                         "index_path": "transcripts",
                         "genes": genes if genes is not None else
                         [{"name": "Beta", "color": "#ff0000", "size": 4},
                          {"name": "Nope", "color": "#00ff00"}]}],
    }, root)


def _client(project) -> TestClient:
    class Catalog:
        def get(self, project_id):
            return project

        def refresh(self):
            pass

        def __iter__(self):
            return iter([project])

    return TestClient(create_annotation_app(catalog=Catalog()))


def test_the_server_describes_and_sends_tiles(tmp_path):
    client = _client(_project(tmp_path))
    layer = client.get("/api/v1/annotations/p").json()["transcripts"][0]
    assert layer["available"] and layer["transcripts"] == 2303 and layer["genes_count"] == 3
    assert [g["gene"]["name"] for g in layer["genes"]] == ["Beta"]
    assert layer["diagnostics"] == ["no gene 'Nope' in this layer"]
    url = layer["tile_url"].replace("{level}", "0").replace("{x}", "0").replace("{y}", "0")
    r = client.get(f"{url}&genes=1")
    assert r.status_code == 200
    body = r.content
    n = int.from_bytes(body[:4], "little")
    import json

    head = json.loads(body[4:4 + n])
    at = 4 + n
    x = np.frombuffer(body, "<f4", head["n"], at)
    gene = np.frombuffer(body, "<u2", head["n"], at + 12 * head["n"])
    assert head["n"] > 0 and (gene == 1).all() and x.max() < 512
    assert head["counts"]["1"][0] == head["n"]
    assert client.get(f"{url}&genes=x").status_code == 422
    assert client.get(f"{url}&genes=1&smin=2").status_code == 422
    assert layer["certainty"] == [] and "-s2" in layer["tile_url"]
    assert client.get(layer["tile_url"].replace("{level}", "9").replace("{x}", "0")
                      .replace("{y}", "0")).status_code == 404
    found = client.get(layer["search_url"], params={"q": "al"}).json()["features"]
    assert [f["feature_symbol"] for f in found] == ["Alpha"]
    assert client.get(layer["names_url"]).json() == ["Alpha", "Beta", "Rare"]


def test_a_view_draws_the_puncta(tmp_path):
    project = _project(tmp_path, genes=[{"name": "Rare", "color": "#ff0000", "size": 6}])
    picture = view.render(project, (150, 150, 250, 250), size=200,
                          show=["transcripts:puncta"])
    pixels = np.asarray(picture.image).astype(int)
    assert picture.genes["transcripts:puncta"] == [{"gene": "Rare", "color": "#ff0000"}]
    red = (pixels[..., 0] > 200) & (pixels[..., 1] < 60)
    ys, xs = np.nonzero(red)
    assert len(xs) and 90 < xs.mean() < 120 and 90 < ys.mean() < 110  # around (201, 200)
    Image.fromarray(pixels.astype(np.uint8)).save(io.BytesIO(), "PNG")


def test_built_in_bands_the_index_is_the_same(tmp_path):
    """A large section is sorted a band of tile rows at a time; the bands change nothing."""
    _table(tmp_path / "t.parquet")
    import pyarrow.parquet as pq

    table = pq.read_table(tmp_path / "t.parquet").to_pandas()

    def batches():
        for part in np.array_split(table, 7):
            codes, names = pd.factorize(part.gene)
            yield ti.TranscriptBatch(x=part.x.to_numpy(), y=part.y.to_numpy(), gene=codes,
                                     names=list(names), z=part.z.to_numpy())

    one = ti.build_transcript_index_from(batches(), tmp_path / "one", transform_xy=(2, 2, 0, 0),
                                         extent_xy=(SIDE, SIDE), has_z=True, band_rows=100)
    many = ti.build_transcript_index_from(batches(), tmp_path / "many", transform_xy=(2, 2, 0, 0),
                                          extent_xy=(SIDE, SIDE), has_z=True, band_rows=1)
    assert {k: v for k, v in one.items() if k != "seconds"} == \
        {k: v for k, v in many.items() if k != "seconds"}
    a, b = ti.TranscriptIndex(tmp_path / "one"), ti.TranscriptIndex(tmp_path / "many")
    assert a.names == b.names and a.totals.tolist() == b.totals.tolist()
    for ty in range(4):
        for tx in range(4):
            pa_, pb = a.tile(0, tx, ty, None), b.tile(0, tx, ty, None)
            assert sorted(zip(pa_.x, pa_.y, pa_.gene)) == sorted(zip(pb.x, pb.y, pb.gene))
    assert not (tmp_path / "many.part").exists()



def test_a_section_is_annotated_with_its_transcripts_as_a_field(tmp_path):
    """A transcript index as a transcript overlay (a whole section annotated as a field is):
    genes found and drawn by tile, a drawn shape's top genes, a gene in cells and a cell's
    suggested type, each read from the transcripts where the tile or the shape is."""
    table = _table(tmp_path / "check.parquet")
    project = _project(tmp_path)
    config = project.config.model_dump(mode="json", exclude_none=True)
    config["overlays"] = [{"overlay_id": "genes", "label": "Transcripts", "path": "transcripts",
                           "format": "transcript_index", "semantic_type": "transcripts",
                           "category_column": "gene"}]
    config["groups"] = [{"group_id": "annotations", "geometry_types": ["polygon"],
                         "editable": True, "draft_path": "draft.geojson",
                         "export_path": "export.geojson", "fields": [
                             {"name": "annotation_kind", "value_type": "str",
                              "choices": ["Cell", "Nucleus"], "required": True},
                             {"name": "cell_type", "value_type": "str",
                              "choices": ["Rare cell", "Beta cell"]},
                             {"name": "cell_type_candidates", "value_type": "str",
                              "choices_from": "cell_type", "multiple": True},
                             {"name": "parent_cell_id", "value_type": "str"}]}]
    config["annotation_profile"] = {"type": "cell_nucleus", "group_id": "annotations"}
    client = _client(project_from_config(config, tmp_path / "section"))
    about = client.get("/api/v1/annotations/p").json()
    overlay = about["overlays"][0]
    client.headers["X-Bruegel-CSRF"] = about["csrf_token"]
    found = client.get(overlay["category_search_url"], params={"q": "a"}).json()["categories"]
    assert [(c["name"], c["count"]) for c in found][:2] == [("Alpha", 2000), ("Beta", 300)]
    tile = overlay["category_tile_url"].replace("{z}", "2").replace("{x}", "0") \
        .replace("{y}", "0")
    assert client.get(tile, params={"gene": "Rare", "color": "#ff0000", "size": 4}) \
        .status_code == 200
    square = {"type": "Polygon", "coordinates": [[[190, 190], [210, 190], [210, 210],
                                                   [190, 210], [190, 190]]]}
    r = client.post(overlay["transcript_enrichment_url"], json={
        "target": {"annotation_id": "a", "geometry": square}, "reference_mode": "field"})
    assert r.status_code == 200, r.text
    assert r.json()["features"][0]["feature"] == "Rare"
    inside = table[(table.x * 2).between(190, 210) & (table.y * 2).between(190, 210)]
    assert r.json()["target_total"] == len(inside)
    r = client.post(overlay["cell_density_url"], json={
        "feature": "Rare", "cells": [{"annotation_id": "a", "geometry": square}]})
    assert r.status_code == 200 and r.json()["cells"][0]["count"] == 3
    cell = {"type": "Feature", "id": "c", "geometry": square,
            "properties": {"instance_id": "c", "annotation_kind": "Cell"}}
    r = client.post("/api/v1/annotations/p/assistance", json={
        "group_id": "annotations", "overlay_id": "genes",
        "geojson": {"type": "FeatureCollection", "features": [cell]},
        "panel": {"id": "x", "name": "X", "minimum_cell_transcripts": 1,
                  "entries": [{"cell_type": "Rare cell", "positive_genes": ["Rare"]},
                              {"cell_type": "Beta cell", "positive_genes": ["Beta"]}]}})
    assert r.status_code == 200, r.text
    assert r.json()["results"][0]["best_supported_type"] == "Rare cell"


def test_a_sections_transcripts_follow_the_projects_depth(tmp_path):
    """With a depth axis (a field and its z-stack), a section's transcript index steps
    through the depth by its planes: a cell's transcripts at one depth are that depth's."""
    project = _project(tmp_path)
    config = project.config.model_dump(mode="json", exclude_none=True)
    config["overlays"] = [{"overlay_id": "genes", "label": "Transcripts", "path": "transcripts",
                           "format": "transcript_index", "semantic_type": "transcripts",
                           "category_column": "gene"}]
    config["depth_axis"] = {"positions": [0.0, 1.0, 2.0, 3.0], "unit": "µm", "initial": 1,
                            "transcript_edges": [-0.5, 0.5, 1.5, 2.5, 3.5]}
    client = _client(project_from_config(config, tmp_path / "section"))
    overlay = client.get("/api/v1/annotations/p").json()["overlays"][0]
    assert overlay["depth"] is True
    square = {"type": "Polygon", "coordinates": [[[190, 190], [210, 190], [210, 210],
                                                   [190, 210], [190, 190]]]}
    about = client.get("/api/v1/annotations/p").json()
    client.headers["X-Bruegel-CSRF"] = about["csrf_token"]

    def rare(plane: int) -> int:
        r = client.post(overlay["cell_density_url"], params={
            "depth_start": plane, "depth_end": plane}, json={
            "feature": "Rare", "cells": [{"annotation_id": "a", "geometry": square}]})
        assert r.status_code == 200, r.text
        return r.json()["cells"][0]["count"]

    assert (rare(1), rare(0)) == (3, 0)  # the three Rare transcripts lie in plane 1
