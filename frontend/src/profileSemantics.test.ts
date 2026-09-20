import { describe, expect, it } from "vitest";
import type { Feature, FeatureCollection, Polygon } from "geojson";
import {
  advanceTypeCommand,
  applyProfileClassification,
  expandProfileUnitIds,
  fullyContains,
  profileCellsInsideLasso,
  reconcileCellNucleusGeoJson
} from "./profileSemantics";

function polygon(x0: number, y0: number, x1: number, y1: number): Polygon {
  return {
    type: "Polygon",
    coordinates: [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
  };
}

function annotation(
  id: string,
  kind: "Cell" | "Nucleus" | "Type region",
  geometry: Polygon,
  cellType: string | null = null,
  candidates: string[] = []
): Feature<Polygon> {
  return {
    type: "Feature",
    id,
    geometry,
    properties: {
      instance_id: id,
      annotation_kind: kind,
      cell_type: cellType,
      cell_type_candidates: candidates,
      parent_cell_id: null
    }
  };
}

function collection(...features: Feature<Polygon>[]): FeatureCollection {
  return { type: "FeatureCollection", features };
}

describe("cell/nucleus geometry semantics", () => {
  it("requires full containment rather than overlap", () => {
    expect(fullyContains(polygon(0, 0, 10, 10), polygon(2, 2, 4, 4))).toBe(true);
    expect(fullyContains(polygon(0, 0, 10, 10), polygon(8, 8, 12, 12))).toBe(false);
  });

  it("pairs every nucleus to the best overlapping cell with a stable tie break", () => {
    const result = reconcileCellNucleusGeoJson(collection(
      annotation("cell-z", "Cell", polygon(0, 0, 10, 10), "B", ["C"]),
      annotation("cell-a", "Cell", polygon(1, 1, 9, 9), "A"),
      annotation("cell-b", "Cell", polygon(1, 1, 9, 9), "B"),
      annotation("nucleus-1", "Nucleus", polygon(2, 2, 3, 3), "wrong", ["wrong"]),
      annotation("nucleus-2", "Nucleus", polygon(20, 20, 21, 21), "wrong")
    ));
    expect(result.geojson.features[3].properties).toMatchObject({
      parent_cell_id: "cell-a",
      cell_type: "A",
      cell_type_candidates: []
    });
    expect(result.geojson.features[4].properties).toMatchObject({
      parent_cell_id: null,
      cell_type: "wrong",
      cell_type_candidates: []
    });
    expect(result.diagnostics[0]).toEqual({
      code: "multiple_containing_cells",
      nucleus_id: "nucleus-1",
      parent_cell_id: "cell-a",
      containing_cell_ids: ["cell-a", "cell-b", "cell-z"]
    });
  });

  it("pairs at 80 percent nucleus overlap but not below it", () => {
    const result = reconcileCellNucleusGeoJson(collection(
      annotation("cell-80", "Cell", polygon(0, 0, 10, 2), "At threshold"),
      annotation("nucleus-80", "Nucleus", polygon(2, 0, 12, 1)),
      annotation("cell-79", "Cell", polygon(20, 0, 30, 2), "Below threshold"),
      annotation("nucleus-79", "Nucleus", polygon(22.1, 0, 32.1, 1))
    ));

    expect(result.geojson.features[1].properties?.parent_cell_id).toBe("cell-80");
    expect(result.geojson.features[3].properties?.parent_cell_id).toBeNull();
  });

  it("expands cell and paired-nucleus requests to complete biological units", () => {
    const reconciled = reconcileCellNucleusGeoJson(collection(
      annotation("cell", "Cell", polygon(0, 0, 10, 10)),
      annotation("n1", "Nucleus", polygon(1, 1, 2, 2)),
      annotation("n2", "Nucleus", polygon(3, 3, 4, 4)),
      annotation("standalone", "Nucleus", polygon(20, 20, 21, 21))
    )).geojson;
    expect(expandProfileUnitIds(reconciled, ["n1"])).toEqual(["cell", "n1", "n2"]);
    expect(expandProfileUnitIds(reconciled, ["standalone"])).toEqual(["standalone"]);
  });

  it("lasso-selects only fully contained cells", () => {
    const data = collection(
      annotation("inside", "Cell", polygon(1, 1, 2, 2)),
      annotation("crossing", "Cell", polygon(9, 9, 11, 11)),
      annotation("nucleus", "Nucleus", polygon(3, 3, 4, 4))
    );
    expect(profileCellsInsideLasso(data, polygon(0, 0, 10, 10))).toEqual(["inside"]);
  });
});

describe("cell/nucleus classification semantics", () => {
  it("preserves region typing without propagating to contained nuclei or grouping them", () => {
    const data = collection(
      annotation("area", "Type region", polygon(0, 0, 10, 10), "Hepatocytes"),
      annotation("nucleus", "Nucleus", polygon(1, 1, 2, 2), "Unknown")
    );
    const typed = applyProfileClassification(data, ["area"], {type: "primary", value: "New"}).geojson;
    expect(typed.features[0].properties?.cell_type).toBe("New");
    expect(typed.features[1].properties).toMatchObject({parent_cell_id: null, cell_type: "Unknown"});
    expect(expandProfileUnitIds(typed, ["area"])).toEqual(["area"]);
    typed.features[0].properties!.annotation_kind = "Cell";
    const linked = reconcileCellNucleusGeoJson(typed).geojson;
    expect(linked.features[1].properties?.parent_cell_id).toBe("area");
    linked.features[0].properties!.annotation_kind = "Type region";
    const detached = reconcileCellNucleusGeoJson(linked).geojson;
    expect(detached.features[1].properties?.parent_cell_id).toBeNull();
    expect(detached.features[0].properties?.cell_type).toBe("New");
  });
  it("syncs a cell and all nuclei while preserving primary/candidate exclusivity", () => {
    const data = reconcileCellNucleusGeoJson(collection(
      annotation("cell", "Cell", polygon(0, 0, 10, 10), "Old", ["New", "Other"]),
      annotation("n1", "Nucleus", polygon(1, 1, 2, 2)),
      annotation("standalone", "Nucleus", polygon(20, 20, 21, 21))
    )).geojson;
    const primary = applyProfileClassification(data, ["n1", "standalone"], { type: "primary", value: "New" });
    expect(primary.geojson.features[0].properties).toMatchObject({ cell_type: "New", cell_type_candidates: ["Other"] });
    expect(primary.geojson.features[1].properties).toMatchObject({ cell_type: "New", cell_type_candidates: ["Other"] });
    expect(primary.geojson.features[2].properties).toMatchObject({ cell_type: "New", cell_type_candidates: [] });

    const candidate = applyProfileClassification(primary.geojson, ["cell"], { type: "candidate", value: "Maybe" });
    expect(candidate.geojson.features[0].properties?.cell_type_candidates).toEqual(["Other", "Maybe"]);
    expect(candidate.geojson.features[1].properties?.cell_type_candidates).toEqual(["Other", "Maybe"]);
  });

  it("makes a mixed bulk candidate toggle converge", () => {
    const data = collection(
      annotation("first", "Cell", polygon(0, 0, 4, 4), null, ["Maybe"]),
      annotation("second", "Cell", polygon(5, 0, 9, 4))
    );

    const added = applyProfileClassification(data, ["first", "second"], {
      type: "candidate",
      value: "Maybe"
    });
    expect(added.geojson.features.map((feature) => feature.properties?.cell_type_candidates)).toEqual([
      ["Maybe"],
      ["Maybe"]
    ]);

    const removed = applyProfileClassification(added.geojson, ["first", "second"], {
      type: "candidate",
      value: "Maybe"
    });
    expect(removed.geojson.features.map((feature) => feature.properties?.cell_type_candidates)).toEqual([
      [],
      []
    ]);
  });
});

describe("type command parsing", () => {
  it("accepts multi-digit one-based indexes and zero clear commands", () => {
    let command = { candidate: false, digits: "" };
    command = advanceTypeCommand(command, "1", 20).command!;
    command = advanceTypeCommand(command, "2", 20).command!;
    expect(advanceTypeCommand(command, "Enter", 20)).toEqual({ command: null, value: 11 });
    expect(advanceTypeCommand({ candidate: false, digits: "" }, "0", 20)).toEqual({ command: null, value: null });
    expect(advanceTypeCommand({ candidate: true, digits: "0" }, "Enter", 20)).toEqual({ command: null, value: null });
    expect(advanceTypeCommand({ candidate: false, digits: "21" }, "Enter", 20)).toEqual({ command: null, value: undefined });
  });
});
