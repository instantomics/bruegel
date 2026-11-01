import { describe, expect, it } from "vitest";
import type { Feature, FeatureCollection } from "geojson";
import { applyGroupChanges, groupChanges } from "./groupChanges";

const square = (id: string, kind: string): Feature => ({
  type: "Feature",
  id,
  geometry: { type: "Polygon", coordinates: [[[0, 0], [1, 0], [1, 1], [0, 0]]] },
  properties: { instance_id: id, annotation_kind: kind }
});

describe("change-only saves", () => {
  it("sends only shapes that differ by value and rebuilds the server copy in ID order", () => {
    const base: FeatureCollection = { type: "FeatureCollection", features: [square("a", "Cell"), square("b", "Cell"), square("c", "Cell")] };
    // A rebuilt but identical feature with reordered keys is not a change.
    const rebuiltA = { properties: { annotation_kind: "Cell", instance_id: "a" }, geometry: base.features[0].geometry, id: "a", type: "Feature" } as Feature;
    const local: FeatureCollection = { ...base, features: [square("d", "Nucleus"), rebuiltA, square("b", "Empty")] };

    const changes = groupChanges(base, local);
    expect(changes.upsert.map((feature) => feature.id)).toEqual(["d", "b"]);
    expect(changes.delete).toEqual(["c"]);
    expect(applyGroupChanges(base, changes.upsert, changes.delete).features.map((feature) => feature.id)).toEqual(["a", "b", "d"]);
  });
});
