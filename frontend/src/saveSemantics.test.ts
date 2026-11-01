import { describe, expect, it } from "vitest";
import { savedGroupNeedsRehydration } from "./saveSemantics";

describe("save response rehydration", () => {
  it("ignores key order and never replaces a feature during an active modification", () => {
    const current = { type: "Feature", geometry: { type: "Point", coordinates: [1, 2] }, id: "a" };
    const reordered = { id: "a", geometry: { coordinates: [1, 2], type: "Point" }, type: "Feature" };
    const normalized = { ...reordered, properties: { normalized: true } };

    expect(savedGroupNeedsRehydration(current, reordered, true, false)).toBe(false);
    expect(savedGroupNeedsRehydration(current, normalized, true, true)).toBe(false);
    expect(savedGroupNeedsRehydration(current, normalized, true, false)).toBe(true);
    expect(savedGroupNeedsRehydration(current, normalized, false, false)).toBe(false);
  });

  it("does not reload a group whose saved copy differs only in feature order", () => {
    const a = { type: "Feature", id: "a", geometry: null, properties: { cell_type: "T" } };
    const b = { type: "Feature", id: "b", geometry: null, properties: {} };
    const local = { type: "FeatureCollection", features: [b, a] };

    expect(savedGroupNeedsRehydration(local, { type: "FeatureCollection", features: [a, b] }, true, false)).toBe(false);
    expect(savedGroupNeedsRehydration(
      local,
      { type: "FeatureCollection", features: [{ ...a, properties: { cell_type: "B" } }, b] },
      true,
      false
    )).toBe(true);
  });
});
