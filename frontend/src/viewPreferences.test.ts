import { describe, expect, it } from "vitest";
import { normalizeOverlayViewState } from "./viewPreferences";

describe("transcript view preferences", () => {
  it("upgrades saved groups from before visibility and naming controls", () => {
    expect(normalizeOverlayViewState({
      groups: [{
        id: "first",
        color: "#4e79a7",
        size: 4,
        genes: [{ name: "Clec4f", count: 123 }]
      }]
    })).toEqual({
      groups: [{
        id: "first",
        name: "Colour 1",
        color: "#4e79a7",
        size: 4,
        enabled: true,
        genes: [{ name: "Clec4f", count: 123, enabled: true }]
      }]
    });
  });

  it("rejects a gene assigned to more than one color", () => {
    expect(normalizeOverlayViewState({
      groups: [
        { id: "a", color: "#4e79a7", size: 4, genes: [{ name: "Lrat", count: 2 }] },
        { id: "b", color: "#f28e2b", size: 4, genes: [{ name: "Lrat", count: 2 }] }
      ]
    })).toBeNull();
  });
});
