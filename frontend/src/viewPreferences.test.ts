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
        genes: [{ name: "Clec4f", count: 123, enabled: true, size: 4 }]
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

  it("preserves a valid per-gene size instead of the group default", () => {
    expect(normalizeOverlayViewState({
      groups: [{
        id: "first",
        name: "Kupffer",
        color: "#4e79a7",
        size: 4,
        enabled: true,
        genes: [{ name: "Clec4f", count: 123, enabled: true, size: 8 }]
      }]
    })?.groups[0].genes[0].size).toBe(8);
  });
});
