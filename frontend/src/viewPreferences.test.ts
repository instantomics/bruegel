import { describe, expect, it } from "vitest";
import {
  mergeRestoredOverlayCategories,
  normalizeOverlayViewState,
  persistableOverlayViewStates,
  refreshRestoredOverlayCategories,
  restoredGeneNames
} from "./viewPreferences";
import type { OverlayViewState } from "./types";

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

  it("preserves valid per-gene settings instead of the group defaults", () => {
    const normalized = normalizeOverlayViewState({
      groups: [{
        id: "first",
        name: "Kupffer",
        color: "#4e79a7",
        size: 4,
        enabled: true,
        genes: [{ name: "Clec4f", count: 123, scaling_count: 5_000, enabled: true, size: 8 }]
      }]
    })?.groups[0].genes[0];

    expect(normalized?.size).toBe(8);
    expect(normalized?.scaling_count).toBe(5_000);
  });

  it("refreshes stale restored counts without overwriting edits and removes missing genes", () => {
    const restored: OverlayViewState = {
      groups: [{
        id: "first",
        name: "Original",
        color: "#4e79a7",
        size: 4,
        enabled: true,
        genes: [
          { name: "Clec4f", count: 10, scaling_count: 100, enabled: true, size: 4 },
          { name: "Marco", count: 15, enabled: false, size: 6 },
          { name: "Missing", count: 20, enabled: true, size: 5 }
        ]
      }]
    };
    const edited: OverlayViewState = {
      groups: [{
        ...restored.groups[0],
        name: "Edited",
        color: "#f28e2b",
        enabled: false,
        genes: restored.groups[0].genes.map((gene) => ({ ...gene, size: 8 }))
      }]
    };

    expect(mergeRestoredOverlayCategories(
      edited,
      restoredGeneNames(restored),
      [
        { name: "Clec4f", count: 12, scaling_count: 5_000 },
        { name: "Marco", count: 18, scaling_count: 6_000 }
      ]
    )).toEqual({
      groups: [{
        ...edited.groups[0],
        genes: [
          { name: "Clec4f", count: 12, scaling_count: 5_000, enabled: true, size: 8 },
          { name: "Marco", count: 18, scaling_count: 6_000, enabled: false, size: 8 }
        ]
      }]
    });
  });

  it("does not persist a restored scaling count as source authority", () => {
    const states = {
      transcripts: {
        groups: [{
          id: "first",
          name: "Kupffer",
          color: "#4e79a7",
          size: 4,
          enabled: true,
          genes: [{ name: "Clec4f", count: 123, scaling_count: 5_000, enabled: true, size: 4 }]
        }]
      }
    };

    expect(persistableOverlayViewStates(states).transcripts.groups[0].genes[0]).toEqual({
      name: "Clec4f", count: 123, enabled: true, size: 4
    });
  });

  it("isolates a failed grouped refresh without losing restored genes", async () => {
    const restored: OverlayViewState = {
      groups: [{
        id: "first",
        name: "Kupffer",
        color: "#4e79a7",
        size: 4,
        enabled: true,
        genes: [{ name: "Clec4f", count: 123, enabled: true, size: 4 }]
      }]
    };
    const successful = refreshRestoredOverlayCategories(["Marco"], async () => ({
      name: "Marco", count: 20, scaling_count: 2_000
    }));
    const failed = refreshRestoredOverlayCategories(
      restoredGeneNames(restored),
      async () => { throw new Error("temporary search failure"); }
    );
    const [successfulRefresh, failedRefresh] = await Promise.all([successful, failed]);

    expect(successfulRefresh).toEqual({
      categories: [{ name: "Marco", count: 20, scaling_count: 2_000 }],
      failedNames: []
    });
    expect(mergeRestoredOverlayCategories(
      restored,
      restoredGeneNames(restored),
      failedRefresh.categories,
      failedRefresh.failedNames
    ).groups[0].genes).toEqual(restored.groups[0].genes);
  });
});
