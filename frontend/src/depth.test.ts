import { describe, expect, it } from "vitest";
import { depthProject, depthUrl, loadDepthPreferences, shiftDepth } from "./depth";
import type { ProjectDetail } from "./types";

describe("depth selection", () => {
  it("moves a slab without changing its width at the stack edges", () => {
    expect(shiftDepth({ start: 2, end: 5 }, 10, 8)).toEqual({ start: 4, end: 7 });
    expect(shiftDepth({ start: 2, end: 5 }, -10, 8)).toEqual({ start: 0, end: 3 });
  });
  it("keeps per-layer overrides independent and leaves annotations and gene scaling alone", () => {
    const project = { depth_axis: { positions: [0, 1, 2] }, groups: [{ group_id: "annotations" }],
      rasters: [{ raster_id: "dapi", depth: true, tile_url: "/r/{z}/{x}/{y}.jpg?v=1" }],
      overlays: [{ overlay_id: "transcripts", depth: true, tile_url: "/points", category_tile_url: "/genes", category_search_url: "/search", cell_density_url: "/counts", transcript_enrichment_url: "/enrich" }]
    } as unknown as ProjectDetail;
    const result = depthProject(project, { shared: { start: 1, end: 2 }, overrides: { "raster:dapi": { start: 0, end: 0 } } })!;
    expect(result.rasters[0].tile_url).toBe("/r/{z}/{x}/{y}.jpg?v=1&depth_start=0&depth_end=0");
    expect(result.overlays[0].cell_density_url).toBe("/counts?depth_start=1&depth_end=2");
    expect(result.overlays[0].category_tile_url).toBe("/genes?depth_start=1&depth_end=2");
    expect(result.overlays[0].category_search_url).toBe("/search");
    expect(result.groups).toBe(project.groups);
    expect(depthUrl(result.rasters[0].tile_url, null)).toBe("/r/{z}/{x}/{y}.jpg?v=1");
  });
  it("starts on the slice it names, or on the whole depth where the project says so", () => {
    const axis = { positions: [10, 11, 12, 13], unit: "µm", initial: 2, transcript_edges: [9.5, 10.5, 11.5, 12.5, 13.5] };
    const project = (more: object) => ({ project_id: "p", depth_axis: { ...axis, ...more }, rasters: [], overlays: [] }) as unknown as ProjectDetail;
    expect(loadDepthPreferences(project({}))?.shared).toEqual({ start: 2, end: 2 });
    expect(loadDepthPreferences(project({ initial_all: true }))?.shared).toEqual({ start: 0, end: 3 });
  });
});
