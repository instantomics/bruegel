import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { OverlayViewStates, ProjectDetail } from "./types";
import {
  loadOverlayViewStates, saveOverlayViewStates,
  loadViewerPreferences, saveViewerPreferences
} from "./viewPreferences";

const project = {
  project_id: "sample",
  annotation_profile: { type: "cell_nucleus", group_id: "cells" },
  groups: [
    { group_id: "cells", editable: true, geometry_types: ["polygon"] },
    { group_id: "reference", editable: false, geometry_types: ["polygon"] }
  ],
  overlays: [{ overlay_id: "transcripts" }]
} as unknown as ProjectDetail;

beforeEach(() => {
  const entries = new Map<string, string>();
  vi.stubGlobal("window", { localStorage: {
    getItem: (key: string) => entries.get(key) ?? null,
    setItem: (key: string, value: string) => entries.set(key, value)
  } });
});
afterEach(() => vi.unstubAllGlobals());

describe("independent modes and views", () => {
  it("keeps curated panels separate from exploratory selections", () => {
    const annotation: OverlayViewStates = { transcripts: { groups: [{
      id: "markers", name: "Curated markers", color: "#ff0000", size: 4, enabled: true,
      genes: [{ name: "A", count: 10, enabled: true, size: 4 }]
    }] } };
    saveOverlayViewStates(project.project_id, annotation);
    saveOverlayViewStates(project.project_id, { transcripts: { groups: [] } }, "exploration");
    expect(loadOverlayViewStates(project)).toEqual(annotation);
    expect(loadOverlayViewStates(project, "exploration")).toEqual({ transcripts: { groups: [] } });
    saveOverlayViewStates(project.project_id, annotation, "exploration");
    saveOverlayViewStates(project.project_id, { transcripts: { groups: [] } }, "exploration");
    expect(loadOverlayViewStates(project)).toEqual(annotation);
  });

  it("migrates the previous cell view, while explicit new settings take precedence", () => {
    window.localStorage.setItem("bruegel.ui.cell-nucleus.v1:sample", JSON.stringify({cellViewEnabled: true}));
    expect(loadViewerPreferences(project)).toEqual({mode:"annotation",view:"segmentation",segmentationGroupId:"cells"});
    saveViewerPreferences("sample", {mode:"exploration",view:"standard",segmentationGroupId:"reference"});
    expect(loadViewerPreferences(project)).toEqual({mode:"exploration",view:"standard",segmentationGroupId:"reference"});
  });

  it("recovers from a removed segmentation layer and defaults read-only projects to exploration", () => {
    const readonly = {...project, annotation_profile:null, groups:project.groups.filter(group=>!group.editable)} as ProjectDetail;
    expect(loadViewerPreferences(readonly).mode).toBe("exploration");
    saveViewerPreferences("sample", {mode:"exploration",view:"segmentation",segmentationGroupId:"removed"});
    expect(loadViewerPreferences(readonly).segmentationGroupId).toBe("reference");
    expect(loadViewerPreferences({...readonly,groups:[]})).toEqual({mode:"exploration",view:"standard",segmentationGroupId:null});
  });
});
