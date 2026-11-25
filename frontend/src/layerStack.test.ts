import { describe, expect, it } from "vitest";
import {
  addExpressionLayer,
  automaticBackdrop,
  defaultOrder,
  expressionLayers,
  layerZ,
  moveLayer,
  reconcileStack,
  removeLayer
} from "./layerStack";
import type { ProjectDetail } from "./types";

const project = {
  project_id: "p",
  annotation_profile: null,
  rasters: [
    { raster_id: "he", label: "H&E", channels: [0, 1, 2], available: true, level_count: 3, tile_size: 256, visible: true, opacity: 1, tile_url: "" },
    { raster_id: "dapi", label: "DAPI", channels: [0], available: true, level_count: 3, tile_size: 256, visible: true, opacity: 1, tile_url: "" }
  ],
  overlays: [{ overlay_id: "score", label: "Score" }],
  expressions: [{ expression_id: "bins", label: "Bins" }],
  groups: [
    { group_id: "reference", label: "Reference", editable: false },
    { group_id: "islands", label: "Islands", editable: true }
  ]
} as unknown as ProjectDetail;

describe("the layer stack", () => {
  it("starts as the map drew before: points, shapes (editable first), genes, images", () => {
    expect(defaultOrder(project)).toEqual([
      "overlay:score", "group:islands", "group:reference", "expression:bins", "raster:he", "raster:dapi"
    ]);
  });

  it("keeps a stored order, drops what is gone and puts what is new in its place", () => {
    const stack = reconcileStack(project, {
      order: ["raster:he", "expression:bins", "group:gone", "overlay:score", "expression:bins~2"],
      added: [{ layerId: "bins~2", expressionId: "bins" }, { layerId: "old~2", expressionId: "old" }]
    });
    expect(stack.added).toEqual([{ layerId: "bins~2", expressionId: "bins" }]);
    expect(stack.order).toEqual([
      "raster:he", "group:islands", "group:reference", "expression:bins", "overlay:score", "expression:bins~2", "raster:dapi"
    ]);
    expect(reconcileStack(project, "nonsense").order).toEqual(defaultOrder(project));
  });

  it("starts in the order its config gives, keeps a person's order while that stays, and starts again when it changes", () => {
    const ordered = { ...project, layer_order: ["expression:bins", "group:islands", "raster:he"] } as ProjectDetail;
    expect(defaultOrder(ordered)).toEqual([
      "expression:bins", "group:islands", "raster:he", "overlay:score", "group:reference", "raster:dapi"
    ]);
    const mine = moveLayer(reconcileStack(ordered, null), "raster:he", 0);
    expect(reconcileStack(ordered, JSON.parse(JSON.stringify(mine))).order[0]).toBe("raster:he");
    const changed = { ...project, layer_order: ["group:islands"] } as ProjectDetail;
    expect(reconcileStack(changed, JSON.parse(JSON.stringify(mine))).order[0]).toBe("group:islands");
  });

  it("moves a layer, and draws the first on top", () => {
    const stack = moveLayer(reconcileStack(project, null), "raster:he", 0);
    expect(stack.order[0]).toBe("raster:he");
    const z = layerZ(project, stack.order);
    expect(z["raster:he"]).toBeGreaterThan(z["overlay:score"]);
    expect(Math.max(...Object.values(z))).toBeLessThan(19); // under the drawing and selection layers
  });

  it("adds another expression layer on top, which alone can be taken out again", () => {
    const start = reconcileStack(project, null);
    const { stack, layerId } = addExpressionLayer(start, "bins");
    expect(layerId).toBe("bins~2");
    expect(stack.order[0]).toBe("expression:bins~2");
    expect(addExpressionLayer(stack, "bins").layerId).toBe("bins~3");
    expect(expressionLayers(project, stack).map((item) => [item.layerId, item.added])).toEqual([
      ["bins", false], ["bins~2", true]
    ]);
    expect(removeLayer(stack, "expression:bins~2")).toEqual(start);
    expect(removeLayer(stack, "expression:bins")).toBe(stack);
  });

  it("is white behind a colour picture shown lowest, dark otherwise", () => {
    const order = defaultOrder(project); // ... raster:he, raster:dapi at the bottom
    const shown = (keys: string[]) => Object.fromEntries(keys.map((key) => [key, { visible: true }]));
    expect(automaticBackdrop(project, order, shown(["raster:he", "expression:bins"]))).toBe("light");
    expect(automaticBackdrop(project, order, shown(["raster:he", "raster:dapi"]))).toBe("dark");
    expect(automaticBackdrop(project, order, shown(["expression:bins"]))).toBe("dark");
    expect(automaticBackdrop(project, moveLayer({ order, added: [] }, "raster:he", order.length).order,
      shown(["raster:he", "raster:dapi"]))).toBe("light");
  });
});
