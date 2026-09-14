import { describe, expect, it } from "vitest";
import { activateRasterPlane, inferRasterPresentation, rasterDisplayLabel } from "./rasterStacks";
import type { RasterLayerSpec } from "./types";

function raster(id: string, visible = false, label = id): RasterLayerSpec {
  return {
    raster_id: id,
    label,
    available: true,
    level_count: 5,
    tile_size: 256,
    visible,
    opacity: 0.7,
    tile_url: `/${id}/{z}/{x}/{y}`
  };
}

describe("raster stack inference", () => {
  it("collapses matching z rasters and prefers shared plane z3", () => {
    const presentation = inferRasterPresentation([
      raster("dapi-z0", false, "DAPI z0"),
      raster("dapi-z3", true, "DAPI z3"),
      raster("polyt-z0"),
      raster("polyt-z3", true),
      raster("mrna-density", true, "mRNA density")
    ]);

    expect(presentation.stacks.map((stack) => [stack.label, stack.planes.map((plane) => plane.z)])).toEqual([
      ["DAPI", [0, 3]],
      ["polyT", [0, 3]]
    ]);
    expect(presentation.ordinary.map((item) => item.raster_id)).toEqual(["mrna-density"]);
    expect(presentation.planes).toEqual([0, 3]);
    expect(presentation.initialPlane).toBe(3);
    expect(rasterDisplayLabel(presentation.ordinary[0])).toBe("mRNA density");
  });

  it("moves logical stack settings without exposing inactive planes", () => {
    const presentation = inferRasterPresentation([
      raster("dapi-z0"),
      raster("dapi-z3", true),
      raster("polyt-z0"),
      raster("polyt-z3", false)
    ]);
    const settings = activateRasterPlane(
      presentation.stacks,
      {
        "raster:dapi-z0": { visible: false, opacity: 0.2 },
        "raster:dapi-z3": { visible: true, opacity: 0.65 },
        "raster:polyt-z0": { visible: false, opacity: 0.4 },
        "raster:polyt-z3": { visible: false, opacity: 0.4 }
      },
      0
    );

    expect(settings["raster:dapi-z0"]).toEqual({ visible: true, opacity: 0.65 });
    expect(settings["raster:dapi-z3"]).toEqual({ visible: false, opacity: 0.65 });
    expect(settings["raster:polyt-z0"].visible).toBe(false);
    expect(settings["raster:polyt-z3"].visible).toBe(false);
  });
});
