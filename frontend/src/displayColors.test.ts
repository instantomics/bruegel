import { describe, expect, it } from "vitest";
import { alignMarkerGroupColors } from "./displayColors";
import type { TranscriptColorGroup, VectorGroupSpec } from "./types";

const spec = {
  color: "#d9f2ff",
  fields: [{
    name: "cell_type",
    choices: [
      "Excitatory neurons",
      "Inhibitory neurons",
      "Astrocytes",
      "Oligodendrocyte lineage",
      "OPCs",
      "Microglia / macrophages",
      "Endothelial cells"
    ]
  }]
} as VectorGroupSpec;

function group(name: string, color: string): TranscriptColorGroup {
  return { id: name, name, color, size: 4, enabled: true, genes: [] };
}

describe("alignMarkerGroupColors", () => {
  it("uses annotation colors for marker groups with exact cell-type names", () => {
    const custom = group("Vascular markers", "#af7aa1");

    expect(alignMarkerGroupColors(spec, [
      group("Endothelial cells", "#af7aa1"),
      custom
    ])).toEqual([
      group("Endothelial cells", "#4e79a7"),
      custom
    ]);
  });
});
