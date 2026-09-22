import { expect, it } from "vitest";
import { currentViewMarkers } from "./currentViewMarkers";
import type { TranscriptColorGroup } from "./types";

it("uses hidden cell-type groups, excludes disabled genes and merges exact matches without aliases", () => {
  const group = (name: string, genes: string[], enabled = true): TranscriptColorGroup => ({
    id: name, name, enabled, color: "#123456", size: 2,
    genes: genes.map((name) => ({ name, count: 10, enabled: name !== "disabled", size: 2 }))
  });
  const result = currentViewMarkers([
    group("Hepatocytes", ["Hal", "disabled"], false),
    group("Hepatocytes", ["Hal", "Uox"]), group("hep", ["Hal"])
  ], ["Hepatocytes"]);
  expect(result).toEqual({
    entries: [{ cell_type: "Hepatocytes", positive_genes: ["Hal", "Uox"], negative_genes: [] }],
    unmatched: ["hep"]
  });
});
