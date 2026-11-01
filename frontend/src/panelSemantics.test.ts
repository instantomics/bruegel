import { describe, expect, it } from "vitest";

import { groupsToPanel, panelContentKey, panelToGroups, type Panel } from "./panelSemantics";

const panel: Panel = {
  name: "Kidney",
  projects: ["field"],
  groups: [
    { name: "Parietal epithelial cells", genes: ["CLDN1", "PROM1"], negative_genes: ["UMOD"] },
    { name: "Thin limb cells", genes: ["PROM1", "SATB2", "ABSENT"] }
  ]
};
const categories = new Map(["CLDN1", "PROM1", "SATB2"].map((name) => [name, { name, count: 10 }]));

describe("panel round trip through the sidebar", () => {
  it("keeps genes the sidebar could not draw when another gene is edited", () => {
    const { groups, omitted } = panelToGroups(panel, { groups: {}, genes: {} }, categories, () => "#000000");
    // PROM1 is drawn once, in the first group; ABSENT is not in this dataset.
    expect(groups[1].genes.map((gene) => gene.name)).toEqual(["SATB2"]);

    const unchanged = groupsToPanel(groups, panel, omitted, ["Thin limb cells"], () => "#000000");
    expect(panelContentKey(unchanged)).toBe(panelContentKey(panel));

    const edited = groups.map((group, index) =>
      index === 1 ? { ...group, genes: [...group.genes, { name: "EPHA7", count: 3, enabled: true, size: 1 }] } : group
    );
    expect(groupsToPanel(edited, panel, omitted, [], () => "#000000").groups[1]).toMatchObject({
      name: "Thin limb cells",
      genes: ["PROM1", "SATB2", "ABSENT", "EPHA7"]
    });
    expect(groupsToPanel(edited, panel, omitted, [], () => "#000000").groups[0].negative_genes).toEqual(["UMOD"]);
  });
});
