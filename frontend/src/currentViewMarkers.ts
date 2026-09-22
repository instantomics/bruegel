import type { MarkerPanelEntry } from "./annotationAssistanceApi";
import type { TranscriptColorGroup } from "./types";

export function currentViewMarkers(groups: TranscriptColorGroup[], cellTypes: string[]) {
  const entries = new Map<string, Set<string>>();
  const unmatched: string[] = [];
  for (const group of groups) {
    if (!cellTypes.includes(group.name)) {
      unmatched.push(group.name);
      continue;
    }
    // Hiding a group affects rendering, not its biological marker meaning.
    const genes = entries.get(group.name) ?? new Set<string>();
    for (const gene of group.genes) if (gene.enabled) genes.add(gene.name);
    if (genes.size) entries.set(group.name, genes);
  }
  return {
    entries: [...entries].map(([cell_type, genes]): MarkerPanelEntry => ({
      cell_type, positive_genes: [...genes], negative_genes: []
    })),
    unmatched
  };
}
