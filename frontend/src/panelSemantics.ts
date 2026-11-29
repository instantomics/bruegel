import type { MarkerPanel } from "./annotationAssistanceApi";
import type { OverlayCategory, TranscriptColorGroup } from "./types";

export interface PanelGroup {
  name: string;
  genes: string[];
  negative_genes?: string[];
  color?: string | null;
  size?: number | null;
}

export interface Panel {
  name: string;
  projects: string[];
  // Zone values whose cells and transcripts follow this panel.
  zones?: string[];
  groups: PanelGroup[];
  minimum_cell_transcripts?: number;
  minimum_positive_genes?: number;
  ambiguity_margin?: number;
}

export interface StoredPanel extends Panel {
  id: string;
  source: string;
  revision: string;
  // where a host keeps the panel, as the editor says it
  location?: string | null;
}

/** What each browser keeps for itself: which groups and genes are shown, and how large. */
export interface PanelDisplay {
  groups: Record<string, { enabled?: boolean; size?: number }>;
  genes: Record<string, { enabled?: boolean; size?: number }>;
}

/** Panel genes the sidebar cannot show, per sidebar group: absent from the data or drawn in an earlier group. */
export type OmittedGenes = Record<string, string[]>;

export const DEFAULT_GROUP_SIZE = 1.5;

export function panelGroupId(index: number): string {
  return `panel-${index}`;
}

export function panelToGroups(
  panel: Panel,
  display: PanelDisplay,
  categories: Map<string, OverlayCategory>,
  fallbackColor: (index: number) => string
): { groups: TranscriptColorGroup[]; omitted: OmittedGenes } {
  const drawn = new Set<string>();
  const omitted: OmittedGenes = {};
  const groups = panel.groups.map((group, index): TranscriptColorGroup => {
    const id = panelGroupId(index);
    const size = display.groups[group.name]?.size ?? group.size ?? DEFAULT_GROUP_SIZE;
    const genes = group.genes.flatMap((name) => {
      const category = categories.get(name);
      if (!category || drawn.has(name)) {
        (omitted[id] ??= []).push(name);
        return [];
      }
      drawn.add(name);
      return [{
        ...category,
        enabled: display.genes[name]?.enabled ?? true,
        size: display.genes[name]?.size ?? size
      }];
    });
    return {
      id,
      name: group.name,
      color: group.color ?? fallbackColor(index),
      size,
      enabled: display.groups[group.name]?.enabled ?? true,
      genes
    };
  });
  return { groups, omitted };
}

/**
 * The shared panel content implied by the sidebar groups. Genes the sidebar never showed are kept,
 * and negative markers, default sizes and the colours of cell-type groups come from the panel.
 */
export function groupsToPanel(
  groups: TranscriptColorGroup[],
  panel: Panel,
  omitted: OmittedGenes,
  cellTypes: string[],
  fallbackColor: (index: number) => string
): Panel {
  const indexed = panel.groups.map((group, index) => ({ group, index }));
  const previous = new Map(indexed.map((item) => [item.group.name, item]));
  const original = new Map(indexed.map((item) => [panelGroupId(item.index), item]));
  return {
    name: panel.name,
    projects: panel.projects,
    ...(panel.zones?.length ? { zones: panel.zones } : {}),
    ...(panel.minimum_cell_transcripts !== undefined ? { minimum_cell_transcripts: panel.minimum_cell_transcripts } : {}),
    ...(panel.minimum_positive_genes !== undefined ? { minimum_positive_genes: panel.minimum_positive_genes } : {}),
    ...(panel.ambiguity_margin !== undefined ? { ambiguity_margin: panel.ambiguity_margin } : {}),
    groups: groups.map((group) => {
      const match = original.get(group.id) ?? previous.get(group.name);
      const before = match?.group;
      const shownColor = before ? before.color ?? fallbackColor(match.index) : null;
      const shown = group.genes.map((gene) => gene.name);
      const kept = (omitted[group.id] ?? []).filter((name) => !shown.includes(name));
      const genes = before
        ? [...before.genes.filter((name) => shown.includes(name) || kept.includes(name)), ...shown.filter((name) => !before.genes.includes(name))]
        : shown;
      return {
        name: group.name,
        genes,
        ...(before?.negative_genes?.length ? { negative_genes: before.negative_genes } : {}),
        // Cell-type groups take the vocabulary's colour on screen; other colours are stored once changed.
        color: cellTypes.includes(group.name) || group.color === shownColor ? before?.color ?? null : group.color,
        size: before?.size ?? null
      };
    })
  };
}

export function displayFromGroups(groups: TranscriptColorGroup[]): PanelDisplay {
  const display: PanelDisplay = { groups: {}, genes: {} };
  for (const group of groups) {
    display.groups[group.name] = { enabled: group.enabled, size: group.size };
    for (const gene of group.genes) display.genes[gene.name] = { enabled: gene.enabled, size: gene.size };
  }
  return display;
}

/** Compare panels by what is stored, ignoring absent-versus-default optional fields. */
export function panelContentKey(panel: Panel): string {
  return JSON.stringify({
    name: panel.name,
    projects: panel.projects,
    zones: panel.zones ?? [],
    groups: panel.groups.map((group) => ({
      name: group.name,
      genes: group.genes,
      negative_genes: group.negative_genes ?? [],
      color: group.color ?? null,
      size: group.size ?? null
    })),
    minimum_cell_transcripts: panel.minimum_cell_transcripts ?? 20,
    minimum_positive_genes: panel.minimum_positive_genes ?? 1,
    ambiguity_margin: panel.ambiguity_margin ?? 0.25
  });
}

/** Marker evidence for the cell types the panel names; hidden genes still count as markers. */
export function markerPanelFrom(panel: StoredPanel, cellTypes: string[]): MarkerPanel {
  return {
    id: panel.id,
    name: panel.name,
    entries: panel.groups
      .filter((group) => cellTypes.includes(group.name) && group.genes.length > 0)
      .map((group) => ({
        cell_type: group.name,
        positive_genes: group.genes,
        negative_genes: (group.negative_genes ?? []).filter((gene) => !group.genes.includes(gene))
      })),
    minimum_cell_transcripts: panel.minimum_cell_transcripts ?? 20,
    minimum_positive_genes: panel.minimum_positive_genes ?? 1,
    ambiguity_margin: panel.ambiguity_margin ?? 0.25
  };
}
