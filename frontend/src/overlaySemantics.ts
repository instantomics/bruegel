import type { TranscriptColorGroup } from "./types";

interface CategoryCount {
  count: number;
  scaling_count?: number;
}

export const MAX_OVERLAY_GENES = 128;

function categoryScalingCount(category: CategoryCount): number {
  return category.scaling_count ?? category.count;
}

export function autoscaledCategoryDotSize(
  category: CategoryCount,
  allCategories: CategoryCount[],
  baseSize: number
): number {
  return autoscaledDotSize(
    categoryScalingCount(category),
    allCategories.map(categoryScalingCount),
    baseSize
  );
}

export function autoscaledDotSize(
  count: number,
  allCounts: number[],
  baseSize: number
): number {
  const positive = allCounts.filter((value) => Number.isFinite(value) && value > 0).sort((a, b) => a - b);
  if (!Number.isFinite(count) || count <= 0 || positive.length < 2) return clampSize(baseSize);
  const middle = Math.floor(positive.length / 2);
  const median = positive.length % 2
    ? positive[middle]
    : Math.sqrt(positive[middle - 1] * positive[middle]);
  const multiplier = Math.min(2.5, Math.max(0.65, Math.sqrt(median / count)));
  return clampSize(Math.round(baseSize * multiplier * 2) / 2);
}

function clampSize(value: number): number {
  return Math.min(10, Math.max(1, value));
}

/** The genes drawn for these sidebar groups, each with its group's colour and autoscaled size. */
export function categoryEntries(groups: TranscriptColorGroup[]): Array<{ gene: string; color: string; size: number }> {
  const visibleGroups = groups.filter((group) => group.enabled);
  const visibleGenes = visibleGroups.flatMap((group) => group.genes.filter((gene) => gene.enabled));
  return visibleGroups.flatMap((group) =>
    group.genes.filter((gene) => gene.enabled).map((gene) => ({
      gene: gene.name,
      color: group.color,
      size: autoscaledCategoryDotSize(gene, visibleGenes, gene.size)
    }))
  );
}
