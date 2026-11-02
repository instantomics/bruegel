import type {
  AnnotationValue,
  ProfileDisplayMode,
  TranscriptColorGroup,
  VectorGroupSpec
} from "./types";

// Saturated colours first, then lighter variants; grey last because empty regions are grey.
export const ANNOTATION_PALETTE = [
  "#4e79a7",
  "#f28e2b",
  "#e15759",
  "#76b7b2",
  "#59a14f",
  "#edc949",
  "#af7aa1",
  "#ff9da7",
  "#9c755f",
  "#2f7f74",
  "#8f6bb3",
  "#b6992d",
  "#d37295",
  "#499894",
  "#a0cbe8",
  "#ffbe7d",
  "#8cd17d",
  "#fabfd2",
  "#d4a6c8",
  "#d7b5a6",
  "#86bcb6",
  "#f1ce63",
  "#bab0ac",
  "#6f6f6f"
];

const NAMED_CELL_TYPE_COLORS: Record<string, string> = {
  "Hepatocytes": "#59a14f",
  "Endothelial cells": "#4e79a7",
  "Hepatic stellate cells": "#e15759",
  "Kupffer cells": "#76b7b2",
  "Monocytes/macrophages": "#b07aa1",
  "T/NK cells": "#edc949",
  "B cells": "#f28e2b",
  "Cholangiocytes": "#ff9da7",
  "Dendritic cells": "#9c755f",
  "Neutrophils": "#d37295"
};

export function cellTypeChoices(spec: VectorGroupSpec): string[] {
  const field = spec.fields.find((item) => item.name === "cell_type");
  return (field?.choices ?? []).filter((value): value is string => typeof value === "string");
}

export function emptyRegionTypeChoices(spec: VectorGroupSpec): string[] {
  const field = spec.fields.find((item) => item.name === "empty_region_type");
  return (field?.choices ?? []).filter((value): value is string => typeof value === "string");
}

const typeColorCache = new WeakMap<VectorGroupSpec, Map<string, string>>();

function vocabularyColors(spec: VectorGroupSpec): Map<string, string> {
  const cached = typeColorCache.get(spec);
  if (cached) return cached;
  const colors = cellTypeVocabularyColors(cellTypeChoices(spec));
  typeColorCache.set(spec, colors);
  return colors;
}

/** Named types keep their colour; the others take palette colours no other type in the vocabulary uses. */
export function cellTypeVocabularyColors(choices: string[]): Map<string, string> {
  const colors = new Map<string, string>();
  for (const choice of choices) {
    const named = NAMED_CELL_TYPE_COLORS[choice];
    if (named) colors.set(choice, named);
  }
  const used = new Set(colors.values());
  const free = ANNOTATION_PALETTE.filter((color) => !used.has(color));
  let next = 0;
  for (const choice of choices.filter((item) => !colors.has(item))) {
    colors.set(choice, free[next++ % free.length]);
  }
  return colors;
}

export function cellTypeColor(spec: VectorGroupSpec, value: unknown): string {
  if (typeof value === "string" && NAMED_CELL_TYPE_COLORS[value]) {
    return NAMED_CELL_TYPE_COLORS[value];
  }
  return (typeof value === "string" && vocabularyColors(spec).get(value)) || spec.color;
}

export function alignMarkerGroupColors(
  spec: VectorGroupSpec,
  groups: TranscriptColorGroup[]
): TranscriptColorGroup[] {
  const cellTypes = new Set(cellTypeChoices(spec));
  return groups.map((group) => {
    if (!cellTypes.has(group.name)) return group;
    const color = cellTypeColor(spec, group.name);
    return color === group.color ? group : { ...group, color };
  });
}

export function annotationColor(spec: VectorGroupSpec, kind: unknown, cellType: unknown): string {
  return kind === "Nucleus" ? "#f7e35f" : cellTypeColor(spec, cellType);
}

export function profileAnnotationColor(
  spec: VectorGroupSpec,
  kind: unknown,
  cellType: unknown,
  candidates: unknown,
  mode: ProfileDisplayMode,
  paired: boolean
): string {
  if (kind === "Empty") return "#6f6f6f";
  const identified = typeof cellType === "string" || (Array.isArray(candidates) && candidates.length > 0);
  if (kind === "Nucleus" && !paired && !identified) return "#858b92";
  if (mode === "uniform") return spec.color;
  if (mode === "uncertainty") {
    if (Array.isArray(candidates) && candidates.length > 0) return "#d18a25";
    return typeof cellType === "string" ? "#25805a" : "#858b92";
  }
  if (typeof cellType === "string") return cellTypeColor(spec, cellType);
  return spec.color;
}

export function missingRequiredFields(
  spec: VectorGroupSpec,
  properties: Record<string, AnnotationValue>
): string[] {
  const missing = spec.fields
    .filter((field) => {
      const value = properties[field.name];
      return field.required && (
        value === null || value === "" || value === undefined || (Array.isArray(value) && value.length === 0)
      );
    })
    .map((field) => field.label ?? field.name.replaceAll("_", " "));
  if (
    properties.annotation_kind === "Empty" &&
    !properties.empty_region_type &&
    spec.fields.some((field) => field.name === "empty_region_type")
  ) missing.push("empty region type");
  return missing;
}
