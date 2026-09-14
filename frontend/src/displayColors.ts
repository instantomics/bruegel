import type { AnnotationValue, ProfileDisplayMode, VectorGroupSpec } from "./types";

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
  "#6f6f6f",
  "#2f7f74",
  "#8f6bb3"
];

export function cellTypeChoices(spec: VectorGroupSpec): string[] {
  const field = spec.fields.find((item) => item.name === "cell_type");
  return (field?.choices ?? []).filter((value): value is string => typeof value === "string");
}

export function emptyRegionTypeChoices(spec: VectorGroupSpec): string[] {
  const field = spec.fields.find((item) => item.name === "empty_region_type");
  return (field?.choices ?? []).filter((value): value is string => typeof value === "string");
}

export function cellTypeColor(spec: VectorGroupSpec, value: unknown): string {
  const choices = cellTypeChoices(spec);
  const index = typeof value === "string" ? choices.indexOf(value) : -1;
  return index >= 0 ? ANNOTATION_PALETTE[index % ANNOTATION_PALETTE.length] : spec.color;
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
