import type { VectorGroupSpec } from "./types";

const CELL_TYPE_COLORS = [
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

export function cellTypeColor(spec: VectorGroupSpec, value: unknown): string {
  const choices = cellTypeChoices(spec);
  const index = typeof value === "string" ? choices.indexOf(value) : -1;
  return index >= 0 ? CELL_TYPE_COLORS[index % CELL_TYPE_COLORS.length] : spec.color;
}

export function annotationColor(spec: VectorGroupSpec, kind: unknown, cellType: unknown): string {
  return kind === "Nucleus" ? "#f7e35f" : cellTypeColor(spec, cellType);
}
