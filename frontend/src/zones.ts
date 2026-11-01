import type { Feature, Geometry, Position } from "geojson";

import type { VectorGroupSpec } from "./types";

// Distinct from the cell-type palette so zone outlines do not read as cell types.
const ZONE_COLORS = ["#ffd166", "#06d6a0", "#ef476f", "#8ecae6", "#c77dff", "#f4a261", "#90be6d", "#bdb2ff"];

export function zoneChoices(spec: VectorGroupSpec | undefined): string[] {
  const field = spec?.fields.find((item) => item.name === "zone");
  return (field?.choices ?? []).filter((value): value is string => typeof value === "string");
}

export function zoneColor(choices: string[], zone: unknown): string {
  const index = typeof zone === "string" ? choices.indexOf(zone) : -1;
  return index < 0 ? "#bbbbbb" : ZONE_COLORS[index % ZONE_COLORS.length];
}

function polygons(geometry: Geometry | null | undefined): Position[][][] {
  if (geometry?.type === "Polygon") return [geometry.coordinates];
  if (geometry?.type === "MultiPolygon") return geometry.coordinates;
  return [];
}

function ringArea(ring: Position[]): number {
  let twice = 0;
  for (let index = 0; index < ring.length - 1; index++) {
    twice += ring[index][0] * ring[index + 1][1] - ring[index + 1][0] * ring[index][1];
  }
  return Math.abs(twice) / 2;
}

function inRing(ring: Position[], [x, y]: Position): boolean {
  let inside = false;
  for (let index = 0, previous = ring.length - 1; index < ring.length; previous = index++) {
    const [xi, yi] = ring[index];
    const [xj, yj] = ring[previous];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function area(geometry: Geometry | null | undefined): number {
  return polygons(geometry).reduce(
    (total, [outer, ...holes]) => total + ringArea(outer) - holes.reduce((sum, hole) => sum + ringArea(hole), 0),
    0
  );
}

function contains(geometry: Geometry | null | undefined, point: Position): boolean {
  return polygons(geometry).some(([outer, ...holes]) => inRing(outer, point) && !holes.some((hole) => inRing(hole, point)));
}

/** The zone at a point: the smallest zone polygon containing it, as the server decides. */
export function zoneAt(features: Feature[], choices: string[], point: Position): string | null {
  let best: { zone: string; area: number } | null = null;
  for (const feature of features) {
    const zone = feature.properties?.zone;
    if (typeof zone !== "string" || !choices.includes(zone) || !contains(feature.geometry, point)) continue;
    const size = area(feature.geometry);
    if (!best || size < best.area) best = { zone, area: size };
  }
  return best?.zone ?? null;
}

/** A point standing for a shape: its centroid when inside, else its first vertex. */
export function shapeCentre(geometry: Geometry | null | undefined): Position | null {
  const parts = polygons(geometry);
  if (!parts.length) return geometry?.type === "Point" ? geometry.coordinates : null;
  let sum = 0, cx = 0, cy = 0;
  for (const [outer] of parts) {
    for (let index = 0; index < outer.length - 1; index++) {
      const [x0, y0] = outer[index];
      const [x1, y1] = outer[index + 1];
      const cross = x0 * y1 - x1 * y0;
      sum += cross;
      cx += (x0 + x1) * cross;
      cy += (y0 + y1) * cross;
    }
  }
  const centroid: Position = sum ? [cx / (3 * sum), cy / (3 * sum)] : parts[0][0][0];
  return contains(geometry, centroid) ? centroid : parts[0][0][0];
}
