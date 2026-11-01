import type { Feature, FeatureCollection, GeoJsonProperties, Geometry, MultiPolygon, Polygon } from "geojson";
import polygonClipping from "polygon-clipping";
import { clipPolygons } from "./geometryOperations";
import type { AnnotationDiagnostic, AnnotationValue } from "./types";

export type ProfileClassificationAction =
  | { type: "primary"; value: string | null }
  | { type: "candidate"; value: string }
  | { type: "clear_candidates" };

export interface ProfileReconciliation {
  geojson: FeatureCollection<Geometry, GeoJsonProperties>;
  diagnostics: AnnotationDiagnostic[];
}

export interface TypeCommand {
  candidate: boolean;
  digits: string;
}

export const MIN_NUCLEUS_CELL_OVERLAP = 0.8;

export type TypeCommandStep =
  | { command: TypeCommand; value?: never }
  | { command: null; value: number | null | undefined };

function featureId(feature: Feature): string {
  return String(feature.id ?? feature.properties?.instance_id ?? "");
}

function compareIds(left: string, right: string): number {
  return left < right ? -1 : left > right ? 1 : 0;
}

function clippingCoordinates(geometry: Geometry | null): polygonClipping.MultiPolygon | null {
  if (geometry?.type === "Polygon") return [geometry.coordinates as polygonClipping.Polygon];
  if (geometry?.type === "MultiPolygon") {
    return geometry.coordinates as polygonClipping.MultiPolygon;
  }
  return null;
}

function ringArea(ring: number[][]): number {
  let sum = 0;
  for (let index = 0; index < ring.length - 1; index += 1) {
    sum += ring[index][0] * ring[index + 1][1] - ring[index + 1][0] * ring[index][1];
  }
  return Math.abs(sum) / 2;
}

function polygonArea(polygon: number[][][]): number {
  return Math.max(0, ringArea(polygon[0] ?? []) - polygon.slice(1).reduce((sum, ring) => sum + ringArea(ring), 0));
}

export function geometryArea(geometry: Geometry | null): number {
  if (geometry?.type === "Polygon") return polygonArea(geometry.coordinates);
  if (geometry?.type === "MultiPolygon") {
    return geometry.coordinates.reduce((sum, polygon) => sum + polygonArea(polygon), 0);
  }
  return Number.POSITIVE_INFINITY;
}

export function fullyContains(container: Geometry | null, contained: Geometry | null): boolean {
  const outer = clippingCoordinates(container);
  const inner = clippingCoordinates(contained);
  if (!outer || !inner) return false;
  try {
    return clipPolygons("difference", inner, outer).length === 0;
  } catch {
    return false;
  }
}

const boundsCache = new WeakMap<object, [number, number, number, number]>();

function boundsOf(polygons: polygonClipping.MultiPolygon): [number, number, number, number] {
  const cached = boundsCache.get(polygons);
  if (cached) return cached;
  let [minX, minY, maxX, maxY] = [Infinity, Infinity, -Infinity, -Infinity];
  for (const polygon of polygons) {
    for (const [x, y] of polygon[0] ?? []) {
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
  }
  const bounds: [number, number, number, number] = [minX, minY, maxX, maxY];
  boundsCache.set(polygons, bounds);
  return bounds;
}

export function nucleusCellOverlap(container: Geometry | null, nucleus: Geometry | null): number {
  const outer = clippingCoordinates(container);
  const inner = clippingCoordinates(nucleus);
  const nucleusArea = geometryArea(nucleus);
  if (!outer || !inner || !Number.isFinite(nucleusArea) || nucleusArea <= 0) return 0;
  // Exact clipping is costly and nearly every cell-nucleus pair is far apart.
  const [outerMinX, outerMinY, outerMaxX, outerMaxY] = boundsOf(outer);
  const [innerMinX, innerMinY, innerMaxX, innerMaxY] = boundsOf(inner);
  if (innerMinX > outerMaxX || innerMaxX < outerMinX || innerMinY > outerMaxY || innerMaxY < outerMinY) return 0;
  try {
    const intersection = clipPolygons("intersection", outer, inner);
    const overlapArea = intersection.reduce(
      (sum, polygon) => sum + polygonArea(polygon as number[][][]),
      0
    );
    return overlapArea / nucleusArea;
  } catch {
    return 0;
  }
}

function stringArray(value: unknown): string[] {
  return Array.isArray(value)
    ? [...new Set(value.filter((item): item is string => typeof item === "string"))]
    : [];
}

function cloneProperties(feature: Feature): Record<string, AnnotationValue> {
  return structuredClone((feature.properties ?? {}) as Record<string, AnnotationValue>);
}

export function reconcileCellNucleusGeoJson(
  collection: FeatureCollection<Geometry, GeoJsonProperties>
): ProfileReconciliation {
  const features = collection.features.map((feature) => ({
    ...structuredClone(feature),
    properties: cloneProperties(feature)
  }));
  const cells = features.filter((feature) => feature.properties.annotation_kind === "Cell");
  const diagnostics: AnnotationDiagnostic[] = [];

  for (const feature of features) {
    const properties = feature.properties;
    if (properties.annotation_kind === "Cell" || properties.annotation_kind === "Type region") {
      properties.parent_cell_id = null;
      properties.empty_region_type = null;
      properties.cell_type_candidates = stringArray(properties.cell_type_candidates);
      if (properties.cell_type !== null && properties.cell_type !== undefined) {
        properties.cell_type_candidates = stringArray(properties.cell_type_candidates).filter(
          (candidate) => candidate !== properties.cell_type
        );
      }
      continue;
    }
    if (properties.annotation_kind === null || properties.annotation_kind === undefined) {
      properties.parent_cell_id = null;
      properties.cell_type_candidates = stringArray(properties.cell_type_candidates).filter(
        (candidate) => candidate !== properties.cell_type
      );
      continue;
    }
    if (properties.annotation_kind !== "Nucleus") {
      properties.parent_cell_id = null;
      properties.cell_type = null;
      properties.cell_type_candidates = [];
      continue;
    }
    properties.empty_region_type = null;
    const containing = cells
      .map((cell) => ({ cell, overlap: nucleusCellOverlap(cell.geometry, feature.geometry) }))
      .filter(({ overlap }) => overlap >= MIN_NUCLEUS_CELL_OVERLAP)
      .sort((left, right) =>
        right.overlap - left.overlap ||
        geometryArea(left.cell.geometry) - geometryArea(right.cell.geometry) ||
        compareIds(featureId(left.cell), featureId(right.cell))
      );
    const parent = containing[0]?.cell;
    if (!parent) {
      properties.parent_cell_id = null;
      properties.cell_type_candidates = stringArray(properties.cell_type_candidates).filter(
        (candidate) => candidate !== properties.cell_type
      );
      continue;
    }
    properties.parent_cell_id = featureId(parent);
    properties.cell_type = parent.properties.cell_type ?? null;
    properties.cell_type_candidates = stringArray(parent.properties.cell_type_candidates);
    if (containing.length > 1) {
      diagnostics.push({
        code: "multiple_containing_cells",
        nucleus_id: featureId(feature),
        parent_cell_id: featureId(parent),
        containing_cell_ids: containing.map(({ cell }) => featureId(cell))
      });
    }
  }
  return { geojson: { ...collection, features }, diagnostics };
}

export function expandProfileUnitIds(
  collection: FeatureCollection<Geometry, GeoJsonProperties>,
  requestedIds: Iterable<string>
): string[] {
  const requested = new Set(requestedIds);
  const features = collection.features;
  const cellIds = new Set<string>();
  const standaloneIds = new Set<string>();
  for (const feature of features) {
    const id = featureId(feature);
    if (!requested.has(id)) continue;
    const properties = feature.properties ?? {};
    if (properties.annotation_kind === "Cell") cellIds.add(id);
    else if (properties.annotation_kind === "Nucleus" && properties.parent_cell_id) {
      cellIds.add(String(properties.parent_cell_id));
    } else standaloneIds.add(id);
  }
  return features.flatMap((feature) => {
    const id = featureId(feature);
    const properties = feature.properties ?? {};
    const included =
      standaloneIds.has(id) ||
      cellIds.has(id) ||
      (properties.annotation_kind === "Nucleus" && cellIds.has(String(properties.parent_cell_id ?? "")));
    return included ? [id] : [];
  });
}

export function profileCellsInsideLasso(
  collection: FeatureCollection<Geometry, GeoJsonProperties>,
  lasso: Polygon | MultiPolygon
): string[] {
  return collection.features.flatMap((feature) =>
    feature.properties?.annotation_kind === "Cell" && fullyContains(lasso, feature.geometry)
      ? [featureId(feature)]
      : []
  );
}

export function applyProfileClassification(
  collection: FeatureCollection<Geometry, GeoJsonProperties>,
  selectedIds: Iterable<string>,
  action: ProfileClassificationAction
): ProfileReconciliation {
  const reconciled = reconcileCellNucleusGeoJson(collection);
  const unitIds = new Set(expandProfileUnitIds(reconciled.geojson, selectedIds));
  const targets = reconciled.geojson.features.filter((feature) =>
    unitIds.has(featureId(feature)) && (
      feature.properties?.annotation_kind === "Cell" ||
      feature.properties?.annotation_kind === "Type region" ||
      (feature.properties?.annotation_kind === "Nucleus" && !feature.properties.parent_cell_id)
    )
  );
  const eligibleCandidates = action.type === "candidate"
    ? targets.filter((feature) => feature.properties?.cell_type !== action.value)
    : [];
  const removeCandidate = action.type === "candidate" && eligibleCandidates.length > 0 &&
    eligibleCandidates.every((feature) => stringArray(feature.properties?.cell_type_candidates).includes(action.value));
  for (const feature of targets) {
    const properties = feature.properties as Record<string, AnnotationValue>;
    const candidates = stringArray(properties.cell_type_candidates);
    if (action.type === "primary") {
      properties.cell_type = action.value;
      properties.cell_type_candidates = action.value
        ? candidates.filter((candidate) => candidate !== action.value)
        : candidates;
    } else if (action.type === "candidate") {
      if (properties.cell_type === action.value) continue;
      properties.cell_type_candidates = removeCandidate
        ? candidates.filter((candidate) => candidate !== action.value)
        : candidates.includes(action.value) ? candidates : [...candidates, action.value];
    } else {
      properties.cell_type_candidates = [];
    }
  }
  return reconcileCellNucleusGeoJson(reconciled.geojson);
}

export function advanceTypeCommand(
  command: TypeCommand,
  key: string,
  choiceCount: number
): TypeCommandStep {
  if (key === "0" && command.digits === "") return { command: null, value: null };
  if (/^[0-9]$/.test(key)) return { command: { ...command, digits: command.digits + key } };
  if (key !== "Enter") return { command };
  if (command.digits === "") return { command: null, value: undefined };
  const index = Number(command.digits);
  if (index === 0) return { command: null, value: null };
  return { command: null, value: index <= choiceCount ? index - 1 : undefined };
}
