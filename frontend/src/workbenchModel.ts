import type { FeatureCollection } from "geojson";
import {
ApiError,basePath
} from "./api";
import {
missingRequiredFields
} from "./displayColors";
import { startExpressionViewState } from "./viewPreferences";
import type {
AnnotationValue,ExpressionViewStates,GroupPayload,
LayerSettings,
NucleusProposalAcceptResponse,OverlayViewStates,ProjectDetail,VectorGroupSpec
} from "./types";

export type SaveStatus = "clean" | "dirty" | "saving" | "error" | "conflict";

export type AnnotationMode = "cell" | "nucleus" | "body" | "empty" | "type_region";

export interface GroupDocument {
  spec: VectorGroupSpec;
  payload: GroupPayload;
  status: SaveStatus;
  version: number;
  error?: string;
  conflict?: GroupPayload;
}

export interface GroupHistory {
  undo: FeatureCollection[];
  redo: FeatureCollection[];
}

export type GroupLoadState = { status: "loading" } | { status: "error"; error: string };

export const HISTORY_LIMIT = 50;

export const DIRECT_TYPE_KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "-"];

export function routeProjectId(): string | null {
  const route = window.location.pathname.slice(basePath.length);
  const match = route.match(/^\/annotations\/([^/]+)\/?$/);
  return match ? decodeURIComponent(match[1]) : null;
}

export function routePanels(): boolean {
  return /^\/panels\/?$/.test(window.location.pathname.slice(basePath.length));
}

export function routeDirectDescriptor(): string | null {
  const route = window.location.pathname.slice(basePath.length);
  if (!/^\/view\/?$/.test(route)) return null;
  return new URLSearchParams(window.location.search).get("descriptor");
}

export function messageFrom(error: unknown): string {
  return error instanceof Error ? error.message : "An unexpected request error occurred";
}

export function proposalSkipSummary(result: NucleusProposalAcceptResponse): string {
  const reasons = [
    result.skipped_occupied && `${result.skipped_occupied} occupied ${result.skipped_occupied === 1 ? "cell" : "cells"}`,
    result.skipped_overlap && `${result.skipped_overlap} with ≥50% nucleus overlap`,
    result.skipped_empty && `${result.skipped_empty} intersecting empty regions`,
    result.skipped_outside_viewport && `${result.skipped_outside_viewport} outside the selected view`
  ].filter(Boolean);
  return reasons.length > 0 ? `; skipped ${reasons.join(", ")}` : "";
}

export function apiErrorGroupId(error: ApiError): string | null {
  if (!error.payload || typeof error.payload !== "object" || !("error" in error.payload)) return null;
  const body = (error.payload as { error?: unknown }).error;
  if (!body || typeof body !== "object" || !("details" in body)) return null;
  const details = (body as { details?: unknown }).details;
  if (!details || typeof details !== "object" || !("group_id" in details)) return null;
  const groupId = (details as { group_id?: unknown }).group_id;
  return typeof groupId === "string" ? groupId : null;
}

export function initialLayerSettings(
  project: ProjectDetail,
  overlayViewStates: OverlayViewStates = {}
): LayerSettings {
  return Object.fromEntries([
    ...project.rasters.map((layer) => [
      `raster:${layer.raster_id}`,
      { visible: layer.available && layer.visible, opacity: layer.opacity }
    ]),
    ...project.overlays.map((layer) => [
      `overlay:${layer.overlay_id}`,
      {
        visible:
          layer.available &&
          (layer.visible || (overlayViewStates[layer.overlay_id]?.groups.length ?? 0) > 0),
        opacity: layer.opacity
      }
    ]),
    ...project.expressions.map((layer) => [
      `expression:${layer.expression_id}`,
      { visible: layer.available && layer.visible, opacity: layer.opacity }
    ]),
    ...(project.transcripts ?? []).map((layer) => [
      `transcripts:${layer.layer_id}`,
      { visible: layer.available && layer.visible, opacity: layer.opacity }
    ]),
    ...(project.cells ?? []).map((layer) => [
      `cells:${layer.layer_id}`,
      { visible: layer.available && layer.visible, opacity: layer.opacity }
    ]),
    ...project.groups.map((layer) => [
      `group:${layer.group_id}`,
      { visible: layer.visible, opacity: layer.opacity }
    ])
  ]);
}

export function initialExpressionViewStates(project: ProjectDetail): ExpressionViewStates {
  return Object.fromEntries(
    project.expressions.map((expression) => [
      expression.expression_id,
      startExpressionViewState(expression)
    ])
  );
}

export function cellTypeShortcut(index: number): string | null {
  if (index < 9) return String(index + 1);
  if (index === 9) return "0";
  return null;
}

export function incompleteFeatureIds(document: GroupDocument): string[] {
  return document.payload.geojson.features.flatMap((feature) => {
    const properties = (feature.properties ?? {}) as Record<string, AnnotationValue>;
    if (missingRequiredFields(document.spec, properties).length === 0) return [];
    const id = feature.id ?? properties.instance_id;
    return id === null || id === undefined ? [] : [String(id)];
  });
}

/**
 * Regions linked through ?regions=x0,y0,x1,y1:label;x0,y0,x1,y1:label in field pixels.
 * The label is optional; malformed entries are skipped.
 */
export function parseReviewRegions(value: string | null): Array<{ extent: [number, number, number, number]; label: string }> {
  return (value ?? "").split(";").flatMap((item) => {
    const [box, ...label] = item.split(":");
    const numbers = box.split(",").map((part) => Number(part.trim()));
    if (numbers.length !== 4 || numbers.some((number) => !Number.isFinite(number))) return [];
    const [x0, y0, x1, y1] = numbers;
    return [{
      extent: [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)],
      label: label.join(":").trim()
    }];
  });
}

/** Cells and type regions that have neither a primary type nor candidate types. */
// New cells start as Uncertain, so Uncertain without candidates still awaits a decision.
export function needsType(properties: Record<string, AnnotationValue>): boolean {
  return ["Cell", "Type region"].includes(String(properties.annotation_kind)) &&
    (!properties.cell_type || properties.cell_type === "Uncertain") &&
    (!Array.isArray(properties.cell_type_candidates) || properties.cell_type_candidates.length === 0);
}

export function untypedCellIds(document: GroupDocument): string[] {
  return document.payload.geojson.features.flatMap((feature) => {
    const properties = feature.properties ?? {};
    if (!needsType(properties)) return [];
    const identifier = properties.instance_id ?? feature.id;
    return identifier === null || identifier === undefined ? [] : [String(identifier)];
  });
}
