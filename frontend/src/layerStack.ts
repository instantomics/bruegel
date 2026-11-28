// The layers as one list, top first: the order people put them in is the order the map draws
// them. Each of the project's layers is in it once; an expression layer may be added again
// (another set of genes over the same counts). Kept per project in this browser.
import { inferRasterPresentation } from "./rasterStacks";
import type { ExpressionGene, ExpressionLayerSpec, ProjectDetail } from "./types";

export interface AddedExpressionLayer {
  /** "<expression id>~<n>": its own genes, visibility and opacity */
  layerId: string;
  expressionId: string;
}

export interface LayerStack {
  /** layer keys, top first: raster:<id>, rasterstack:<id>, overlay:<id>, expression:<layer id>, group:<id> */
  order: string[];
  added: AddedExpressionLayer[];
  /** the project's layer_order this order began from: when the config gives another, the
   * order starts from that again */
  from?: string;
}

export interface ExpressionLayerInstance {
  layerId: string;
  expression: ExpressionLayerSpec;
  added: boolean;
}

/** Below the drawing, selection and pulse layers of the map (19 and up). */
const Z_TOP = 18;

/** The project's own layers, top first as the map drew them before they could be moved:
 * points, then shapes (editable over references), gene expression, the images. */
export function defaultOrder(project: ProjectDetail): string[] {
  const rasters = inferRasterPresentation(project.rasters);
  const zone = project.annotation_profile?.zone_group_id ?? null;
  const groups = [...project.groups].sort((a, b) => rank(b) - rank(a));
  function rank(group: ProjectDetail["groups"][number]): number {
    return group.group_id === zone ? 0 : group.editable ? 2 : 1;
  }
  const defaults = [
    ...project.overlays.map((overlay) => `overlay:${overlay.overlay_id}`),
    ...groups.map((group) => `group:${group.group_id}`),
    ...(project.transcripts ?? []).map((layer) => `transcripts:${layer.layer_id}`),
    ...(project.cells ?? []).map((layer) => `cells:${layer.layer_id}`),
    ...project.expressions.map((expression) => `expression:${expression.expression_id}`),
    ...rasters.stacks.map((stack) => `rasterstack:${stack.id}`),
    ...rasters.ordinary.map((raster) => `raster:${raster.raster_id}`)
  ];
  // the config's order first (what it names that this viewer shows), the rest as by default
  const given = (project.layer_order ?? []).filter((key) => defaults.includes(key));
  return [...given, ...defaults.filter((key) => !given.includes(key))];
}

/** A stored stack made to fit the project as it is now: layers it no longer has left out,
 * new ones put where they would be by default. */
export function reconcileStack(project: ProjectDetail, stored: unknown): LayerStack {
  const defaults = defaultOrder(project);
  const expressionIds = new Set(project.expressions.map((expression) => expression.expression_id));
  const from = JSON.stringify(project.layer_order ?? []);
  const value = (stored && typeof stored === "object" ? stored : {}) as Partial<LayerStack>;
  // a person's order is kept while the config's stays the one it began from
  const storedOrder = (project.layer_order ?? []).length && value.from !== from ? [] : value.order;
  const added = (Array.isArray(value.added) ? value.added : []).filter(
    (item): item is AddedExpressionLayer =>
      Boolean(item) &&
      typeof item.layerId === "string" &&
      typeof item.expressionId === "string" &&
      expressionIds.has(item.expressionId) &&
      item.layerId.startsWith(`${item.expressionId}~`)
  );
  const known = new Set([...defaults, ...added.map((item) => `expression:${item.layerId}`)]);
  const order: string[] = [];
  for (const key of Array.isArray(storedOrder) ? storedOrder : []) {
    if (typeof key === "string" && known.has(key) && !order.includes(key)) order.push(key);
  }
  for (const item of added) {
    const key = `expression:${item.layerId}`;
    if (!order.includes(key)) order.unshift(key);
  }
  defaults.forEach((key, index) => {
    if (order.includes(key)) return;
    // before the first layer that comes after it by default
    const later = defaults.slice(index + 1).find((other) => order.includes(other));
    order.splice(later ? order.indexOf(later) : order.length, 0, key);
  });
  return { order, added, from };
}

export function moveLayer(stack: LayerStack, key: string, to: number): LayerStack {
  const from = stack.order.indexOf(key);
  if (from < 0) return stack;
  const target = Math.max(0, Math.min(stack.order.length - 1, to));
  if (target === from) return stack;
  const order = stack.order.filter((item) => item !== key);
  order.splice(target, 0, key);
  return { ...stack, order };
}

/** Another layer of an expression's counts, on top. */
export function addExpressionLayer(stack: LayerStack, expressionId: string): { stack: LayerStack; layerId: string } {
  const taken = new Set(stack.added.map((item) => item.layerId));
  let n = 2;
  while (taken.has(`${expressionId}~${n}`)) n += 1;
  const layerId = `${expressionId}~${n}`;
  return {
    layerId,
    stack: {
      ...stack,
      order: [`expression:${layerId}`, ...stack.order],
      added: [...stack.added, { layerId, expressionId }]
    }
  };
}

/** Only an added layer can be taken out; the project's own are hidden instead. */
export function removeLayer(stack: LayerStack, key: string): LayerStack {
  const layerId = key.startsWith("expression:") ? key.slice("expression:".length) : null;
  if (!layerId || !stack.added.some((item) => item.layerId === layerId)) return stack;
  return {
    ...stack,
    order: stack.order.filter((item) => item !== key),
    added: stack.added.filter((item) => item.layerId !== layerId)
  };
}

export function expressionLayers(project: ProjectDetail, stack: LayerStack): ExpressionLayerInstance[] {
  const byId = new Map(project.expressions.map((expression) => [expression.expression_id, expression]));
  return [
    ...project.expressions.map((expression) => ({ layerId: expression.expression_id, expression, added: false })),
    ...stack.added.flatMap((item) => {
      const expression = byId.get(item.expressionId);
      return expression ? [{ layerId: item.layerId, expression, added: true }] : [];
    })
  ];
}

/** The map's z-index of each of its layers (by the map's keys: a raster stack's planes each
 * get the stack's), from 1 at the bottom to Z_TOP at the top. */
export function layerZ(project: ProjectDetail, order: string[]): Record<string, number> {
  const stacks = new Map(inferRasterPresentation(project.rasters).stacks.map((stack) => [stack.id, stack]));
  const z: Record<string, number> = {};
  const steps = Math.max(1, order.length - 1);
  order.forEach((key, index) => {
    const value = 1 + ((Z_TOP - 1) * (order.length - 1 - index)) / steps;
    if (key.startsWith("rasterstack:")) {
      for (const plane of stacks.get(key.slice("rasterstack:".length))?.planes ?? []) {
        z[`raster:${plane.raster.raster_id}`] = value;
      }
    } else {
      z[key] = value;
    }
  });
  return z;
}

function storageKey(projectId: string): string {
  return `bruegel.ui.layers.v1:${projectId}`;
}

export function loadLayerStack(project: ProjectDetail): LayerStack {
  try {
    return reconcileStack(project, JSON.parse(window.localStorage.getItem(storageKey(project.project_id)) ?? "null"));
  } catch {
    return reconcileStack(project, null);
  }
}

export function saveLayerStack(projectId: string, stack: LayerStack): void {
  try {
    window.localStorage.setItem(storageKey(projectId), JSON.stringify(stack));
  } catch {
    // The order is a convenience: the page works without storage.
  }
}

/** What the map asks for a gene: its index; for a marker set its genes' indices joined by "+". */
export function channelIndices(gene: ExpressionGene): string {
  return gene.set ? gene.set.features.map((feature) => feature.feature_index).join("+") : String(gene.feature.feature_index);
}

export type Backdrop = "light" | "dark";

/** White when the lowest layer shown is a colour picture (three channels: H&E), else dark. */
export function automaticBackdrop(
  project: ProjectDetail,
  order: string[],
  settings: Record<string, { visible?: boolean } | undefined>
): Backdrop {
  const stacks = new Map(inferRasterPresentation(project.rasters).stacks.map((stack) => [stack.id, stack]));
  const rasters = new Map(project.rasters.map((raster) => [raster.raster_id, raster]));
  for (const key of [...order].reverse()) {
    const [kind, ...rest] = key.split(":");
    const id = rest.join(":");
    const shown = kind === "rasterstack"
      ? (stacks.get(id)?.planes ?? []).map((plane) => plane.raster).filter((raster) => settings[`raster:${raster.raster_id}`]?.visible)
      : kind === "raster" && settings[key]?.visible ? [rasters.get(id)].filter((raster) => raster !== undefined) : [];
    if (shown.length > 0) return shown.some((raster) => (raster.channels?.length ?? 0) === 3) ? "light" : "dark";
    if (kind !== "raster" && kind !== "rasterstack" && settings[key]?.visible) return "dark";
  }
  return "dark";
}

function backdropKey(projectId: string): string {
  return `bruegel.ui.backdrop.v1:${projectId}`;
}

/** The background chosen in this browser; null: as the layers say. */
export function loadBackdrop(projectId: string): Backdrop | null {
  try {
    const value = window.localStorage.getItem(backdropKey(projectId));
    return value === "light" || value === "dark" ? value : null;
  } catch {
    return null;
  }
}

export function saveBackdrop(projectId: string, backdrop: Backdrop | null): void {
  try {
    if (backdrop) window.localStorage.setItem(backdropKey(projectId), backdrop);
    else window.localStorage.removeItem(backdropKey(projectId));
  } catch {
    // Without storage the background follows the layers.
  }
}
