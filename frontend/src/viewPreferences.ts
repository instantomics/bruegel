import { startCellViewState } from "./CellsControl";
import { MAX_OVERLAY_GENES } from "./overlaySemantics";
import type {
  ExpressionGene,
  ExpressionLayerSpec,
  ExpressionViewState,
  ExpressionViewStates,
  OverlayCategory,
  OverlayViewState,
  OverlayViewStates,
  CellViewColorBy,
  LayerSettings,
  ProfileDisplayMode,
  ProfileLineWeight,
  ProjectDetail,
  RasterChannelsState,
  RasterChannelStates,
  RasterLayerSpec,
  TranscriptLayerSpec,
  TranscriptViewState,
  TranscriptViewStates,
  CellViewState,
  CellViewStates,
  TranscriptColorGroup,
  TranscriptGene
} from "./types";

const COLOR_PATTERN = /^#[0-9a-fA-F]{6}$/;

export interface ProfileViewPreferences {
  colorMode: ProfileDisplayMode;
  lineWeight: ProfileLineWeight;
  layers: LayerSettings;
  cellViewColorBy: CellViewColorBy;
  cellViewGene: string | null;
}

export type WorkingMode = "annotation" | "exploration" | "comparison";
export type DisplayView = "standard" | "segmentation";
export interface ViewerPreferences {
  mode: WorkingMode;
  view: DisplayView;
  segmentationGroupId: string | null;
}

function preferenceKey(projectId: string, mode: WorkingMode): string {
  return mode === "annotation"
    ? `bruegel.ui.transcript-colors.v1:${projectId}`
    : `bruegel.ui.exploration-transcripts.v1:${projectId}`;
}

function normalizeGene(value: unknown, groupSize: number): TranscriptGene | null {
  if (!value || typeof value !== "object") return null;
  const gene = value as Partial<OverlayCategory> & { enabled?: unknown; size?: unknown };
  if (!(
    typeof gene.name === "string" &&
    gene.name.length > 0 &&
    gene.name.length <= 256 &&
    typeof gene.count === "number" &&
    Number.isFinite(gene.count) &&
    gene.count >= 0
  )) return null;
  if (gene.enabled !== undefined && typeof gene.enabled !== "boolean") return null;
  if (
    gene.scaling_count !== undefined &&
    (typeof gene.scaling_count !== "number" ||
      !Number.isFinite(gene.scaling_count) ||
      gene.scaling_count < 0)
  ) return null;
  if (
    gene.size !== undefined &&
    (typeof gene.size !== "number" || !Number.isFinite(gene.size) || gene.size < 1 || gene.size > 10)
  ) return null;
  return {
    name: gene.name,
    count: gene.count,
    ...(gene.scaling_count === undefined ? {} : { scaling_count: gene.scaling_count }),
    enabled: gene.enabled ?? true,
    size: gene.size ?? groupSize
  };
}

function normalizeGroup(value: unknown, index: number): TranscriptColorGroup | null {
  if (!value || typeof value !== "object") return null;
  const group = value as Partial<TranscriptColorGroup> & { name?: unknown; enabled?: unknown };
  if (!(
    typeof group.id === "string" &&
    group.id.length > 0 &&
    typeof group.color === "string" &&
    COLOR_PATTERN.test(group.color) &&
    typeof group.size === "number" &&
    Number.isFinite(group.size) &&
    group.size >= 1 &&
    group.size <= 10 &&
    Array.isArray(group.genes)
  )) return null;
  if (
    group.name !== undefined &&
    (typeof group.name !== "string" || group.name.trim().length === 0 || group.name.length > 80)
  ) return null;
  if (group.enabled !== undefined && typeof group.enabled !== "boolean") return null;
  const genes = group.genes.map((gene) => normalizeGene(gene, group.size!));
  if (genes.some((gene) => gene === null)) return null;
  return {
    id: group.id,
    name: typeof group.name === "string" ? group.name.trim() : `Colour ${index + 1}`,
    color: group.color,
    size: group.size,
    enabled: group.enabled ?? true,
    genes: genes as TranscriptGene[]
  };
}

export function normalizeOverlayViewState(value: unknown): OverlayViewState | null {
  if (!value || typeof value !== "object") return null;
  const state = value as Partial<OverlayViewState>;
  if (!Array.isArray(state.groups) || state.groups.length > MAX_OVERLAY_GENES) return null;
  const groups = state.groups.map(normalizeGroup);
  if (groups.some((group) => group === null)) return null;
  const normalized = groups as TranscriptColorGroup[];
  const ids = normalized.map((group) => group.id);
  const genes = normalized.flatMap((group) => group.genes.map((gene) => gene.name));
  if (
    genes.length > MAX_OVERLAY_GENES ||
    new Set(ids).size !== ids.length ||
    new Set(genes).size !== genes.length
  ) return null;
  return { groups: normalized };
}

export function restoredGeneNames(state: OverlayViewState): string[] {
  return [...new Set(state.groups.flatMap((group) => group.genes.map((gene) => gene.name)))];
}

export async function refreshRestoredOverlayCategories(
  restoredNames: Iterable<string>,
  loadCategory: (name: string) => Promise<OverlayCategory | null>
): Promise<{ categories: OverlayCategory[]; failedNames: string[] }> {
  const names = [...new Set(restoredNames)];
  const results = await Promise.allSettled(names.map(loadCategory));
  return {
    categories: results.flatMap((result) =>
      result.status === "fulfilled" && result.value !== null ? [result.value] : []
    ),
    failedNames: names.filter((_, index) => results[index].status === "rejected")
  };
}

export function mergeRestoredOverlayCategories(
  current: OverlayViewState,
  restoredNames: Iterable<string>,
  categories: OverlayCategory[],
  failedNames: Iterable<string> = []
): OverlayViewState {
  const restored = new Set(restoredNames);
  const failed = new Set(failedNames);
  const fresh = new Map(
    categories
      .filter((category) => category.scaling_count !== undefined)
      .map((category) => [category.name, category])
  );
  return {
    groups: current.groups.map((group) => ({
      ...group,
      genes: group.genes.flatMap((gene) => {
        if (!restored.has(gene.name)) return [gene];
        const category = fresh.get(gene.name);
        if (!category) return failed.has(gene.name) ? [gene] : [];
        return [{
          name: category.name,
          count: category.count,
          ...(category.scaling_count === undefined
            ? {}
            : { scaling_count: category.scaling_count }),
          enabled: gene.enabled,
          size: gene.size
        }];
      })
    }))
  };
}

export function emptyOverlayViewStates(project: ProjectDetail): OverlayViewStates {
  return Object.fromEntries(
    project.overlays.map((overlay) => [overlay.overlay_id, { groups: [] }])
  );
}

export function loadOverlayViewStates(project: ProjectDetail, mode: WorkingMode = "annotation"): OverlayViewStates {
  const empty = emptyOverlayViewStates(project);
  try {
    const stored = window.localStorage.getItem(preferenceKey(project.project_id, mode));
    if (!stored) return empty;
    const parsed: unknown = JSON.parse(stored);
    if (!parsed || typeof parsed !== "object") return empty;
    for (const overlay of project.overlays) {
      const candidate = (parsed as Record<string, unknown>)[overlay.overlay_id];
      const normalized = normalizeOverlayViewState(candidate);
      if (normalized) empty[overlay.overlay_id] = normalized;
    }
  } catch {
    return empty;
  }
  return empty;
}

export function persistableOverlayViewStates(states: OverlayViewStates): OverlayViewStates {
  return Object.fromEntries(
    Object.entries(states).map(([overlayId, state]) => [
      overlayId,
      {
        groups: state.groups.map((group) => ({
          ...group,
          genes: group.genes.map((gene) => {
            const persisted = { ...gene };
            delete persisted.scaling_count;
            return persisted;
          })
        }))
      }
    ])
  );
}

export function saveOverlayViewStates(projectId: string, states: OverlayViewStates, mode: WorkingMode = "annotation"): void {
  try {
    window.localStorage.setItem(
      preferenceKey(projectId, mode), JSON.stringify(persistableOverlayViewStates(states))
    );
  } catch {
    // Annotation must remain usable when storage is disabled or full.
  }
}

function profilePreferenceKey(projectId: string): string {
  return `bruegel.ui.cell-nucleus.v1:${projectId}`;
}

export function loadProfileViewPreferences(project: ProjectDetail): ProfileViewPreferences {
  const fallback: ProfileViewPreferences = {
    colorMode: "type",
    lineWeight: "standard",
    layers: {},
    cellViewColorBy: "cell_type",
    cellViewGene: null
  };
  try {
    const stored = window.localStorage.getItem(profilePreferenceKey(project.project_id));
    if (!stored) return fallback;
    const parsed = JSON.parse(stored) as Record<string, unknown>;
    const colorMode = ["type", "uncertainty", "uniform"].includes(String(parsed.colorMode))
      ? parsed.colorMode as ProfileDisplayMode
      : "type";
    const lineWeight = parsed.lineWeight === "bold" ? "bold" : "standard";
    const cellViewColorBy = parsed.cellViewColorBy === "gene_density" ? "gene_density" : "cell_type";
    const cellViewGene = typeof parsed.cellViewGene === "string" && parsed.cellViewGene.length <= 256
      ? parsed.cellViewGene
      : null;
    const knownKeys = new Set([
      ...project.rasters.map((item) => `raster:${item.raster_id}`),
      ...project.overlays.map((item) => `overlay:${item.overlay_id}`),
      ...project.expressions.map((item) => `expression:${item.expression_id}`),
      ...project.groups.map((item) => `group:${item.group_id}`)
    ]);
    const layers: LayerSettings = {};
    if (parsed.layers && typeof parsed.layers === "object") {
      for (const [key, value] of Object.entries(parsed.layers)) {
        if (!knownKeys.has(key) || !value || typeof value !== "object") continue;
        const setting = value as Record<string, unknown>;
        if (
          typeof setting.visible === "boolean" &&
          typeof setting.opacity === "number" &&
          Number.isFinite(setting.opacity) &&
          setting.opacity >= 0 &&
          setting.opacity <= 1
        ) layers[key] = { visible: setting.visible, opacity: setting.opacity };
      }
    }
    return {
      colorMode,
      lineWeight,
      layers,
      cellViewColorBy,
      cellViewGene
    };
  } catch {
    return fallback;
  }
}

export function saveProfileViewPreferences(
  projectId: string,
  preferences: ProfileViewPreferences
): void {
  try {
    window.localStorage.setItem(profilePreferenceKey(projectId), JSON.stringify(preferences));
  } catch {
    // Annotation must remain usable when storage is disabled or full.
  }
}

export function loadViewerPreferences(project: ProjectDetail): ViewerPreferences {
  const polygonGroups = project.groups.filter((group) => group.geometry_types.includes("polygon"));
  const fallback: ViewerPreferences = {
    mode: project.default_mode ?? (project.groups.some((group) => group.editable) ? "annotation" : "exploration"),
    view: "standard",
    segmentationGroupId: polygonGroups.find((group) => group.group_id === project.annotation_profile?.group_id)?.group_id
      ?? polygonGroups[0]?.group_id ?? null
  };
  try {
    const stored = window.localStorage.getItem(`bruegel.ui.viewer.v1:${project.project_id}`);
    if (!stored) {
      // Preserve the user's existing cell-view preference when moving to independent views.
      const previous = JSON.parse(window.localStorage.getItem(profilePreferenceKey(project.project_id)) ?? "{}");
      return previous.cellViewEnabled && fallback.segmentationGroupId
        ? { ...fallback, view: "segmentation" } : fallback;
    }
    const parsed = JSON.parse(stored);
    return {
      mode: parsed.mode === "annotation" || parsed.mode === "exploration" || parsed.mode === "comparison" ? parsed.mode : fallback.mode,
      view: parsed.view === "segmentation" && polygonGroups.length > 0 ? "segmentation" : "standard",
      segmentationGroupId: polygonGroups.some((group) => group.group_id === parsed.segmentationGroupId)
        ? parsed.segmentationGroupId : fallback.segmentationGroupId
    };
  } catch { return fallback; }
}

export function saveViewerPreferences(projectId: string, preferences: ViewerPreferences): void {
  try {
    window.localStorage.setItem(`bruegel.ui.viewer.v1:${projectId}`, JSON.stringify(preferences));
  } catch {
    // Viewing remains available when browser storage is disabled.
  }
}

// Shared across projects: how an annotator draws is a habit, not a property of the data.
export interface DrawingPreferences {
  freehand: boolean;
  // Cut a newly drawn cell, nucleus or empty region back where it overlaps existing ones.
  autoTrim: boolean;
  // Screen pixels at the zoom an outline is drawn; 0 turns the step off.
  trimWidth: number;
  smoothing: number;
  // Screen pixels along the outline over which a dragged vertex pulls its neighbours; 0 moves it alone.
  vertexPull: number;
  // Grow a new or grown cell over nuclei lying at least `includeShare` (0 to 1) inside it.
  autoInclude: boolean;
  includeShare: number;
}

const DRAWING_PREFERENCES_KEY = "bruegel.ui.drawing.v2";
export const DEFAULT_DRAWING_PREFERENCES: DrawingPreferences = { freehand: false, autoTrim: true, trimWidth: 4, smoothing: 3, vertexPull: 40, autoInclude: true, includeShare: 0.5 };
export const MAX_VERTEX_PULL = 200;

function screenDistance(value: unknown, fallback: number, maximum = 20): number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= maximum ? value : fallback;
}

export function loadDrawingPreferences(): DrawingPreferences {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(DRAWING_PREFERENCES_KEY) ?? "{}");
    return {
      freehand: typeof parsed.freehand === "boolean" ? parsed.freehand : DEFAULT_DRAWING_PREFERENCES.freehand,
      autoTrim: typeof parsed.autoTrim === "boolean" ? parsed.autoTrim : DEFAULT_DRAWING_PREFERENCES.autoTrim,
      trimWidth: screenDistance(parsed.trimWidth, DEFAULT_DRAWING_PREFERENCES.trimWidth),
      smoothing: screenDistance(parsed.smoothing, DEFAULT_DRAWING_PREFERENCES.smoothing),
      vertexPull: screenDistance(parsed.vertexPull, DEFAULT_DRAWING_PREFERENCES.vertexPull, MAX_VERTEX_PULL),
      autoInclude: typeof parsed.autoInclude === "boolean" ? parsed.autoInclude : DEFAULT_DRAWING_PREFERENCES.autoInclude,
      includeShare: typeof parsed.includeShare === "number" && parsed.includeShare >= 0.1 && parsed.includeShare <= 0.95
        ? parsed.includeShare
        : DEFAULT_DRAWING_PREFERENCES.includeShare
    };
  } catch { return DEFAULT_DRAWING_PREFERENCES; }
}

export function saveDrawingPreferences(preferences: DrawingPreferences): void {
  try {
    window.localStorage.setItem(DRAWING_PREFERENCES_KEY, JSON.stringify(preferences));
  } catch {
    // Drawing remains available when browser storage is disabled.
  }
}


/** Where the map was (map coordinates) and how far zoomed: opened again, a project starts
 * there. Kept per project in this browser. */
export interface MapPlace {
  center: [number, number];
  resolution: number;
}

function placeKey(projectId: string): string {
  return `bruegel.ui.place.v1:${projectId}`;
}

export function loadMapPlace(projectId: string): MapPlace | null {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(placeKey(projectId)) ?? "null");
    if (
      parsed &&
      Array.isArray(parsed.center) &&
      parsed.center.length === 2 &&
      parsed.center.every((value: unknown) => typeof value === "number" && Number.isFinite(value)) &&
      typeof parsed.resolution === "number" &&
      Number.isFinite(parsed.resolution) &&
      parsed.resolution > 0
    ) {
      return { center: [parsed.center[0], parsed.center[1]], resolution: parsed.resolution };
    }
  } catch {
    // An unreadable place is no place: the map starts on the whole field.
  }
  return null;
}

export function saveMapPlace(projectId: string, place: MapPlace): void {
  try {
    window.localStorage.setItem(placeKey(projectId), JSON.stringify(place));
  } catch {
    // Viewing remains available when browser storage is disabled or full.
  }
}

function expressionKey(projectId: string): string {
  return `bruegel.ui.expression.v1:${projectId}`;
}

/** What a layer's start genes are, to know whether a browser's genes began as these. */
export function startGenesKey(expression: ExpressionLayerSpec): string {
  return JSON.stringify((expression.genes ?? []).map((gene) =>
    gene.set
      ? [gene.set.features.map((feature) => feature.feature_index), gene.color, gene.vmin, gene.vmax, gene.size ?? 1, gene.visible ?? true]
      : [gene.feature.feature_index, gene.color, gene.vmin, gene.vmax, gene.size ?? 1, gene.visible ?? true]));
}

/** A layer as its project's config starts it: its start genes, or none. */
export function startExpressionViewState(expression: ExpressionLayerSpec): ExpressionViewState {
  const genes = (expression.genes ?? []).map((gene) => ({
    feature: gene.feature,
    color: gene.color,
    vmin: String(gene.vmin),
    vmax: String(gene.vmax),
    ...(gene.set ? { set: { name: gene.set.name, features: gene.set.features } } : {}),
    ...(gene.size ? { size: gene.size } : {}),
    ...(gene.visible === false ? { hidden: true } : {})
  }));
  return genes.length ? { genes, from: startGenesKey(expression) } : { genes };
}

/** The genes and marker sets each expression layer showed (an added layer by its own id),
 * with their colours and ranges, as this browser last had them; a layer whose config names
 * start genes other than those it began as starts from the config's. */
export function loadExpressionViewStates(project: ProjectDetail): ExpressionViewStates {
  const states: ExpressionViewStates = Object.fromEntries(
    project.expressions.map((expression) => [expression.expression_id, startExpressionViewState(expression)])
  );
  const starts = new Map(project.expressions.map((expression) => [expression.expression_id, startGenesKey(expression)]));
  const expressionIds = new Set(project.expressions.map((expression) => expression.expression_id));
  const isFeature = (feature: unknown): feature is ExpressionGene["feature"] =>
    Boolean(feature) &&
    Number.isInteger((feature as ExpressionGene["feature"]).feature_index) &&
    typeof (feature as ExpressionGene["feature"]).feature_id === "string";
  try {
    const parsed = JSON.parse(window.localStorage.getItem(expressionKey(project.project_id)) ?? "null");
    if (!parsed || typeof parsed !== "object") return states;
    for (const [layerId, value] of Object.entries(parsed as Record<string, { genes?: unknown; from?: unknown }>)) {
      if (!expressionIds.has(layerId.split("~")[0])) continue;
      const start = starts.get(layerId);
      if (start !== undefined && start !== "[]" && value?.from !== start) continue;
      const stored = value?.genes;
      if (!Array.isArray(stored)) continue;
      const genes: ExpressionGene[] = [];
      for (const gene of stored.slice(0, 12)) {
        if (
          isFeature(gene?.feature) &&
          typeof gene.color === "string" &&
          COLOR_PATTERN.test(gene.color) &&
          typeof gene.vmin === "string" &&
          typeof gene.vmax === "string"
        ) {
          const set = gene.set;
          const validSet = set && typeof set.name === "string" && Array.isArray(set.features) &&
            set.features.length > 0 && set.features.every(isFeature);
          if (set && !validSet) continue;
          genes.push({
            feature: gene.feature,
            color: gene.color,
            vmin: gene.vmin,
            vmax: gene.vmax,
            ...(validSet ? { set: { name: set.name, features: set.features } } : {}),
            ...(typeof gene.size === "number" && gene.size >= 0.1 && gene.size <= 5 ? { size: gene.size } : {})
          });
        }
      }
      states[layerId] = typeof value?.from === "string" ? { genes, from: value.from } : { genes };
    }
  } catch {
    // Unreadable: the layers start without genes.
  }
  return states;
}

export function saveExpressionViewStates(projectId: string, states: ExpressionViewStates): void {
  try {
    window.localStorage.setItem(expressionKey(projectId), JSON.stringify(states));
  } catch {
    // Viewing remains available when browser storage is disabled or full.
  }
}

function rasterChannelsKey(projectId: string): string {
  return `bruegel.ui.raster-channels.v1:${projectId}`;
}

/** What a raster's configured channels are, to know whether a browser's began as these. */
function startChannelsKey(raster: RasterLayerSpec): string {
  return JSON.stringify(raster.channel_display ?? []);
}

export function startRasterChannels(raster: RasterLayerSpec): RasterChannelsState {
  return {
    channels: (raster.channel_display ?? []).map((channel) => ({
      index: channel.index,
      name: channel.name,
      color: channel.color,
      vmin: String(channel.vmin),
      vmax: String(channel.vmax),
      visible: channel.visible
    })),
    from: startChannelsKey(raster)
  };
}

/** Each fluorescence raster's channels as this browser last showed them, unless the project
 * names other channels now. */
export function loadRasterChannelStates(project: ProjectDetail): RasterChannelStates {
  const states: RasterChannelStates = Object.fromEntries(
    project.rasters
      .filter((raster) => (raster.channel_display ?? []).length > 0)
      .map((raster) => [raster.raster_id, startRasterChannels(raster)])
  );
  try {
    const parsed = JSON.parse(window.localStorage.getItem(rasterChannelsKey(project.project_id)) ?? "null");
    if (!parsed || typeof parsed !== "object") return states;
    for (const [rasterId, value] of Object.entries(parsed as Record<string, RasterChannelsState>)) {
      const start = states[rasterId];
      if (!start || value?.from !== start.from || !Array.isArray(value.channels)) continue;
      const known = new Map(start.channels.map((channel) => [channel.index, channel]));
      const channels = value.channels.filter(
        (channel) =>
          known.has(channel?.index) &&
          typeof channel.color === "string" &&
          COLOR_PATTERN.test(channel.color) &&
          typeof channel.vmin === "string" &&
          typeof channel.vmax === "string" &&
          typeof channel.visible === "boolean"
      );
      if (channels.length === start.channels.length) {
        states[rasterId] = { channels: channels.map((c) => ({ ...c, name: known.get(c.index)!.name })), from: start.from };
      }
    }
  } catch {
    // Browser storage can be unavailable; the project's channels are used then.
  }
  return states;
}

export function saveRasterChannelStates(projectId: string, states: RasterChannelStates): void {
  try {
    window.localStorage.setItem(rasterChannelsKey(projectId), JSON.stringify(states));
  } catch {
    // Viewing remains available when browser storage is disabled or full.
  }
}

function transcriptsKey(projectId: string): string {
  return `bruegel.ui.transcripts.v1:${projectId}`;
}

export function startTranscriptViewState(spec: TranscriptLayerSpec): TranscriptViewState {
  return {
    genes: spec.genes.map((g) => ({ gene: g.gene, color: g.color, size: g.size })),
    all: { enabled: false, color: "#d9d9d9", size: 2 },
    planes: null,
    score_min: null,
    from: JSON.stringify(spec.genes.map((g) => [g.gene.name, g.color, g.size]))
  };
}

/** Each puncta layer as this browser last showed it, unless the project names other start
 * genes now. */
export function loadTranscriptViewStates(project: ProjectDetail): TranscriptViewStates {
  const states: TranscriptViewStates = Object.fromEntries(
    (project.transcripts ?? []).map((spec) => [spec.layer_id, startTranscriptViewState(spec)])
  );
  try {
    const parsed = JSON.parse(window.localStorage.getItem(transcriptsKey(project.project_id)) ?? "null");
    if (!parsed || typeof parsed !== "object") return states;
    for (const [layerId, value] of Object.entries(parsed as Record<string, TranscriptViewState>)) {
      const start = states[layerId];
      if (!start || value?.from !== start.from || !Array.isArray(value.genes)) continue;
      const genes = value.genes.filter(
        (g) => g && typeof g.gene?.index === "number" && typeof g.gene?.name === "string" && typeof g.color === "string" && COLOR_PATTERN.test(g.color) && typeof g.size === "number"
      );
      const all = value.all && typeof value.all.enabled === "boolean" && COLOR_PATTERN.test(value.all.color ?? "") ? value.all : start.all;
      const planes = Array.isArray(value.planes) && value.planes.length === 2 ? (value.planes as [number, number]) : null;
      const offered = (project.transcripts ?? []).find((spec) => spec.layer_id === layerId)?.certainty ?? [];
      const score_min = typeof value.score_min === "number" && offered.some((c) => c.score === value.score_min) ? value.score_min : null;
      states[layerId] = { genes, all, planes, score_min, from: start.from };
    }
  } catch {
    // Browser storage can be unavailable; the project's start genes are used then.
  }
  return states;
}

function cellsKey(projectId: string): string {
  return `bruegel.ui.cells.v1:${projectId}`;
}

/** Each cell layer as this browser last showed it (what colours it, its colours and hidden
 * types), else as the project opens it. */
export function loadCellViewStates(project: ProjectDetail): CellViewStates {
  const states: CellViewStates = Object.fromEntries((project.cells ?? []).map((spec) => [spec.layer_id, startCellViewState(spec)]));
  try {
    const parsed = JSON.parse(window.localStorage.getItem(cellsKey(project.project_id)) ?? "null");
    if (!parsed || typeof parsed !== "object") return states;
    for (const [layerId, value] of Object.entries(parsed as Record<string, Partial<CellViewState>>)) {
      const spec = (project.cells ?? []).find((item) => item.layer_id === layerId);
      const start = states[layerId];
      if (!spec || !start || !value) continue;
      const by = typeof value.color_by === "string" && spec.types.some((t) => t.types_id === value.color_by) ? value.color_by : value.color_by === null ? null : start.color_by;
      states[layerId] = {
        color: typeof value.color === "string" && COLOR_PATTERN.test(value.color) ? value.color : start.color,
        color_by: by,
        gene: typeof value.gene === "string" && spec.gene_url ? value.gene : null,
        fill: typeof value.fill === "number" && value.fill >= 0 && value.fill <= 1 ? value.fill : start.fill,
        hidden: value.hidden && typeof value.hidden === "object" ? value.hidden : {},
        colors: value.colors && typeof value.colors === "object" ? value.colors : {}
      };
    }
  } catch {
    // Browser storage can be unavailable; the project's start is used then.
  }
  return states;
}

export function saveCellViewStates(projectId: string, states: CellViewStates): void {
  try {
    window.localStorage.setItem(cellsKey(projectId), JSON.stringify(states));
  } catch {
    // Viewing remains available when browser storage is disabled or full.
  }
}

export function saveTranscriptViewStates(projectId: string, states: TranscriptViewStates): void {
  try {
    window.localStorage.setItem(transcriptsKey(projectId), JSON.stringify(states));
  } catch {
    // Viewing remains available when browser storage is disabled or full.
  }
}
