import type {
  OverlayCategory,
  OverlayViewState,
  OverlayViewStates,
  LayerSettings,
  ProfileDisplayMode,
  ProfileLineWeight,
  ProjectDetail,
  TranscriptColorGroup
} from "./types";

const MAX_GENES = 64;
const COLOR_PATTERN = /^#[0-9a-fA-F]{6}$/;

export interface ProfileViewPreferences {
  colorMode: ProfileDisplayMode;
  lineWeight: ProfileLineWeight;
  layers: LayerSettings;
}

function preferenceKey(projectId: string): string {
  return `bruegel.ui.transcript-colors.v1:${projectId}`;
}

function validGene(value: unknown): value is OverlayCategory {
  if (!value || typeof value !== "object") return false;
  const gene = value as Partial<OverlayCategory>;
  return (
    typeof gene.name === "string" &&
    gene.name.length > 0 &&
    gene.name.length <= 256 &&
    typeof gene.count === "number" &&
    Number.isFinite(gene.count) &&
    gene.count >= 0
  );
}

function validGroup(value: unknown): value is TranscriptColorGroup {
  if (!value || typeof value !== "object") return false;
  const group = value as Partial<TranscriptColorGroup>;
  return (
    typeof group.id === "string" &&
    group.id.length > 0 &&
    typeof group.color === "string" &&
    COLOR_PATTERN.test(group.color) &&
    typeof group.size === "number" &&
    Number.isFinite(group.size) &&
    group.size >= 1 &&
    group.size <= 10 &&
    Array.isArray(group.genes) &&
    group.genes.every(validGene)
  );
}

function validOverlayState(value: unknown): value is OverlayViewState {
  if (!value || typeof value !== "object") return false;
  const state = value as Partial<OverlayViewState>;
  if (
    !Array.isArray(state.groups) ||
    state.groups.length > MAX_GENES ||
    !state.groups.every(validGroup)
  ) return false;
  const ids = state.groups.map((group) => group.id);
  const genes = state.groups.flatMap((group) => group.genes.map((gene) => gene.name));
  return (
    genes.length <= MAX_GENES &&
    new Set(ids).size === ids.length &&
    new Set(genes).size === genes.length
  );
}

export function emptyOverlayViewStates(project: ProjectDetail): OverlayViewStates {
  return Object.fromEntries(
    project.overlays.map((overlay) => [overlay.overlay_id, { groups: [] }])
  );
}

export function loadOverlayViewStates(project: ProjectDetail): OverlayViewStates {
  const empty = emptyOverlayViewStates(project);
  try {
    const stored = window.localStorage.getItem(preferenceKey(project.project_id));
    if (!stored) return empty;
    const parsed: unknown = JSON.parse(stored);
    if (!parsed || typeof parsed !== "object") return empty;
    for (const overlay of project.overlays) {
      const candidate = (parsed as Record<string, unknown>)[overlay.overlay_id];
      if (validOverlayState(candidate)) empty[overlay.overlay_id] = candidate;
    }
  } catch {
    return empty;
  }
  return empty;
}

export function saveOverlayViewStates(projectId: string, states: OverlayViewStates): void {
  try {
    window.localStorage.setItem(preferenceKey(projectId), JSON.stringify(states));
  } catch {
    // Annotation must remain usable when storage is disabled or full.
  }
}

function profilePreferenceKey(projectId: string): string {
  return `bruegel.ui.cell-nucleus.v1:${projectId}`;
}

export function loadProfileViewPreferences(project: ProjectDetail): ProfileViewPreferences {
  const fallback: ProfileViewPreferences = { colorMode: "type", lineWeight: "standard", layers: {} };
  try {
    const stored = window.localStorage.getItem(profilePreferenceKey(project.project_id));
    if (!stored) return fallback;
    const parsed = JSON.parse(stored) as Record<string, unknown>;
    const colorMode = ["type", "uncertainty", "uniform"].includes(String(parsed.colorMode))
      ? parsed.colorMode as ProfileDisplayMode
      : "type";
    const lineWeight = parsed.lineWeight === "bold" ? "bold" : "standard";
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
    return { colorMode, lineWeight, layers };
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
