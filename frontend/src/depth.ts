import type { ProjectDetail } from "./types";

export interface DepthRange { start: number; end: number }
export interface DepthAxis { positions: number[]; unit: "plane" | "µm"; initial: number; transcript_edges: number[]; initial_all?: boolean }
export interface DepthPreferences { shared: DepthRange; overrides: Record<string, DepthRange> }

export function shiftDepth(range: DepthRange, delta: number, count: number): DepthRange {
  const shift = Math.max(-range.start, Math.min(count - 1 - range.end, delta));
  return { start: range.start + shift, end: range.end + shift };
}

export function depthLabel(range: DepthRange): string {
  return range.start === range.end ? `z${range.start}` : `z${range.start}–${range.end}`;
}

export function depthUrl(url: string | undefined, range: DepthRange | null): string | undefined {
  if (!url) return url;
  const [path, query] = url.split("?");
  const params = new URLSearchParams(query);
  params.delete("depth_start"); params.delete("depth_end");
  if (range) { params.set("depth_start", String(range.start)); params.set("depth_end", String(range.end)); }
  return path + (params.size ? `?${params}` : "");
}

export function loadDepthPreferences(project: ProjectDetail): DepthPreferences | null {
  const axis = project.depth_axis;
  if (!axis) return null;
  // the slice ``initial``, or the whole depth where the project starts there
  const initial = { shared: axis.initial_all ? { start: 0, end: axis.positions.length - 1 } : { start: axis.initial, end: axis.initial }, overrides: {} };
  const valid = (r: DepthRange | undefined) => r && Number.isInteger(r.start) && Number.isInteger(r.end) && r.start >= 0 && r.end >= r.start && r.end < axis.positions.length;
  try {
    const stored = JSON.parse(localStorage.getItem(`bruegel.depth.v1:${project.project_id}`) ?? "null") as DepthPreferences | null;
    if (!stored || !valid(stored.shared)) return initial;
    const keys = new Set([...project.rasters.filter(r => r.depth).map(r => `raster:${r.raster_id}`), ...project.overlays.filter(o => o.depth).map(o => `overlay:${o.overlay_id}`)]);
    return { shared: stored.shared, overrides: Object.fromEntries(Object.entries(stored.overrides ?? {}).filter(([key, range]) => keys.has(key) && valid(range))) };
  } catch { return initial; }
}

export function depthProject(project: ProjectDetail | null, preferences: DepthPreferences | null): ProjectDetail | null {
  if (!project?.depth_axis || !preferences) return project;
  return { ...project,
    rasters: project.rasters.map(raster => raster.depth ? { ...raster,
      selected_depth: preferences.overrides[`raster:${raster.raster_id}`] ?? preferences.shared,
      tile_url: depthUrl(raster.tile_url, preferences.overrides[`raster:${raster.raster_id}`] ?? preferences.shared)!
    } : raster),
    overlays: project.overlays.map(overlay => {
      if (!overlay.depth) return overlay;
      const range = preferences.overrides[`overlay:${overlay.overlay_id}`] ?? preferences.shared;
      return { ...overlay, selected_depth: range, tile_url: depthUrl(overlay.tile_url, range)!,
        category_tile_url: depthUrl(overlay.category_tile_url ?? undefined, range),
        transcript_enrichment_url: depthUrl(overlay.transcript_enrichment_url ?? undefined, range),
        cell_density_url: depthUrl(overlay.cell_density_url ?? undefined, range)
      };
    })
  };
}
