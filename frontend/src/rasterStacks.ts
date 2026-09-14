import type { LayerSetting, LayerSettings, RasterLayerSpec } from "./types";

export interface RasterStackPlane {
  z: number;
  raster: RasterLayerSpec;
}

export interface RasterStack {
  id: string;
  label: string;
  planes: RasterStackPlane[];
}

export interface RasterPresentation {
  stacks: RasterStack[];
  ordinary: RasterLayerSpec[];
  planes: number[];
  initialPlane: number | null;
}

const STACK_ID_PATTERN = /^(.*)-z(\d+)$/i;

function stackLabel(id: string, raster: RasterLayerSpec): string {
  const stripped = raster.label.replace(/(?:\s|[-_])+z(?:[-_ ]?plane)?\s*\d+\s*$/i, "").trim();
  const base = stripped && stripped !== raster.label ? stripped : id;
  if (base.toLowerCase() === "dapi") return "DAPI";
  if (base.toLowerCase() === "polyt") return "polyT";
  if (stripped && stripped !== raster.label) return stripped;
  return id.replaceAll(/[-_]+/g, " ");
}

export function rasterDisplayLabel(raster: RasterLayerSpec): string {
  return raster.raster_id.toLowerCase() === "mrna-density" ? "mRNA density" : raster.label;
}

export function inferRasterPresentation(rasters: RasterLayerSpec[]): RasterPresentation {
  const candidates = new Map<string, RasterStackPlane[]>();
  const unmatched: RasterLayerSpec[] = [];
  for (const raster of rasters) {
    const match = raster.raster_id.match(STACK_ID_PATTERN);
    if (!match || !match[1]) {
      unmatched.push(raster);
      continue;
    }
    const id = match[1];
    const planes = candidates.get(id) ?? [];
    planes.push({ z: Number(match[2]), raster });
    candidates.set(id, planes);
  }

  const stacks: RasterStack[] = [];
  const ordinary = [...unmatched];
  for (const [id, planes] of candidates) {
    const uniquePlanes = new Set(planes.map((plane) => plane.z));
    if (planes.length < 2 || uniquePlanes.size !== planes.length) {
      ordinary.push(...planes.map((plane) => plane.raster));
      continue;
    }
    planes.sort((left, right) => left.z - right.z);
    stacks.push({ id, label: stackLabel(id, planes[0].raster), planes });
  }

  const sharedPlanes = stacks.length === 0
    ? []
    : stacks[0].planes
        .map((plane) => plane.z)
        .filter((z) => stacks.every(
          (stack) => stack.planes.some((plane) => plane.z === z && plane.raster.available)
        ));
  const allPlanes = [...new Set(stacks.flatMap((stack) =>
    stack.planes.filter((plane) => plane.raster.available).map((plane) => plane.z)
  ))].sort(
    (left, right) => left - right
  );
  const planes = sharedPlanes.length > 0 ? sharedPlanes : allPlanes;
  const visiblePlane = planes.find((z) =>
    stacks.some((stack) => stack.planes.some((plane) => plane.z === z && plane.raster.visible))
  );

  return {
    stacks,
    ordinary,
    planes,
    initialPlane: planes.includes(3) ? 3 : visiblePlane ?? planes[0] ?? null
  };
}

export function activateRasterPlane(
  stacks: RasterStack[],
  settings: LayerSettings,
  plane: number
): LayerSettings {
  const next = { ...settings };
  for (const stack of stacks) {
    const selected = stack.planes.find((item) => item.z === plane);
    const logicalVisible = stack.planes.some(
      (item) => settings[`raster:${item.raster.raster_id}`]?.visible
    );
    const visibleSetting = stack.planes
      .map((item) => settings[`raster:${item.raster.raster_id}`])
      .find((setting): setting is LayerSetting => Boolean(setting?.visible));
    const selectedSetting = selected
      ? settings[`raster:${selected.raster.raster_id}`]
      : undefined;
    const fallbackSetting = stack.planes
      .map((item) => settings[`raster:${item.raster.raster_id}`])
      .find((setting): setting is LayerSetting => Boolean(setting));
    const opacity = visibleSetting?.opacity ?? selectedSetting?.opacity ?? fallbackSetting?.opacity ?? 1;
    for (const item of stack.planes) {
      next[`raster:${item.raster.raster_id}`] = {
        visible: logicalVisible && item.z === plane,
        opacity
      };
    }
  }
  return next;
}
