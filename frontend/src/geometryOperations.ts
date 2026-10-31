import polygonClipping from "polygon-clipping";

const SNAP_GRID = 1e-6;

function snapped(polygons: polygonClipping.MultiPolygon): polygonClipping.MultiPolygon {
  return polygons.map((polygon) => polygon.map((ring) => ring.map(
    ([x, y]) => [Math.round(x / SNAP_GRID) * SNAP_GRID, Math.round(y / SNAP_GRID) * SNAP_GRID] as polygonClipping.Pair
  )));
}

/**
 * One boolean operation over all operands at once. polygon-clipping can fail to close a ring on
 * nearly coincident edges of neighbouring cells; a retry on a fine grid gets past those cases.
 */
export function clipPolygons(
  operation: "union" | "difference" | "intersection",
  subject: polygonClipping.MultiPolygon,
  ...operands: polygonClipping.MultiPolygon[]
): polygonClipping.MultiPolygon {
  try {
    return polygonClipping[operation](subject, ...operands);
  } catch {
    return polygonClipping[operation](snapped(subject), ...operands.map(snapped));
  }
}

function unionPolygons(items: polygonClipping.MultiPolygon[]): polygonClipping.MultiPolygon {
  return items.length === 0 ? [] : clipPolygons("union", items[0], ...items.slice(1));
}

export function combinePolygonCoordinates(
  subject: polygonClipping.MultiPolygon,
  operands: polygonClipping.MultiPolygon[],
  operation: "union" | "difference"
): polygonClipping.MultiPolygon {
  if (operands.length === 0) return [];
  return clipPolygons(operation, subject, ...operands);
}

function cutCorridor(coordinates: number[][], halfWidth: number): polygonClipping.MultiPolygon {
  const polygons: polygonClipping.MultiPolygon[] = [];
  for (let index = 1; index < coordinates.length; index += 1) {
    const [x1, y1] = coordinates[index - 1];
    const [x2, y2] = coordinates[index];
    const length = Math.hypot(x2 - x1, y2 - y1);
    if (length === 0) continue;
    const px = -(y2 - y1) / length * halfWidth;
    const py = (x2 - x1) / length * halfWidth;
    polygons.push([[[
      [x1 + px, y1 + py],
      [x2 + px, y2 + py],
      [x2 - px, y2 - py],
      [x1 - px, y1 - py],
      [x1 + px, y1 + py]
    ]]]);
  }
  for (const [x, y] of coordinates) {
    polygons.push([[[
      [x - halfWidth, y - halfWidth],
      [x + halfWidth, y - halfWidth],
      [x + halfWidth, y + halfWidth],
      [x - halfWidth, y + halfWidth],
      [x - halfWidth, y - halfWidth]
    ]]]);
  }
  return unionPolygons(polygons);
}

function circle(x: number, y: number, radius: number, segments = 16): polygonClipping.MultiPolygon {
  const ring: polygonClipping.Ring = Array.from({ length: segments }, (_, index) => {
    const angle = 2 * Math.PI * index / segments;
    return [x + Math.cos(angle) * radius, y + Math.sin(angle) * radius] as [number, number];
  });
  ring.push([...ring[0]]);
  return [[ring]];
}

function bufferedPolygon(
  subject: polygonClipping.MultiPolygon,
  distance: number
): polygonClipping.MultiPolygon {
  const additions: polygonClipping.MultiPolygon[] = [subject];
  for (const polygon of subject) {
    for (const ring of polygon) {
      additions.push(cutCorridor(ring, distance));
      for (const [x, y] of ring) additions.push(circle(x, y, distance));
    }
  }
  return unionPolygons(additions);
}

export function growPolygonCoordinates(
  subject: polygonClipping.MultiPolygon,
  obstacles: polygonClipping.MultiPolygon[],
  extent: [number, number, number, number],
  distance: number
): polygonClipping.MultiPolygon {
  if (!(distance > 0)) throw new Error("Growth distance must be positive.");
  const [xmin, ymin, xmax, ymax] = extent;
  const project: polygonClipping.MultiPolygon = [[[
    [xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax], [xmin, ymin]
  ]]];
  const buffered = bufferedPolygon(subject, distance);
  const available = obstacles.length > 0
    ? clipPolygons("difference", buffered, ...obstacles)
    : buffered;
  return clipPolygons("intersection", project, clipPolygons("union", subject, available));
}

export function splitPolygonCoordinates(
  subject: polygonClipping.MultiPolygon,
  lines: number[][][],
  halfWidth = 0.01
): polygonClipping.MultiPolygon {
  const corridors = lines
    .map((line) => cutCorridor(line, halfWidth))
    .filter((corridor) => corridor.length > 0);
  if (corridors.length === 0) return [];
  const result = clipPolygons("difference", subject, ...corridors);
  return result.length > subject.length ? result : [];
}

function pointInRing([x, y]: number[], ring: number[][]): boolean {
  let inside = false;
  for (let index = 0, previous = ring.length - 1; index < ring.length; previous = index++) {
    const [xi, yi] = ring[index];
    const [xj, yj] = ring[previous];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
      inside = !inside;
    }
  }
  return inside;
}

function polygonContainsPoint(polygon: polygonClipping.Polygon, point: number[]): boolean {
  return Boolean(polygon[0] && pointInRing(point, polygon[0])) &&
    !polygon.slice(1).some((ring) => pointInRing(point, ring));
}

export function enclosedRegionAtPoint(
  occupied: polygonClipping.MultiPolygon[],
  point: number[],
  extent: [number, number, number, number]
): polygonClipping.Polygon | null {
  if (occupied.length === 0) return null;
  const [xmin, ymin, xmax, ymax] = extent;
  const project: polygonClipping.MultiPolygon = [[[
    [xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax], [xmin, ymin]
  ]]];
  const available = clipPolygons("difference", project, ...occupied);
  const region = available.find((polygon) => polygonContainsPoint(polygon, point));
  return region ?? null;
}

export function expandPolygonToEnclosedRegion(
  subject: polygonClipping.MultiPolygon,
  occupied: polygonClipping.MultiPolygon[],
  point: number[],
  extent: [number, number, number, number]
): polygonClipping.MultiPolygon | null {
  const region = enclosedRegionAtPoint(occupied, point, extent);
  if (!region) return null;
  const expanded = clipPolygons("union", subject, [region]);
  return expanded.length <= subject.length ? expanded : null;
}
