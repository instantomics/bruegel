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

function ringArea(ring: number[][]): number {
  let area = 0;
  for (let index = 1; index < ring.length; index += 1) {
    area += ring[index - 1][0] * ring[index][1] - ring[index][0] * ring[index - 1][1];
  }
  return Math.abs(area) / 2;
}

function polygonArea(polygon: polygonClipping.Polygon): number {
  return polygon.reduce((total, ring, index) => total + (index === 0 ? 1 : -1) * ringArea(ring), 0);
}

export function largestPolygon(polygons: polygonClipping.MultiPolygon): polygonClipping.Polygon | null {
  let best: polygonClipping.Polygon | null = null;
  for (const polygon of polygons) {
    if (!best || polygonArea(polygon) > polygonArea(best)) best = polygon;
  }
  return best;
}

function distanceToSegment([x, y]: number[], [x1, y1]: number[], [x2, y2]: number[]): number {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lengthSquared = dx * dx + dy * dy;
  const t = lengthSquared === 0 ? 0 : Math.max(0, Math.min(1, ((x - x1) * dx + (y - y1) * dy) / lengthSquared));
  return Math.hypot(x - (x1 + t * dx), y - (y1 + t * dy));
}

function simplifyPath(points: number[][], tolerance: number): number[][] {
  if (points.length < 3) return points;
  let farthest = 0;
  let index = 0;
  for (let candidate = 1; candidate < points.length - 1; candidate += 1) {
    const distance = distanceToSegment(points[candidate], points[0], points[points.length - 1]);
    if (distance > farthest) {
      farthest = distance;
      index = candidate;
    }
  }
  if (farthest <= tolerance) return [points[0], points[points.length - 1]];
  return [
    ...simplifyPath(points.slice(0, index + 1), tolerance).slice(0, -1),
    ...simplifyPath(points.slice(index), tolerance)
  ];
}

/** Douglas-Peucker on a closed ring, anchored at its first vertex and the vertex farthest from it. */
function simplifyRing(ring: number[][], tolerance: number): number[][] {
  const open = ring.slice(0, -1);
  if (!(tolerance > 0) || open.length <= 4) return ring;
  let anchor = 0;
  let farthest = 0;
  for (let index = 1; index < open.length; index += 1) {
    const distance = Math.hypot(open[index][0] - open[0][0], open[index][1] - open[0][1]);
    if (distance > farthest) {
      farthest = distance;
      anchor = index;
    }
  }
  const simplified = [
    ...simplifyPath(open.slice(0, anchor + 1), tolerance).slice(0, -1),
    ...simplifyPath([...open.slice(anchor), open[0]], tolerance)
  ];
  return simplified.length >= 4 ? simplified : ring;
}

function simplifyPolygon(polygon: polygonClipping.Polygon, tolerance: number): polygonClipping.Polygon | null {
  const simplified = polygon.map((ring) => simplifyRing(ring, tolerance) as polygonClipping.Ring);
  return largestPolygon(clipPolygons("union", [simplified]));
}

function segmentCrossing(a: number[], b: number[], c: number[], d: number[]): number[] | null {
  const rx = b[0] - a[0];
  const ry = b[1] - a[1];
  const sx = d[0] - c[0];
  const sy = d[1] - c[1];
  const denominator = rx * sy - ry * sx;
  if (denominator === 0) return null;
  const t = ((c[0] - a[0]) * sy - (c[1] - a[1]) * sx) / denominator;
  const u = ((c[0] - a[0]) * ry - (c[1] - a[1]) * rx) / denominator;
  return t >= 0 && t <= 1 && u >= 0 && u <= 1 ? [a[0] + t * rx, a[1] + t * ry] : null;
}

/**
 * Close a drawn path where its end crosses its beginning, dropping both overshooting stubs. The
 * crossing nearest to the two ends is used, and only when the loop it closes keeps at least half
 * of the drawn area, so an accidental small loop halfway round is not taken for the outline.
 */
function closeAtEndCrossing(ring: number[][], drawnArea: number): number[][] {
  const points = ring.slice(0, -1);
  const last = points.length - 2;
  let best: { j: number; i: number; crossing: number[] } | null = null;
  for (let i = last; i >= 2; i -= 1) {
    for (let j = 0; j < i - 1; j += 1) {
      if (best && j + last - i >= best.j + last - best.i) break;
      const crossing = segmentCrossing(points[j], points[j + 1], points[i], points[i + 1]);
      if (crossing) best = { j, i, crossing };
    }
  }
  if (!best) return ring;
  const loop = [best.crossing, ...points.slice(best.j + 1, best.i + 1), best.crossing];
  return loop.length >= 4 && ringArea(loop) >= drawnArea / 2 ? loop : ring;
}

/** Erode by `radius`, then dilate back: removes every part thinner than twice the radius. */
function openPolygon(polygon: polygonClipping.Polygon, radius: number): polygonClipping.MultiPolygon {
  const band = polygon.flatMap((ring) => [
    cutCorridor(ring, radius),
    ...ring.map(([x, y]) => circle(x, y, radius))
  ]);
  const eroded = clipPolygons("difference", [polygon], ...band);
  if (eroded.length === 0) return [];
  return clipPolygons("intersection", [polygon], bufferedPolygon(eroded, radius));
}

/**
 * Repair a hand-drawn outline. An end that overshoots the start is cut off where it crosses, other
 * self-crossings are resolved and only the largest piece is kept; parts thinner than `trimWidth`, such as the
 * spike left by missing the start, are trimmed; and vertices within `smoothing` of the outline are
 * dropped. Distances are in map units; an outline thinner than `trimWidth` everywhere is kept.
 */
export function cleanDrawnOutline(
  ring: number[][],
  trimWidth: number,
  smoothing: number
): polygonClipping.Polygon | null {
  const drawn = largestPolygon(clipPolygons("union", [[ring as polygonClipping.Ring]]));
  if (!drawn) return null;
  const closed = closeAtEndCrossing(ring, polygonArea(drawn));
  let polygon = closed === ring ? drawn : largestPolygon(clipPolygons("union", [[closed as polygonClipping.Ring]]));
  if (polygon && smoothing > 0) polygon = simplifyPolygon(polygon, smoothing);
  if (!polygon || !(trimWidth > 0)) return polygon;
  const trimmed = largestPolygon(openPolygon(polygon, trimWidth / 2));
  if (!trimmed) return polygon;
  // The opening rounds corners into arcs of many vertices; simplify those away again.
  return simplifyPolygon(trimmed, Math.max(smoothing, trimWidth / 8)) ?? trimmed;
}

/**
 * How strongly each vertex of a closed ring (first vertex repeated at the end) follows a dragged
 * vertex: 1 at the dragged vertex, falling smoothly to 0 at `radius` measured along the outline, so
 * the far side of a thin or bent shape stays put however close it lies in a straight line.
 */
export function ringPullWeights(ring: number[][], dragged: number, radius: number): number[] {
  const count = ring.length - 1;
  const along = [0];
  for (let index = 1; index <= count; index += 1) {
    along.push(along[index - 1] + Math.hypot(ring[index][0] - ring[index - 1][0], ring[index][1] - ring[index - 1][1]));
  }
  const perimeter = along[count];
  const origin = along[dragged % count];
  const weights = along.slice(0, count).map((position) => {
    const forward = Math.abs(position - origin);
    const distance = Math.min(forward, perimeter - forward);
    return distance >= radius ? 0 : (1 + Math.cos(Math.PI * distance / radius)) / 2;
  });
  weights.push(weights[0]);
  return weights;
}
