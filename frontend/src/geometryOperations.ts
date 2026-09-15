import polygonClipping from "polygon-clipping";

function unionPolygons(items: polygonClipping.MultiPolygon[]): polygonClipping.MultiPolygon {
  let result: polygonClipping.MultiPolygon = [];
  for (const item of items) result = result.length === 0 ? item : polygonClipping.union(result, item);
  return result;
}

export function combinePolygonCoordinates(
  subject: polygonClipping.MultiPolygon,
  operands: polygonClipping.MultiPolygon[],
  operation: "union" | "difference"
): polygonClipping.MultiPolygon {
  if (operands.length === 0) return [];
  const combinedOperands = unionPolygons(operands);
  return operation === "union"
    ? polygonClipping.union(subject, combinedOperands)
    : polygonClipping.difference(subject, combinedOperands);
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

export function splitPolygonCoordinates(
  subject: polygonClipping.MultiPolygon,
  lines: number[][][],
  halfWidth = 0.01
): polygonClipping.MultiPolygon {
  const corridors = lines
    .map((line) => cutCorridor(line, halfWidth))
    .filter((corridor) => corridor.length > 0);
  if (corridors.length === 0) return [];
  const result = polygonClipping.difference(subject, unionPolygons(corridors));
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
  const available = polygonClipping.difference(project, unionPolygons(occupied));
  const region = available.find((polygon) => polygonContainsPoint(polygon, point));
  if (!region) return null;
  const touchesBoundary = region[0].some(([x, y]) =>
    x === xmin || x === xmax || y === ymin || y === ymax
  );
  return touchesBoundary ? null : region;
}
