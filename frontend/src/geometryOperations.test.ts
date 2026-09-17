import { describe, expect, it } from "vitest";
import type polygonClipping from "polygon-clipping";
import {
  combinePolygonCoordinates,
  enclosedRegionAtPoint,
  expandPolygonToEnclosedRegion,
  growPolygonCoordinates,
  splitPolygonCoordinates
} from "./geometryOperations";

const square: polygonClipping.MultiPolygon = [[[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]];

describe("staged boundary splitting", () => {
  it("splits a polygon with a crossing line", () => {
    const result = splitPolygonCoordinates(square, [[[-1, 5], [11, 5]]]);
    expect(result).toHaveLength(2);
    const area = result.flatMap((polygon) => polygon).reduce((total, ring) => {
      const twiceArea = ring.reduce((sum, [x, y], index) => {
        const [nextX, nextY] = ring[(index + 1) % ring.length];
        return sum + x * nextY - nextX * y;
      }, 0);
      return total + Math.abs(twiceArea) / 2;
    }, 0);
    expect(area).toBeGreaterThan(99.7);
  });

  it("does not split for a line outside the polygon", () => {
    expect(splitPolygonCoordinates(square, [[[-1, 12], [11, 12]]], 0.1)).toEqual([]);
  });

  it("does not treat an unchanged multipart polygon as a successful split", () => {
    const multipart: polygonClipping.MultiPolygon = [
      square[0],
      rectangle(20, 20, 30, 30)[0]
    ];
    expect(splitPolygonCoordinates(multipart, [[[-1, 12], [31, 12]]], 0.1)).toEqual([]);
  });

  it("accepts a multi-vertex cut path", () => {
    const result = splitPolygonCoordinates(square, [[[-1, 7], [5, 7], [5, 3], [11, 3]]]);
    expect(result).toHaveLength(2);
  });
});

function rectangle(xmin: number, ymin: number, xmax: number, ymax: number): polygonClipping.MultiPolygon {
  return [[[[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax], [xmin, ymin]]]];
}

describe("enclosed region filling", () => {
  const walls = [
    rectangle(2, 2, 4, 8),
    rectangle(6, 2, 8, 8),
    rectangle(4, 2, 6, 4),
    rectangle(4, 6, 6, 8)
  ];

  it("returns the enclosed component containing the click", () => {
    expect(enclosedRegionAtPoint(walls, [5, 5], [0, 0, 10, 10])).toEqual([
      [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]]
    ]);
  });

  it("uses the project edge as a valid enclosing boundary", () => {
    const edgeWalls = [
      rectangle(0, 2, 4, 3),
      rectangle(0, 7, 4, 8),
      rectangle(3, 3, 4, 7)
    ];
    expect(enclosedRegionAtPoint(edgeWalls, [1, 5], [0, 0, 10, 10])).toEqual([
      [[0, 3], [3, 3], [3, 7], [0, 7], [0, 3]]
    ]);
  });

  it("requires at least one existing boundary", () => {
    expect(enclosedRegionAtPoint([], [1, 1], [0, 0, 10, 10])).toBeNull();
  });
});

describe("selected cell operations", () => {
  it("unions selected cell polygons and subtracts their combined shape", () => {
    const overlapping = rectangle(5, 0, 15, 10);
    const union = combinePolygonCoordinates(square, [overlapping], "union");
    const difference = combinePolygonCoordinates(square, [overlapping], "difference");

    expect(union).toHaveLength(1);
    expect(union[0][0]).toEqual(expect.arrayContaining([[0, 0], [15, 10]]));
    expect(difference).toEqual([[[[0, 0], [5, 0], [5, 10], [0, 10], [0, 0]]]]);
  });

  it("keeps a disconnected nucleus separate so inclusion can reject it", () => {
    expect(combinePolygonCoordinates(square, [rectangle(20, 0, 25, 5)], "union")).toHaveLength(2);
  });

  it("expands into a clicked adjacent gap but rejects a disconnected gap", () => {
    const subject = rectangle(2, 2, 4, 8);
    const walls = [
      subject,
      rectangle(6, 2, 8, 8),
      rectangle(4, 2, 6, 4),
      rectangle(4, 6, 6, 8)
    ];
    expect(expandPolygonToEnclosedRegion(subject, walls, [5, 5], [0, 0, 20, 10])).toEqual([
      [[[2, 2], [4, 2], [4, 4], [6, 4], [6, 6], [4, 6], [4, 8], [2, 8], [2, 2]]]
    ]);
    expect(expandPolygonToEnclosedRegion(
      rectangle(12, 2, 14, 8),
      walls,
      [5, 5],
      [0, 0, 20, 10]
    )).toBeNull();
  });
});

describe("cell growth", () => {
  it("grows one step without crossing cells or the project boundary", () => {
    const result = growPolygonCoordinates(
      rectangle(2, 2, 4, 4),
      [rectangle(5, 0, 8, 8)],
      [0, 0, 10, 10],
      2
    );
    const xs = result.flatMap((polygon) => polygon.flatMap((ring) => ring.map(([x]) => x)));
    const ys = result.flatMap((polygon) => polygon.flatMap((ring) => ring.map(([, y]) => y)));
    expect(Math.min(...xs)).toBe(0);
    expect(Math.max(...xs)).toBe(5);
    expect(Math.min(...ys)).toBe(0);
    expect(Math.max(...ys)).toBe(6);
  });

  it("preserves existing overlap instead of trimming the original cell", () => {
    const result = growPolygonCoordinates(square, [rectangle(8, 0, 12, 10)], [-5, -5, 15, 15], 2);
    expect(combinePolygonCoordinates(square, [result], "difference")).toEqual([]);
  });
});
