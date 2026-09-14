import { describe, expect, it } from "vitest";
import type polygonClipping from "polygon-clipping";
import { enclosedRegionAtPoint, splitPolygonCoordinates } from "./geometryOperations";

const square: polygonClipping.MultiPolygon = [[[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]];

describe("staged nucleus splitting", () => {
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

  it("rejects the unbounded outside component and an open enclosure", () => {
    expect(enclosedRegionAtPoint(walls, [1, 1], [0, 0, 10, 10])).toBeNull();
    expect(enclosedRegionAtPoint(walls.slice(0, 3), [5, 5], [0, 0, 10, 10])).toBeNull();
  });
});
