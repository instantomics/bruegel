import type { Feature } from "geojson";
import { describe, expect, it } from "vitest";

import { zoneAt } from "./zones";

const square = (zone: string, x0: number, y0: number, x1: number, y1: number, hole?: number[]): Feature => ({
  type: "Feature",
  properties: { zone },
  geometry: {
    type: "Polygon",
    coordinates: [
      [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]],
      ...(hole ? [[[hole[0], hole[1]], [hole[2], hole[1]], [hole[2], hole[3]], [hole[0], hole[3]], [hole[0], hole[1]]]] : [])
    ]
  }
});

describe("zone at a point", () => {
  it("prefers the smallest containing zone, as the server does, and respects holes", () => {
    const zones = [square("Stroma", 0, 0, 100, 100, [60, 60, 80, 80]), square("Duct", 10, 10, 30, 30)];
    const choices = ["Duct", "Stroma"];
    expect(zoneAt(zones, choices, [20, 20])).toBe("Duct");
    expect(zoneAt(zones, choices, [50, 50])).toBe("Stroma");
    expect(zoneAt(zones, choices, [70, 70])).toBeNull();
    expect(zoneAt(zones, ["Stroma"], [20, 20])).toBe("Stroma");
  });
});
