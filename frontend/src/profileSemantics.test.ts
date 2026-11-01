import { describe, expect, it } from "vitest";
import type { Polygon } from "geojson";
import {
  advanceTypeCommand,
  fullyContains,
  nucleusCellOverlap
} from "./profileSemantics";

function polygon(x0: number, y0: number, x1: number, y1: number): Polygon {
  return {
    type: "Polygon",
    coordinates: [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
  };
}

describe("cell/nucleus geometry semantics", () => {
  it("requires full containment rather than overlap", () => {
    expect(fullyContains(polygon(0, 0, 10, 10), polygon(2, 2, 4, 4))).toBe(true);
    expect(fullyContains(polygon(0, 0, 10, 10), polygon(8, 8, 12, 12))).toBe(false);
  });

  it("measures the share of the nucleus inside the cell", () => {
    expect(nucleusCellOverlap(polygon(0, 0, 10, 2), polygon(2, 0, 12, 1))).toBeCloseTo(0.8);
    expect(nucleusCellOverlap(polygon(0, 0, 10, 2), polygon(20, 0, 30, 1))).toBe(0);
  });

});

describe("type command parsing", () => {
  it("accepts multi-digit one-based indexes and zero clear commands", () => {
    let command = { candidate: false, digits: "" };
    command = advanceTypeCommand(command, "1", 20).command!;
    command = advanceTypeCommand(command, "2", 20).command!;
    expect(advanceTypeCommand(command, "Enter", 20)).toEqual({ command: null, value: 11 });
    expect(advanceTypeCommand({ candidate: false, digits: "" }, "0", 20)).toEqual({ command: null, value: null });
    expect(advanceTypeCommand({ candidate: true, digits: "0" }, "Enter", 20)).toEqual({ command: null, value: null });
    expect(advanceTypeCommand({ candidate: false, digits: "21" }, "Enter", 20)).toEqual({ command: null, value: undefined });
  });
});

describe("nucleus overlap on outlines the clipping library cannot resolve", () => {
  it("still finds the overlap of a nucleus trimmed onto its cell's outline", () => {
    // A real cell-nucleus pair from a kidney field: polygon-clipping throws on it unsnapped.
    const cell: Polygon = { type: "Polygon", coordinates: [[[311.5, 168.0], [314.0, 170.5], [319.0, 180.5], [318.0335407390203, 182.43291852195938], [329.24810726193766, 188.04006747154563], [330.5, 185.0], [336.0, 181.5], [337.0280775581158, 177.90172854659474], [339.8054119369507, 179.0956319328644], [340.79665933357967, 170.2620102965608], [333.1309088306778, 156.15289733579044], [325.7115771686541, 152.0784383222921], [324.0250921959036, 152.7625460979518], [322.5, 152.0], [316.7935359613944, 153.42661600965138], [313.23817057098677, 159.4518912885858], [312.0, 167.5], [311.5, 168.0]]] };
    const nucleus: Polygon = { type: "Polygon", coordinates: [[[312.0, 168.5], [320.5, 182.0], [324.5, 185.0], [330.5, 185.0], [336.0, 181.5], [338.0, 174.5], [338.0, 168.5], [334.0, 160.5], [330.5, 156.0], [322.5, 152.0], [314.5, 154.0], [313.61290322580646, 157.01612903225808], [312.0, 167.5], [312.0, 168.5]]] };
    expect(nucleusCellOverlap(cell, nucleus)).toBeCloseTo(0.9853, 3);
  });
});
