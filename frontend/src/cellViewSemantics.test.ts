import { describe, expect, it } from "vitest";
import { cellDensityColor, robustDensityMaximum } from "./cellViewSemantics";

describe("cell-view gene density", () => {
  it("uses a robust positive maximum and a monotonic log color scale", () => {
    expect(robustDensityMaximum([0, 1, 2, 3, 100])).toBe(100);
    expect(robustDensityMaximum([...Array.from({ length: 19 }, (_, index) => index + 1), 1_000])).toBe(19);
    expect(robustDensityMaximum([0, Number.NaN])).toBe(1);
    expect(cellDensityColor(0, 10)).toBe("#eef2f6");
    expect(cellDensityColor(10, 10)).toBe("#083b46");
    expect(cellDensityColor(100, 10)).toBe("#083b46");
    expect(cellDensityColor(1, 10)).not.toBe(cellDensityColor(5, 10));
  });
});
