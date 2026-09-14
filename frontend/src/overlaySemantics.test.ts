import { describe, expect, it } from "vitest";
import { autoscaledDotSize } from "./overlaySemantics";

describe("transcript dot autoscaling", () => {
  it("draws rarer genes larger than frequent genes", () => {
    const counts = [100, 1_000, 10_000];
    expect(autoscaledDotSize(100, counts, 4)).toBeGreaterThan(
      autoscaledDotSize(10_000, counts, 4)
    );
    expect(autoscaledDotSize(1_000, counts, 4)).toBe(4);
  });

  it("keeps sizes bounded and leaves a lone gene at the chosen scale", () => {
    expect(autoscaledDotSize(1, [1, 1_000_000], 10)).toBe(10);
    expect(autoscaledDotSize(1_000_000, [1, 1_000_000], 1)).toBe(1);
    expect(autoscaledDotSize(50, [50], 3.5)).toBe(3.5);
  });
});
