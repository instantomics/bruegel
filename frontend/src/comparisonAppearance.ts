import type { ComparisonStatus } from "./types";

export const comparisonPatterns: Record<ComparisonStatus, { label: string; meaning: string }> = {
  agreement: { label: "Solid fill", meaning: "Matched; predicted top type is accepted by the manual typing." },
  disagreement: { label: "Cross-hatched", meaning: "Matched geometrically, but the predicted top type is not accepted." },
  unmatched_reference: { label: "Diagonal lines · solid outline", meaning: "Manual cell without a one-to-one prediction at IoU ≥ 0.5." },
  unmatched_prediction: { label: "Diagonal lines · dashed outline", meaning: "Prediction without a manual match; not necessarily a false positive." },
  untyped: { label: "Dotted", meaning: "Matched geometrically, but one side has no comparable type." }
};

const fills = new Map<string, string | CanvasPattern>();

export function comparisonFill(status: ComparisonStatus, color: string, referenceColor = color): string | CanvasPattern {
  const key = `${status}:${color}:${referenceColor}`;
  const cached = fills.get(key);
  if (cached) return cached;
  if (status === "agreement") return `${color}60`;
  const tile = document.createElement("canvas");
  tile.width = tile.height = 12;
  const context = tile.getContext("2d");
  if (!context) return `${color}30`;
  context.fillStyle = `${color}15`;
  context.fillRect(0, 0, 12, 12);
  context.strokeStyle = `${color}cc`;
  context.fillStyle = `${color}cc`;
  context.lineWidth = 1.5;
  if (status === "untyped") {
    context.beginPath();
    context.arc(6, 6, 1.7, 0, 2 * Math.PI);
    context.fill();
  } else {
    for (const offset of [-12, 0, 12]) {
      context.beginPath();
      context.moveTo(offset, 12);
      context.lineTo(offset + 12, 0);
      context.stroke();
      if (status === "disagreement") {
        context.beginPath();
        context.strokeStyle = `${referenceColor}cc`;
        context.moveTo(offset, 0);
        context.lineTo(offset + 12, 12);
        context.stroke();
        context.strokeStyle = `${color}cc`;
      }
    }
  }
  const fill = context.createPattern(tile, "repeat") ?? `${color}30`;
  fills.set(key, fill);
  return fill;
}
