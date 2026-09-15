const DENSITY_COLORS = ["#eef2f6", "#b8d8df", "#55a6a6", "#18706f", "#083b46"];

export function robustDensityMaximum(values: number[]): number {
  const finite = values.filter((value) => Number.isFinite(value) && value > 0).sort((a, b) => a - b);
  if (finite.length === 0) return 1;
  return finite[Math.ceil(finite.length * 0.95) - 1];
}

export function cellDensityColor(value: number | undefined, maximum: number): string {
  if (value === undefined || !Number.isFinite(value) || value <= 0) return DENSITY_COLORS[0];
  const normalized = Math.min(1, Math.log1p(value) / Math.log1p(Math.max(maximum, 1e-12)));
  const position = normalized * (DENSITY_COLORS.length - 1);
  const lower = Math.floor(position);
  const upper = Math.min(DENSITY_COLORS.length - 1, lower + 1);
  return interpolateHex(DENSITY_COLORS[lower], DENSITY_COLORS[upper], position - lower);
}

function interpolateHex(left: string, right: string, amount: number): string {
  const channels = [1, 3, 5].map((offset) => {
    const start = Number.parseInt(left.slice(offset, offset + 2), 16);
    const end = Number.parseInt(right.slice(offset, offset + 2), 16);
    return Math.round(start + (end - start) * amount).toString(16).padStart(2, "0");
  });
  return `#${channels.join("")}`;
}
