export function savedGroupNeedsRehydration(
  current: unknown,
  saved: unknown,
  sameVersion: boolean,
  modifying: boolean
): boolean {
  return sameVersion && !modifying && canonicalCollection(current) !== canonicalCollection(saved);
}

// The server returns features in ID order while the map keeps its own, so feature order is not a difference.
function canonicalCollection(value: unknown): string {
  const features = (value as { features?: unknown } | null)?.features;
  if (!Array.isArray(features)) return canonicalJson(value);
  return canonicalJson({ ...(value as object), features: features.map(canonicalJson).sort() });
}

function canonicalJson(value: unknown): string {
  return JSON.stringify(value, (_key, item: unknown) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) return item;
    return Object.fromEntries(
      Object.entries(item as Record<string, unknown>).sort(([left], [right]) =>
        left < right ? -1 : left > right ? 1 : 0
      )
    );
  });
}
