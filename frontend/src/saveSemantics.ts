export function savedGroupNeedsRehydration(
  current: unknown,
  saved: unknown,
  sameVersion: boolean,
  modifying: boolean
): boolean {
  return sameVersion && !modifying && canonicalJson(current) !== canonicalJson(saved);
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
