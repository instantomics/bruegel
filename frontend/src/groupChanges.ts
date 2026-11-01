import type { Feature, FeatureCollection, GeoJsonProperties, Geometry } from "geojson";

type Collection = FeatureCollection<Geometry, GeoJsonProperties>;
type AnyFeature = Feature<Geometry, GeoJsonProperties>;

export interface GroupChanges {
  upsert: AnyFeature[];
  delete: string[];
}

const REMEMBERED_REVISIONS = 4;

function featureId(feature: AnyFeature): string {
  const id = feature.id ?? feature.properties?.instance_id;
  return typeof id === "string" ? id : String(id);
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

/** The shapes added, changed or removed in `local` relative to the server copy `base`. */
export function groupChanges(base: Collection, local: Collection): GroupChanges {
  const previous = new Map(base.features.map((feature) => [featureId(feature), feature]));
  const upsert: AnyFeature[] = [];
  const kept = new Set<string>();
  for (const feature of local.features) {
    const id = featureId(feature);
    kept.add(id);
    const before = previous.get(id);
    if (before !== feature && (!before || canonicalJson(before) !== canonicalJson(feature))) {
      upsert.push(feature);
    }
  }
  return { upsert, delete: [...previous.keys()].filter((id) => !kept.has(id)) };
}

/** The server's new copy: `base` with its reply applied, in the server's ID order. */
export function applyGroupChanges(base: Collection, changed: AnyFeature[], deleted: string[]): Collection {
  const features = new Map(base.features.map((feature) => [featureId(feature), feature]));
  for (const id of deleted) features.delete(id);
  for (const feature of changed) features.set(featureId(feature), feature);
  const ids = [...features.keys()].sort((left, right) => (left < right ? -1 : left > right ? 1 : 0));
  return { ...base, features: ids.map((id) => features.get(id)!) };
}

/** Recent server copies per group and revision; a save diffs against the copy its revision names. */
export class ServerCopies {
  private readonly copies = new Map<string, Map<string, Collection>>();

  remember(groupId: string, revision: string, geojson: Collection): void {
    const revisions = this.copies.get(groupId) ?? new Map<string, Collection>();
    revisions.delete(revision);
    revisions.set(revision, geojson);
    while (revisions.size > REMEMBERED_REVISIONS) revisions.delete(revisions.keys().next().value!);
    this.copies.set(groupId, revisions);
  }

  get(groupId: string, revision: string): Collection | undefined {
    return this.copies.get(groupId)?.get(revision);
  }
}
