import type {
  LabelDefinition,
  ProjectAssignment,
  ProjectLabelValue
} from "./projectManagement";

export interface AssignmentPruneImpact {
  labelAssignments: number;
  collectionMemberships: number;
}

export type OrganizationChange =
  | { kind: "add" | "remove"; collectionId: string }
  | { kind: "move"; collectionId: string; fromCollectionId: string }
  | { kind: "label"; labelId: string; value: ProjectLabelValue | undefined };

/** Bulk edits change only the selected fields and the explicitly targeted metadata. */
export function organizeProjects(
  original: Record<string, ProjectAssignment>,
  projectIds: string[],
  change: OrganizationChange
): Record<string, ProjectAssignment> {
  const assignments = { ...original };
  for (const id of projectIds) {
    const assignment = original[id] ?? { collection_ids: [], labels: {} };
    let collections = [...assignment.collection_ids];
    const labels = { ...assignment.labels };
    if (change.kind === "label") {
      if (change.value === undefined) delete labels[change.labelId];
      else labels[change.labelId] = change.value;
    } else {
      if (change.kind === "remove") collections = collections.filter((id) => id !== change.collectionId);
      else {
        if (change.kind === "move") collections = collections.filter((id) => id !== change.fromCollectionId);
        if (!collections.includes(change.collectionId)) collections.push(change.collectionId);
      }
    }
    assignments[id] = { collection_ids: collections, labels };
  }
  return assignments;
}

export interface ReconciledProjectAssignments {
  assignments: Record<string, ProjectAssignment>;
  impact: AssignmentPruneImpact;
}

function valueForDefinition(
  value: ProjectLabelValue,
  definition: LabelDefinition
): ProjectLabelValue | undefined {
  if (definition.type === "single_choice") {
    return typeof value === "string" && definition.choices.includes(value) ? value : undefined;
  }
  if (definition.type === "multi_choice") {
    if (!Array.isArray(value) || value.some((item) => typeof item !== "string")) return undefined;
    const retained = value.filter((item) => definition.choices.includes(item));
    return retained.length > 0 || value.length === 0 ? retained : undefined;
  }
  if (definition.type === "text") {
    return typeof value === "string" ? value : undefined;
  }
  if (definition.type === "number") {
    return typeof value === "number" && Number.isFinite(value) ? value : undefined;
  }
  return typeof value === "boolean" ? value : undefined;
}

function valuesEqual(left: ProjectLabelValue, right: ProjectLabelValue): boolean {
  if (Array.isArray(left) && Array.isArray(right)) {
    return left.length === right.length && left.every((item, index) => item === right[index]);
  }
  return left === right;
}

/** Preserve exact compatible values and remove only data invalid under the submitted definitions. */
export function reconcileProjectAssignments(
  original: Record<string, ProjectAssignment>,
  collections: ReadonlyArray<{ id: string }>,
  definitions: LabelDefinition[]
): ReconciledProjectAssignments {
  const collectionIds = new Set(collections.map((item) => item.id));
  const definitionsById = new Map(definitions.map((item) => [item.id, item]));
  let labelAssignments = 0;
  let collectionMemberships = 0;

  const assignments = Object.fromEntries(
    Object.entries(original).map(([projectId, assignment]) => {
      const retainedCollections = assignment.collection_ids.filter((id) => collectionIds.has(id));
      collectionMemberships += assignment.collection_ids.length - retainedCollections.length;

      const labels: Record<string, ProjectLabelValue> = {};
      for (const [id, value] of Object.entries(assignment.labels)) {
        const definition = definitionsById.get(id);
        const retained = definition ? valueForDefinition(value, definition) : undefined;
        if (retained === undefined) {
          labelAssignments += 1;
        } else {
          labels[id] = retained;
          if (!valuesEqual(value, retained)) labelAssignments += 1;
        }
      }
      return [projectId, { collection_ids: retainedCollections, labels }];
    })
  );

  return {
    assignments,
    impact: { labelAssignments, collectionMemberships }
  };
}
