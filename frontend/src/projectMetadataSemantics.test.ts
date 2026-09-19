import { describe, expect, it } from "vitest";

import { reconcileProjectAssignments } from "./projectMetadataSemantics";
import type { LabelDefinition, ProjectAssignment } from "./projectManagement";

const assignment: ProjectAssignment = {
  collection_ids: ["kept", "removed"],
  labels: {
    status: "Ready",
    tags: ["A", "B"],
    note: "Exact text",
    score: 2.5,
    reviewed: true,
    deleted: "old"
  }
};

function definition(
  id: string,
  type: LabelDefinition["type"],
  choices: string[] = []
): LabelDefinition {
  return { id, name: id, type, choices };
}

describe("project assignment reconciliation", () => {
  it("preserves assignments when choices are added and prunes only removed multi-choices", () => {
    const result = reconcileProjectAssignments(
      { sample: assignment },
      [{ id: "kept" }, { id: "removed" }],
      [
        definition("status", "single_choice", ["Ready", "Blocked", "New"]),
        definition("tags", "multi_choice", ["B", "C"]),
        definition("note", "text"),
        definition("score", "number"),
        definition("reviewed", "boolean"),
        definition("deleted", "text")
      ]
    );

    expect(result.assignments.sample.labels.status).toBe("Ready");
    expect(result.assignments.sample.labels.tags).toEqual(["B"]);
    expect(result.impact).toEqual({ labelAssignments: 1, collectionMemberships: 0 });
  });

  it("retains exact compatible representations across type changes without converting values", () => {
    const result = reconcileProjectAssignments(
      { sample: assignment },
      [{ id: "kept" }, { id: "removed" }],
      [
        definition("status", "text"),
        definition("tags", "single_choice", ["A", "B"]),
        definition("note", "single_choice", ["Exact text"]),
        definition("score", "number"),
        definition("reviewed", "boolean"),
        definition("deleted", "text")
      ]
    );

    expect(result.assignments.sample.labels.status).toBe("Ready");
    expect(result.assignments.sample.labels.note).toBe("Exact text");
    expect(result.assignments.sample.labels.tags).toBeUndefined();
    expect(result.impact.labelAssignments).toBe(1);
  });

  it("reports removed definitions and collection memberships before submission", () => {
    const result = reconcileProjectAssignments(
      { sample: assignment },
      [{ id: "kept" }],
      [
        definition("status", "single_choice", ["Blocked"]),
        definition("tags", "multi_choice", ["C"]),
        definition("note", "text"),
        definition("score", "number"),
        definition("reviewed", "boolean")
      ]
    );

    expect(result.assignments.sample).toEqual({
      collection_ids: ["kept"],
      labels: { note: "Exact text", score: 2.5, reviewed: true }
    });
    expect(result.impact).toEqual({ labelAssignments: 3, collectionMemberships: 1 });
  });
});
