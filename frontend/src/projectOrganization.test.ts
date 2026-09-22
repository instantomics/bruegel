import { expect, it } from "vitest";
import { organizeProjects } from "./projectMetadataSemantics";

it("moves selected fields between folders without losing other memberships or labels", () => {
  const original = {
    a: { collection_ids: ["source", "other"], labels: { reviewed: false } },
    b: { collection_ids: ["source"], labels: {} }
  };
  const moved = organizeProjects(original, ["a"], { kind: "move", fromCollectionId: "source", collectionId: "other" });
  expect(moved.a).toEqual({ collection_ids: ["other"], labels: { reviewed: false } });
  expect(moved.b).toBe(original.b);
  expect(original.a.collection_ids).toEqual(["source", "other"]);
  const labeled = organizeProjects(moved, ["a", "new"], { kind: "label", labelId: "score", value: 0 });
  expect(labeled.a.labels).toEqual({ reviewed: false, score: 0 });
  expect(labeled.new).toEqual({ collection_ids: [], labels: { score: 0 } });
  expect(organizeProjects(labeled, ["a"], { kind: "label", labelId: "score", value: undefined }).a.labels).toEqual({ reviewed: false });
});
