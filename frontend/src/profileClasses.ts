/**
 * Which cells, nuclei and empty regions the map shows: hidden classes are not drawn (and so cannot
 * be clicked), and while any class is highlighted every other class is drawn faded.
 */
export interface ProfileClassView {
  hidden: ReadonlySet<string>;
  highlighted: ReadonlySet<string>;
}

export const DEFAULT_PROFILE_CLASS_VIEW: ProfileClassView = { hidden: new Set(), highlighted: new Set() };

export const NUCLEUS_CLASS = "kind:Nucleus";
export const EMPTY_CLASS = "kind:Empty";
export const UNTYPED_CLASS = "untyped";

export function cellTypeClass(cellType: string): string {
  return `type:${cellType}`;
}

/** Nuclei and empty regions form their own classes; cells and type regions go by their primary type. */
export function profileClass(kind: unknown, cellType: unknown): string {
  if (kind === "Nucleus") return NUCLEUS_CLASS;
  if (kind === "Empty") return EMPTY_CLASS;
  return typeof cellType === "string" ? cellTypeClass(cellType) : UNTYPED_CLASS;
}
