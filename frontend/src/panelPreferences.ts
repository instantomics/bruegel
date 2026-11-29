/** Which floating panels this browser folded: kept for every project, since they are about
 *  the screen, not the data. */
export type FoldablePanel = "layers" | "inspector";
export type FoldedPanels = Partial<Record<FoldablePanel, boolean>>;

export const FOLDED_PANELS_KEY = "bruegel.ui.folded.v1";
/** At or below this width (a frame beside a host's chat) the panels would cover the map: until
 *  someone folds or unfolds a panel, the layers are folded there (as wide as it is now). */
export const NARROW_WIDTH = 1080;

export function defaultFoldedPanels(narrow: boolean): FoldedPanels {
  return narrow ? { layers: true } : {};
}

/** What this browser chose, or null when it never folded or unfolded a panel. */
export function storedFoldedPanels(): FoldedPanels | null {
  try {
    return window.localStorage.getItem(FOLDED_PANELS_KEY) === null ? null : readFoldedPanels();
  } catch {
    return null;
  }
}

export function readFoldedPanels(): FoldedPanels {
  try {
    const stored = JSON.parse(window.localStorage.getItem(FOLDED_PANELS_KEY) ?? "null") as unknown;
    if (!stored || typeof stored !== "object") return {};
    const folded: FoldedPanels = {};
    for (const panel of ["layers", "inspector"] as const) {
      if ((stored as Record<string, unknown>)[panel] === true) folded[panel] = true;
    }
    return folded;
  } catch {
    return {};
  }
}

export function writeFoldedPanels(folded: FoldedPanels): void {
  try {
    window.localStorage.setItem(FOLDED_PANELS_KEY, JSON.stringify(folded));
  } catch {
    /* A preference only: a browser that keeps nothing shows the panels open. */
  }
}
