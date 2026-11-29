import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { FOLDED_PANELS_KEY, defaultFoldedPanels, readFoldedPanels, storedFoldedPanels, writeFoldedPanels } from "./panelPreferences";

describe("folded panels, kept in the browser", () => {
  let store: Map<string, string>;
  beforeEach(() => {
    store = new Map<string, string>();
    vi.stubGlobal("window", { localStorage: {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => void store.set(key, value)
    } });
  });
  afterEach(() => vi.unstubAllGlobals());

  it("starts with every panel open and keeps what was folded", () => {
    expect(readFoldedPanels()).toEqual({});
    expect(storedFoldedPanels()).toBeNull(); // nothing chosen: the width decides
    expect(defaultFoldedPanels(true)).toEqual({ layers: true }); // narrow: the map first
    writeFoldedPanels({ layers: true });
    expect(readFoldedPanels()).toEqual({ layers: true });
  });

  it("ignores what it does not know", () => {
    store.set(FOLDED_PANELS_KEY, JSON.stringify({ layers: "yes", inspector: true, table: true }));
    expect(readFoldedPanels()).toEqual({ inspector: true });
    store.set(FOLDED_PANELS_KEY, "{not json");
    expect(readFoldedPanels()).toEqual({});
  });

  it("keeps nothing, and fails nothing, where the browser keeps nothing", () => {
    vi.stubGlobal("window", { localStorage: {
      getItem: () => { throw new Error("blocked"); },
      setItem: () => { throw new Error("blocked"); }
    } });
    expect(readFoldedPanels()).toEqual({});
    expect(() => writeFoldedPanels({ inspector: true })).not.toThrow();
  });
});
