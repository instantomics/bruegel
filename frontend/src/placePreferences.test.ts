import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { loadExpressionViewStates, loadMapPlace, saveExpressionViewStates, saveMapPlace } from "./viewPreferences";
import type { ProjectDetail } from "./types";

const project = { project_id: "CAW010", expressions: [{ expression_id: "genes" }] } as unknown as ProjectDetail;

describe("where the user was, kept in the browser", () => {
  beforeEach(() => {
    const store = new Map<string, string>();
    vi.stubGlobal("window", { localStorage: {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => void store.set(key, value),
      removeItem: (key: string) => void store.delete(key)
    } });
  });
  afterEach(() => vi.unstubAllGlobals());

  it("keeps the map's place per project", () => {
    expect(loadMapPlace("CAW010")).toBeNull();
    saveMapPlace("CAW010", { center: [7200, -7600], resolution: 2.5 });
    expect(loadMapPlace("CAW010")).toEqual({ center: [7200, -7600], resolution: 2.5 });
    expect(loadMapPlace("CAW009")).toBeNull();
    window.localStorage.setItem("bruegel.ui.place.v1:CAW009", JSON.stringify({ center: [1], resolution: -1 }));
    expect(loadMapPlace("CAW009")).toBeNull();
  });

  it("keeps the genes shown with their colours and ranges, and drops broken ones", () => {
    expect(loadExpressionViewStates(project)).toEqual({ genes: { genes: [] } });
    const clec4f = { feature_index: 6339, feature_id: "Clec4f", feature_symbol: "Clec4f", nonzero_count: 20808, default_vmin: 0, default_vmax: 4.01 };
    saveExpressionViewStates("CAW010", { genes: { genes: [
      { feature: clec4f, color: "#ffea00", vmin: "0.5", vmax: "3" },
      { feature: clec4f, color: "yellow", vmin: "0", vmax: "1" }
    ] } });
    expect(loadExpressionViewStates(project)).toEqual({ genes: { genes: [
      { feature: clec4f, color: "#ffea00", vmin: "0.5", vmax: "3" }
    ] } });
  });
});
