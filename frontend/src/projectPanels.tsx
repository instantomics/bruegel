import { useEffect, useMemo, useRef, useState } from "react";

import { ApiError, basePath, getPanelLibrary, getProjectPanels, putPanel, searchOverlayCategories } from "./api";
import { ANNOTATION_PALETTE } from "./displayColors";
import {
  displayFromGroups,
  groupsToPanel,
  panelContentKey,
  panelGroupId,
  panelToGroups,
  type OmittedGenes,
  type Panel,
  type PanelDisplay,
  type StoredPanel
} from "./panelSemantics";
import type { OverlayCategory, OverlayLayerSpec, TranscriptColorGroup } from "./types";

const REFRESH_INTERVAL_MS = 30_000;
const SAVE_DELAY_MS = 600;

function fallbackColor(index: number): string {
  return ANNOTATION_PALETTE[index % ANNOTATION_PALETTE.length];
}

function storedValue<T>(key: string, fallback: T): T {
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? JSON.parse(raw) as T : fallback;
  } catch {
    return fallback;
  }
}

function storeValue(key: string, value: unknown): void {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Display preferences are optional.
  }
}

const activeKey = (projectId: string) => `bruegel.ui.panel.v1:${projectId}`;
const displayKey = (projectId: string, panelId: string) => `bruegel.ui.panel-display.v1:${projectId}:${panelId}`;
const autoKey = (projectId: string) => `bruegel.ui.panel-auto.v1:${projectId}`;

export function panelIdFromName(name: string): string {
  return name.toLowerCase().normalize("NFKD").replace(/[^a-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 80);
}

export interface PanelSync {
  panels: StoredPanel[];
  // The panel the sidebar shows and edits: the zone's panel in Auto mode, else the chosen one.
  activePanel: StoredPanel | null;
  // The chosen panel; it applies outside every zone.
  fallbackPanel: StoredPanel | null;
  // The panel each zone follows.
  zonePanels: Record<string, StoredPanel>;
  auto: boolean;
  setAuto: (auto: boolean) => void;
  // Colours per zone for the transcript dots in Auto mode, or null when they follow the sidebar.
  zoneStyle: { fallback: TranscriptColorGroup[]; zones: Record<string, TranscriptColorGroup[]> } | null;
  focusZone: string | null;
  saving: boolean;
  message: string | null;
  selectPanel: (panelId: string) => void;
  createPanel: (name: string) => Promise<void>;
}

/**
 * Keep the annotation sidebar's transcript groups and the project's active panel in step: the panel
 * fills the sidebar, and edits to cell types, genes and colours are written back to the panel file.
 * In Auto mode the sidebar follows the panel of the zone at the focus point.
 */
export function usePanelSync({
  projectId,
  overlay,
  groups,
  setGroups,
  cellTypes,
  csrfToken,
  enabled,
  zones,
  focusZone
}: {
  projectId: string;
  overlay: OverlayLayerSpec | undefined;
  groups: TranscriptColorGroup[];
  setGroups: (update: (groups: TranscriptColorGroup[]) => TranscriptColorGroup[]) => void;
  cellTypes: string[];
  csrfToken: string;
  enabled: boolean;
  // The project's zone vocabulary, and the zone at the selected shape or view centre.
  zones: string[];
  focusZone: string | null;
}): PanelSync {
  const [panels, setPanels] = useState<StoredPanel[]>([]);
  const [activeId, setActiveId] = useState<string | null>(() => storedValue<string | null>(activeKey(projectId), null));
  const [auto, setAutoState] = useState<boolean>(() => storedValue<boolean>(autoKey(projectId), false));
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  // Overlay categories of panel genes, shared by every panel of the project.
  const categoryCache = useRef(new Map<string, OverlayCategory | null>());
  const [categoryRevision, setCategoryRevision] = useState(0);
  // The panel revision the sidebar shows, and the panel genes it could not draw.
  const applied = useRef<{ id: string; revision: string; omitted: OmittedGenes } | null>(null);
  const fallbackPanel = panels.find((panel) => panel.id === activeId) ?? panels[0] ?? null;
  const zonePanels = useMemo(() => Object.fromEntries(zones.flatMap((zone) => {
    const panel = panels.find((item) => item.zones?.includes(zone));
    return panel ? [[zone, panel] as const] : [];
  })), [panels, zones]);
  const activePanel = (auto && focusZone ? zonePanels[focusZone] : undefined) ?? fallbackPanel;
  const shownIdRef = useRef<string | null>(null);
  shownIdRef.current = activePanel?.id ?? null;
  const searchUrl = overlay?.category_search_url ?? null;

  async function reload(): Promise<void> {
    try {
      setPanels(await getProjectPanels(projectId));
      setMessage(null);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Panels could not be loaded.");
    }
  }

  useEffect(() => {
    if (!enabled) return;
    void reload();
    const refresh = () => {
      if (document.visibilityState === "visible") void reload();
    };
    const timer = window.setInterval(refresh, REFRESH_INTERVAL_MS);
    window.addEventListener("focus", refresh);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", refresh);
    };
  }, [projectId, enabled]);

  const geneKey = [...new Set(panels.flatMap((panel) => panel.groups.flatMap((group) => group.genes)))].sort().join("\0");
  useEffect(() => {
    if (!enabled || !searchUrl || !geneKey) return;
    const missing = geneKey.split("\0").filter((name) => !categoryCache.current.has(name));
    if (!missing.length) return;
    const controller = new AbortController();
    void Promise.allSettled(missing.map((name) =>
      searchOverlayCategories(searchUrl, name, controller.signal)
        .then((response) => [name, response.categories.find((category) => category.name === name) ?? null] as const)
    )).then((results) => {
      if (controller.signal.aborted) return;
      for (const result of results) {
        if (result.status === "fulfilled") categoryCache.current.set(result.value[0], result.value[1]);
      }
      setCategoryRevision((value) => value + 1);
    });
    return () => controller.abort();
  }, [enabled, searchUrl, geneKey]);

  function categoriesOf(panel: StoredPanel): Map<string, OverlayCategory> | null {
    const names = panel.groups.flatMap((group) => group.genes);
    if (names.some((name) => !categoryCache.current.has(name))) return null;
    return new Map(names.flatMap((name) => {
      const category = categoryCache.current.get(name);
      return category ? [[name, category] as const] : [];
    }));
  }

  // Declared before loading a panel, so a switch to another panel never saves the old groups into it.
  useEffect(() => {
    const current = applied.current;
    if (!enabled || !activePanel || current?.id !== activePanel.id || current.revision !== activePanel.revision) return;
    storeValue(displayKey(projectId, activePanel.id), displayFromGroups(groups));
    const next = groupsToPanel(groups, activePanel, current.omitted, cellTypes, fallbackColor);
    if (panelContentKey(next) === panelContentKey(activePanel)) return;
    const panel = activePanel;
    const timer = window.setTimeout(() => void save(panel, next, current, groups, false), SAVE_DELAY_MS);
    return () => {
      window.clearTimeout(timer);
      // Auto mode moved to another panel before the edit was saved; save it now.
      if (shownIdRef.current !== panel.id) void save(panel, next, current, groups, true);
    };
  }, [groups, activePanel, enabled]);

  useEffect(() => {
    if (!enabled || !activePanel || !searchUrl) return;
    const current = applied.current;
    if (current?.id === activePanel.id && current.revision === activePanel.revision) return;
    if (
      current?.id === activePanel.id &&
      panelContentKey(groupsToPanel(groups, activePanel, current.omitted, cellTypes, fallbackColor)) === panelContentKey(activePanel)
    ) {
      // The file now holds what the sidebar already shows, for example after this browser saved it.
      applied.current = { ...current, revision: activePanel.revision };
      return;
    }
    const categories = categoriesOf(activePanel);
    if (!categories) return;
    const display = storedValue<PanelDisplay>(displayKey(projectId, activePanel.id), { groups: {}, genes: {} });
    const next = panelToGroups(activePanel, display, categories, fallbackColor);
    applied.current = { id: activePanel.id, revision: activePanel.revision, omitted: next.omitted };
    setGroups(() => next.groups);
  }, [enabled, activePanel?.id, activePanel?.revision, searchUrl, categoryRevision]);

  async function save(panel: StoredPanel, next: Panel, current: { id: string; revision: string; omitted: OmittedGenes }, shown: TranscriptColorGroup[], leaving: boolean): Promise<void> {
    setSaving(true);
    try {
      const saved = await putPanel(panel.id, next, panel.revision, null, csrfToken);
      setPanels((existing) => existing.map((item) => item.id === saved.id ? saved : item));
      setMessage(null);
      // A panel saved on the way out no longer owns the sidebar groups.
      if (leaving) return;
      // Sidebar groups are matched to panel groups by position; renumber them to the saved order.
      const renumbered = new Map(shown.map((group, index) => [group.id, panelGroupId(index)]));
      applied.current = {
        ...current,
        revision: saved.revision,
        omitted: Object.fromEntries(Object.entries(current.omitted).flatMap(([id, genes]) =>
          renumbered.has(id) ? [[renumbered.get(id)!, genes]] : []
        ))
      };
      setGroups((latest) => latest.map((group) => renumbered.has(group.id) ? { ...group, id: renumbered.get(group.id)! } : group));
    } catch (error) {
      if (error instanceof ApiError && error.status === 412) {
        setMessage("Someone else changed this panel; it was reloaded and your last edit was not saved.");
        if (!leaving) applied.current = null;
        void reload();
      } else {
        setMessage(error instanceof Error ? error.message : "The panel could not be saved.");
      }
    } finally {
      setSaving(false);
    }
  }

  const zoneStyle = useMemo(() => {
    if (!auto || !Object.keys(zonePanels).length) return null;
    const groupsOf = (panel: StoredPanel | null): TranscriptColorGroup[] => {
      if (!panel) return [];
      if (panel.id === applied.current?.id && panel.id === activePanel?.id) return groups;
      const categories = categoriesOf(panel);
      if (!categories) return [];
      const display = storedValue<PanelDisplay>(displayKey(projectId, panel.id), { groups: {}, genes: {} });
      return panelToGroups(panel, display, categories, fallbackColor).groups;
    };
    return {
      fallback: groupsOf(fallbackPanel),
      zones: Object.fromEntries(Object.entries(zonePanels).map(([zone, panel]) => [zone, groupsOf(panel)]))
    };
  }, [auto, zonePanels, fallbackPanel, activePanel?.id, groups, categoryRevision, projectId]);

  function selectPanel(panelId: string): void {
    applied.current = null;
    setActiveId(panelId);
    storeValue(activeKey(projectId), panelId);
  }

  function setAuto(value: boolean): void {
    setAutoState(value);
    storeValue(autoKey(projectId), value);
  }

  async function createPanel(name: string): Promise<void> {
    const id = panelIdFromName(name);
    if (!id) {
      setMessage("Give the panel a name with letters or digits.");
      return;
    }
    setSaving(true);
    try {
      const library = await getPanelLibrary();
      const source = library.projects.find((project) => project.project_id === projectId)?.source ?? null;
      const draft = { name: name.trim(), projects: [projectId], groups: [] };
      const panel = { ...draft, groups: groupsToPanel(groups, draft, {}, cellTypes, fallbackColor).groups };
      const saved = await putPanel(id, panel, null, source, csrfToken);
      setPanels((existing) => [...existing, saved]);
      setAuto(false);
      selectPanel(saved.id);
      setMessage(`Saved as panel “${saved.name}”.`);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "The panel could not be created.");
    } finally {
      setSaving(false);
    }
  }

  return {
    panels, activePanel, fallbackPanel, zonePanels, auto, setAuto, zoneStyle, focusZone,
    saving, message, selectPanel, createPanel
  };
}

export function PanelPicker({ sync }: { sync: PanelSync }) {
  const [name, setName] = useState("");
  const { panels, activePanel, fallbackPanel, zonePanels } = sync;
  const zoned = Object.keys(zonePanels).length > 0;
  const following = sync.auto && activePanel && activePanel.id !== fallbackPanel?.id;
  return (
    <div className="overlay-profile-library">
      <div>
        <strong>{zoned ? "Panel outside zones" : "Panel"}</strong>
        <small>
          {activePanel
            ? `Shared with everyone · ${activePanel.source}/bruegel_panels/${activePanel.id}.toml`
            : "No panel is linked to this project; colours are kept in this browser."}
        </small>
      </div>
      {panels.length > 0 && (
        <span className="panel-picker-row">
          <select
            className="pt-input"
            value={fallbackPanel?.id ?? ""}
            aria-label={zoned ? "Panel outside zones" : "Active panel"}
            onChange={(event) => sync.selectPanel(event.target.value)}
          >
            {panels.map((panel) => <option key={panel.id} value={panel.id}>{panel.name}</option>)}
          </select>
          {zoned && (
            <label className="panel-auto" title="Colour each transcript with the panel of its zone, and show the panel of the zone at the selected shape or the view centre">
              <input type="checkbox" checked={sync.auto} onChange={(event) => sync.setAuto(event.target.checked)} />
              Auto
            </label>
          )}
        </span>
      )}
      {zoned && (
        <small className="panel-zones" role="status">
          {following
            ? <>Showing <strong>{activePanel.name}</strong> for zone <strong>{sync.focusZone}</strong>; </>
            : sync.auto
              ? <>{sync.focusZone ? `Zone ${sync.focusZone} has no panel; ` : "Outside zones; "}showing the panel outside zones. </>
              : null}
          Cells are scored with their zone’s panel ({Object.entries(zonePanels).map(([zone, panel]) => `${zone}: ${panel.name}`).join(" · ")}) and with the panel above elsewhere.
          {sync.auto ? " Transcripts take their zone’s colours." : " Turn on Auto to colour transcripts by zone."}
        </small>
      )}
      <input
        className="pt-input"
        value={name}
        maxLength={80}
        placeholder="New panel name"
        aria-label="New panel name"
        onChange={(event) => setName(event.target.value)}
      />
      <button type="button" disabled={sync.saving || !name.trim()} onClick={() => void sync.createPanel(name).then(() => setName(""))}>
        Save as new panel
      </button>
      <a href={`${basePath}/panels/${activePanel ? `?panel=${encodeURIComponent(activePanel.id)}` : ""}`} target="_blank" rel="noreferrer">
        Edit panels and linked projects…
      </a>
      {(sync.saving || sync.message) && <small role="status">{sync.saving ? "Saving panel…" : sync.message}</small>}
    </div>
  );
}

/** The Auto toggle and the panel it shows, in the sidebar next to the transcript summary. */
export function PanelZoneSummary({ sync }: { sync: PanelSync }) {
  const { activePanel, fallbackPanel, zonePanels } = sync;
  if (!Object.keys(zonePanels).length) return null;
  const zonePanel = sync.auto && activePanel && activePanel.id !== fallbackPanel?.id;
  return (
    <div className="panel-zone-summary">
      <label className="panel-auto" title="Colour each transcript with the panel of its zone, and show the panel of the zone at the selected shape or the view centre">
        <input type="checkbox" checked={sync.auto} onChange={(event) => sync.setAuto(event.target.checked)} />
        Auto
      </label>
      <small>
        {zonePanel
          ? <>Zone <strong>{sync.focusZone}</strong>: <strong>{activePanel.name}</strong></>
          : <>{sync.auto ? (sync.focusZone ? `Zone ${sync.focusZone} has no panel: ` : "Outside zones: ") : "Shown: "}<strong>{fallbackPanel?.name ?? "none"}</strong></>}
        {" · outside zones: "}{fallbackPanel?.name ?? "none"}
      </small>
    </div>
  );
}
