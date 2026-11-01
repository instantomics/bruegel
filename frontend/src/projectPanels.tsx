import { useEffect, useRef, useState } from "react";

import { ApiError, basePath, getPanelLibrary, getProjectPanels, putPanel, searchOverlayCategories } from "./api";
import { ANNOTATION_PALETTE } from "./displayColors";
import {
  displayFromGroups,
  groupsToPanel,
  panelContentKey,
  panelGroupId,
  panelToGroups,
  type OmittedGenes,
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

export function panelIdFromName(name: string): string {
  return name.toLowerCase().normalize("NFKD").replace(/[^a-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 80);
}

export interface PanelSync {
  panels: StoredPanel[];
  activePanel: StoredPanel | null;
  saving: boolean;
  message: string | null;
  selectPanel: (panelId: string) => void;
  createPanel: (name: string) => Promise<void>;
}

/**
 * Keep the annotation sidebar's transcript groups and the project's active panel in step: the panel
 * fills the sidebar, and edits to cell types, genes and colours are written back to the panel file.
 */
export function usePanelSync({
  projectId,
  overlay,
  groups,
  setGroups,
  cellTypes,
  csrfToken,
  enabled
}: {
  projectId: string;
  overlay: OverlayLayerSpec | undefined;
  groups: TranscriptColorGroup[];
  setGroups: (update: (groups: TranscriptColorGroup[]) => TranscriptColorGroup[]) => void;
  cellTypes: string[];
  csrfToken: string;
  enabled: boolean;
}): PanelSync {
  const [panels, setPanels] = useState<StoredPanel[]>([]);
  const [activeId, setActiveId] = useState<string | null>(() => storedValue<string | null>(activeKey(projectId), null));
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  // The panel revision the sidebar shows, and the panel genes it could not draw.
  const applied = useRef<{ id: string; revision: string; omitted: OmittedGenes } | null>(null);
  const activePanel = panels.find((panel) => panel.id === activeId) ?? panels[0] ?? null;
  const searchUrl = overlay?.category_search_url ?? null;

  async function reload(): Promise<void> {
    try {
      setPanels(await getProjectPanels(projectId));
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
    const controller = new AbortController();
    const names = [...new Set(activePanel.groups.flatMap((group) => group.genes))];
    void Promise.allSettled(names.map((name) =>
      searchOverlayCategories(searchUrl, name, controller.signal)
        .then((response) => response.categories.find((category) => category.name === name) ?? null)
    )).then((results) => {
      if (controller.signal.aborted) return;
      const categories = new Map<string, OverlayCategory>();
      results.forEach((result) => {
        if (result.status === "fulfilled" && result.value) categories.set(result.value.name, result.value);
      });
      const display = storedValue<PanelDisplay>(displayKey(projectId, activePanel.id), { groups: {}, genes: {} });
      const next = panelToGroups(activePanel, display, categories, fallbackColor);
      applied.current = { id: activePanel.id, revision: activePanel.revision, omitted: next.omitted };
      setGroups(() => next.groups);
    });
    return () => controller.abort();
  }, [enabled, activePanel?.id, activePanel?.revision, searchUrl]);

  useEffect(() => {
    const current = applied.current;
    if (!enabled || !activePanel || current?.id !== activePanel.id || current.revision !== activePanel.revision) return;
    storeValue(displayKey(projectId, activePanel.id), displayFromGroups(groups));
    const next = groupsToPanel(groups, activePanel, current.omitted, cellTypes, fallbackColor);
    if (panelContentKey(next) === panelContentKey(activePanel)) return;
    const timer = window.setTimeout(async () => {
      setSaving(true);
      try {
        const saved = await putPanel(activePanel.id, next, activePanel.revision, null, csrfToken);
        // Sidebar groups are matched to panel groups by position; renumber them to the saved order.
        const renumbered = new Map(groups.map((group, index) => [group.id, panelGroupId(index)]));
        applied.current = {
          ...current,
          revision: saved.revision,
          omitted: Object.fromEntries(Object.entries(current.omitted).flatMap(([id, genes]) =>
            renumbered.has(id) ? [[renumbered.get(id)!, genes]] : []
          ))
        };
        setGroups((latest) => latest.map((group) => renumbered.has(group.id) ? { ...group, id: renumbered.get(group.id)! } : group));
        setPanels((existing) => existing.map((panel) => panel.id === saved.id ? saved : panel));
        setMessage(null);
      } catch (error) {
        if (error instanceof ApiError && error.status === 412) {
          setMessage("Someone else changed this panel; it was reloaded and your last edit was not saved.");
          applied.current = null;
          void reload();
        } else {
          setMessage(error instanceof Error ? error.message : "The panel could not be saved.");
        }
      } finally {
        setSaving(false);
      }
    }, SAVE_DELAY_MS);
    return () => window.clearTimeout(timer);
  }, [groups, activePanel, enabled]);

  function selectPanel(panelId: string): void {
    applied.current = null;
    setActiveId(panelId);
    storeValue(activeKey(projectId), panelId);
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
      selectPanel(saved.id);
      setMessage(`Saved as panel “${saved.name}”.`);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "The panel could not be created.");
    } finally {
      setSaving(false);
    }
  }

  return { panels, activePanel, saving, message, selectPanel, createPanel };
}

export function PanelPicker({ sync }: { sync: PanelSync }) {
  const [name, setName] = useState("");
  const { panels, activePanel } = sync;
  return (
    <div className="overlay-profile-library">
      <div>
        <strong>Panel</strong>
        <small>
          {activePanel
            ? `Shared with everyone · ${activePanel.source}/bruegel_panels/${activePanel.id}.toml`
            : "No panel is linked to this project; colours are kept in this browser."}
        </small>
      </div>
      {panels.length > 0 && (
        <select
          className="pt-input"
          value={activePanel?.id ?? ""}
          aria-label="Active panel"
          onChange={(event) => sync.selectPanel(event.target.value)}
        >
          {panels.map((panel) => <option key={panel.id} value={panel.id}>{panel.name}</option>)}
        </select>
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
