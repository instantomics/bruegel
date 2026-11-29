import { useEffect, useMemo, useState } from "react";

import { ApiError, basePath, deletePanel, getPanelLibrary, putPanel, type PanelLibrary } from "./api";
import { panelContentKey, type Panel, type PanelGroup, type StoredPanel } from "./panelSemantics";
import { panelIdFromName } from "./projectPanels";
import { Badge, Button, Notice } from "./ui";

function geneList(value: string): string[] {
  return [...new Set(value.split(/[\s,;]+/).map((gene) => gene.trim()).filter(Boolean))];
}

function editable(panel: StoredPanel): Panel {
  const { id: _id, source: _source, revision: _revision, ...content } = panel;
  return structuredClone(content);
}

function selectedFromUrl(): string | null {
  return new URLSearchParams(window.location.search).get("panel");
}

function rememberSelection(panelId: string | null): void {
  const url = new URL(window.location.href);
  if (panelId) url.searchParams.set("panel", panelId);
  else url.searchParams.delete("panel");
  window.history.replaceState(null, "", url);
}

export function PanelsPage() {
  const [library, setLibrary] = useState<PanelLibrary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(selectedFromUrl);
  const [draft, setDraft] = useState<Panel | null>(null);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [creating, setCreating] = useState<{ name: string; source: string } | null>(null);

  async function reload(): Promise<PanelLibrary | null> {
    try {
      const loaded = await getPanelLibrary();
      setLibrary(loaded);
      setError(null);
      return loaded;
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Panels could not be loaded.");
      return null;
    }
  }

  useEffect(() => {
    void reload();
    const refresh = () => {
      if (document.visibilityState === "visible") void reload();
    };
    window.addEventListener("focus", refresh);
    return () => window.removeEventListener("focus", refresh);
  }, []);

  const selected = library?.panels.find((panel) => panel.id === selectedId) ?? null;
  const dirty = Boolean(selected && draft && panelContentKey(draft) !== panelContentKey(editable(selected)));

  // Follow the stored panel unless the annotator is editing it.
  useEffect(() => {
    if (!selected) {
      setDraft(null);
      return;
    }
    setDraft((current) => current && dirty ? current : editable(selected));
  }, [selected?.id, selected?.revision]);

  const projectsBySource = useMemo(() => {
    const grouped = new Map<string, PanelLibrary["projects"]>();
    for (const project of library?.projects ?? []) {
      grouped.set(project.source, [...(grouped.get(project.source) ?? []), project]);
    }
    return [...grouped].sort(([left], [right]) => left.localeCompare(right));
  }, [library?.projects]);

  // Zones of the linked projects, and the other panels already following each of them there.
  const zoneOptions = useMemo(() => {
    if (!draft || !library) return [];
    const zones = new Map<string, string[]>();
    for (const project of library.projects) {
      if (!draft.projects.includes(project.project_id)) continue;
      for (const zone of project.zones ?? []) {
        const claimed = library.panels.filter((panel) =>
          panel.id !== selectedId && panel.zones?.includes(zone) && panel.projects.includes(project.project_id)
        );
        zones.set(zone, [...new Set([...(zones.get(zone) ?? []), ...claimed.map((panel) => panel.name)])]);
      }
    }
    for (const zone of draft.zones ?? []) if (!zones.has(zone)) zones.set(zone, []);
    return [...zones];
  }, [draft, library, selectedId]);
  const linkedZones = new Set(
    library?.projects.filter((project) => draft?.projects.includes(project.project_id)).flatMap((project) => project.zones ?? [])
  );

  function choose(panelId: string | null): void {
    if (dirty && !window.confirm("Discard unsaved changes to this panel?")) return;
    setSelectedId(panelId);
    setDraft(null);
    setNotice(null);
    rememberSelection(panelId);
  }

  function updateGroup(index: number, change: Partial<PanelGroup>): void {
    setDraft((current) => current && {
      ...current,
      groups: current.groups.map((group, position) => position === index ? { ...group, ...change } : group)
    });
  }

  function moveGroup(index: number, offset: number): void {
    setDraft((current) => {
      if (!current) return current;
      const groups = [...current.groups];
      const [group] = groups.splice(index, 1);
      groups.splice(Math.max(0, Math.min(groups.length, index + offset)), 0, group);
      return { ...current, groups };
    });
  }

  async function save(): Promise<void> {
    if (!selected || !draft) return;
    setSaving(true);
    setNotice(null);
    try {
      const saved = await putPanel(selected.id, draft, selected.revision, null, library?.csrf_token ?? "");
      setLibrary((current) => current && {
        ...current,
        panels: current.panels.map((panel) => panel.id === saved.id ? saved : panel)
      });
      setDraft(editable(saved));
      setNotice("Saved. Commit the panel file in its source repository to keep the change.");
    } catch (caught) {
      setNotice(
        caught instanceof ApiError && caught.status === 412
          ? "Someone else changed this panel. Copy your edits, then reload to continue from their version."
          : caught instanceof Error ? caught.message : "The panel could not be saved."
      );
    } finally {
      setSaving(false);
    }
  }

  async function create(): Promise<void> {
    if (!creating) return;
    const id = panelIdFromName(creating.name);
    if (!id || !creating.source) {
      setNotice("Give the panel a name and choose its source repository.");
      return;
    }
    setSaving(true);
    try {
      await putPanel(id, { name: creating.name.trim(), projects: [], groups: [] }, null, creating.source, library?.csrf_token ?? "");
      await reload();
      setCreating(null);
      choose(id);
    } catch (caught) {
      setNotice(caught instanceof Error ? caught.message : "The panel could not be created.");
    } finally {
      setSaving(false);
    }
  }

  async function remove(): Promise<void> {
    if (!selected || !window.confirm(`Delete the panel “${selected.name}”? Its file is removed from ${selected.source}.`)) return;
    setSaving(true);
    try {
      await deletePanel(selected.id, selected.revision, library?.csrf_token ?? "");
      await reload();
      choose(null);
    } catch (caught) {
      setNotice(caught instanceof Error ? caught.message : "The panel could not be deleted.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <main className="dashboard panels-page">
      <header className="dashboard-header">
        <a href={`${basePath}/annotations/`}><strong>Bruegel</strong></a>
        <span>Transcript panels</span>
      </header>
      {error && <Notice tone="danger">{error}</Notice>}
      {library?.zone_conflicts?.map((conflict) => (
        <Notice key={`${conflict.project_id}:${conflict.zone}`} tone="danger">
          Zone “{conflict.zone}” of {conflict.project_id} is claimed by {conflict.panel_ids.join(" and ")}. Each zone
          follows one panel; until one of them gives it up, that project shows no panels.
        </Notice>
      ))}
      <div className="panels-layout">
        <nav className="panels-list" aria-label="Panels">
          <Button
            tone="primary"
            onClick={() => setCreating({ name: "", source: library?.sources[0]?.id ?? "" })}
          >New panel</Button>
          {creating && (
            <div className="panels-create">
              <input
                className="pt-input"
                autoFocus
                placeholder="Panel name"
                value={creating.name}
                onChange={(event) => setCreating({ ...creating, name: event.target.value })}
              />
              <select
                className="pt-input"
                aria-label="Source repository"
                value={creating.source}
                onChange={(event) => setCreating({ ...creating, source: event.target.value })}
              >
                {library?.sources.map((source) => <option key={source.id} value={source.id}>{source.id}</option>)}
              </select>
              <div>
                <Button disabled={saving || !creating.name.trim()} onClick={() => void create()}>Create</Button>
                <Button onClick={() => setCreating(null)}>Cancel</Button>
              </div>
            </div>
          )}
          {library?.panels.map((panel) => (
            <button
              key={panel.id}
              type="button"
              className={panel.id === selectedId ? "selected" : ""}
              onClick={() => choose(panel.id)}
            >
              <strong>{panel.name}</strong>
              <small>{panel.source} · {panel.groups.length} groups · {panel.projects.length} projects{panel.zones?.length ? ` · zones: ${panel.zones.join(", ")}` : ""}</small>
            </button>
          ))}
        </nav>

        {selected && draft ? (
          <section className="panels-editor" aria-label={`Panel ${selected.name}`}>
            <header>
              <input
                className="pt-input panels-name"
                value={draft.name}
                aria-label="Panel name"
                onChange={(event) => setDraft({ ...draft, name: event.target.value })}
              />
              <code>{selected.location ?? `${selected.source}/bruegel_panels/${selected.id}.toml`}</code>
              <div className="panels-actions">
                {dirty && <Badge tone="warning">Unsaved</Badge>}
                <Button disabled={!dirty || saving} onClick={() => setDraft(editable(selected))}>Revert</Button>
                <Button tone="primary" disabled={!dirty || saving} onClick={() => void save()}>
                  {saving ? "Saving…" : "Save"}
                </Button>
                <Button tone="danger" disabled={saving} onClick={() => void remove()}>Delete</Button>
              </div>
            </header>
            {notice && <Notice>{notice}</Notice>}

            <h2>Cell types and markers</h2>
            <p className="panels-hint">
              Genes are separated by spaces, commas or new lines. Groups named exactly like a project's cell type
              take that type's colour and drive the suggestions; negative markers count against a type.
            </p>
            <table className="panels-groups">
              <thead>
                <tr><th>Group</th><th>Marker genes</th><th>Negative markers</th><th>Colour</th><th /></tr>
              </thead>
              <tbody>
                {draft.groups.map((group, index) => (
                  <tr key={index}>
                    <td>
                      <input
                        className="pt-input"
                        value={group.name}
                        aria-label="Group name"
                        onChange={(event) => updateGroup(index, { name: event.target.value })}
                      />
                    </td>
                    <td>
                      <textarea
                        className="pt-input"
                        defaultValue={group.genes.join(", ")}
                        key={`${selected.revision}:${index}:genes`}
                        aria-label={`${group.name} marker genes`}
                        onBlur={(event) => updateGroup(index, { genes: geneList(event.target.value) })}
                      />
                    </td>
                    <td>
                      <textarea
                        className="pt-input"
                        defaultValue={(group.negative_genes ?? []).join(", ")}
                        key={`${selected.revision}:${index}:negative`}
                        aria-label={`${group.name} negative markers`}
                        onBlur={(event) => updateGroup(index, { negative_genes: geneList(event.target.value) })}
                      />
                    </td>
                    <td>
                      <input
                        type="color"
                        value={group.color ?? "#9e9e9e"}
                        aria-label={`${group.name} colour`}
                        onChange={(event) => updateGroup(index, { color: event.target.value })}
                      />
                      {group.color && <button type="button" className="panels-link" onClick={() => updateGroup(index, { color: null })}>default</button>}
                    </td>
                    <td className="panels-row-actions">
                      <button type="button" aria-label="Move up" disabled={index === 0} onClick={() => moveGroup(index, -1)}>↑</button>
                      <button type="button" aria-label="Move down" disabled={index === draft.groups.length - 1} onClick={() => moveGroup(index, 1)}>↓</button>
                      <button
                        type="button"
                        aria-label="Remove group"
                        onClick={() => setDraft({ ...draft, groups: draft.groups.filter((_, position) => position !== index) })}
                      >✕</button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <Button onClick={() => setDraft({ ...draft, groups: [...draft.groups, { name: `Group ${draft.groups.length + 1}`, genes: [] }] })}>
              Add group
            </Button>

            <h2>Linked projects</h2>
            <p className="panels-hint">The panel is offered in the transcript sidebar of each linked project.</p>
            <div className="panels-projects">
              {projectsBySource.map(([source, projects]) => (
                <fieldset key={source}>
                  <legend>{source}</legend>
                  {projects.map((project) => (
                    <label key={project.project_id}>
                      <input
                        type="checkbox"
                        checked={draft.projects.includes(project.project_id)}
                        onChange={(event) => setDraft({
                          ...draft,
                          projects: event.target.checked
                            ? [...draft.projects, project.project_id]
                            : draft.projects.filter((item) => item !== project.project_id)
                        })}
                      />
                      <span>{project.title}<small>{project.project_id}</small></span>
                    </label>
                  ))}
                </fieldset>
              ))}
              {draft.projects.filter((id) => !library?.projects.some((project) => project.project_id === id)).map((id) => (
                <label key={id}><input type="checkbox" checked onChange={() => setDraft({ ...draft, projects: draft.projects.filter((item) => item !== id) })} /> <span>{id}<small>not currently served</small></span></label>
              ))}
            </div>

            <h2>Zones</h2>
            <p className="panels-hint">
              Inside these zones of the linked projects, cells are scored with this panel and, in Auto mode,
              transcripts take its colours. A zone follows at most one panel per project.
            </p>
            <div className="panels-projects">
              {zoneOptions.length === 0 && <p className="panels-hint">No linked project declares zones.</p>}
              {zoneOptions.map(([zone, claimedBy]) => (
                <label key={zone}>
                  <input
                    type="checkbox"
                    checked={draft.zones?.includes(zone) ?? false}
                    onChange={(event) => setDraft({
                      ...draft,
                      zones: event.target.checked
                        ? [...(draft.zones ?? []), zone]
                        : (draft.zones ?? []).filter((item) => item !== zone)
                    })}
                  />
                  <span>{zone}<small>{!linkedZones.has(zone)
                    ? "not a zone of a linked project"
                    : claimedBy.length ? `also claimed by ${claimedBy.join(", ")}` : ""}</small></span>
                </label>
              ))}
            </div>

            <h2>Suggestion thresholds</h2>
            <div className="panels-thresholds">
              <label>Minimum transcripts in a cell
                <input className="pt-input" type="number" min={0} value={draft.minimum_cell_transcripts ?? 20}
                  onChange={(event) => setDraft({ ...draft, minimum_cell_transcripts: Number(event.target.value) })} />
              </label>
              <label>Minimum detected marker genes
                <input className="pt-input" type="number" min={1} value={draft.minimum_positive_genes ?? 1}
                  onChange={(event) => setDraft({ ...draft, minimum_positive_genes: Number(event.target.value) })} />
              </label>
              <label>Close-call margin
                <input className="pt-input" type="number" min={0} step={0.05} value={draft.ambiguity_margin ?? 0.25}
                  onChange={(event) => setDraft({ ...draft, ambiguity_margin: Number(event.target.value) })} />
              </label>
            </div>
          </section>
        ) : (
          <section className="panels-editor panels-empty">
            <p>{library ? "Choose a panel, or create one." : "Loading panels…"}</p>
          </section>
        )}
      </div>
    </main>
  );
}
