import { useEffect, useMemo, useRef, useState } from "react";

import { ApiError, basePath, getProjects, restartServer, waitForRestart } from "./api";
import {
  getProjectManagement,
  putProjectManagement,
  type CollectionDefinition,
  type LabelDefinition,
  type ProjectAssignment,
  type ProjectLabelType,
  type ProjectLabelValue,
  type ProjectManagementLibrary,
  type ProjectManagementUpdate
} from "./projectManagement";
import { cellTypeVocabularyColors } from "./displayColors";
import type { AnnotationProgress, ProjectIndex, ProjectSummary } from "./types";
import { Badge, Button, Notice } from "./ui";
import { organizeProjects, reconcileProjectAssignments, type OrganizationChange } from "./projectMetadataSemantics";
import "./projectManagement.css";

type ManagedProject = ProjectSummary;
type LoadState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; index: ProjectIndex; library: ProjectManagementLibrary };

const EMPTY_ASSIGNMENT: ProjectAssignment = { collection_ids: [], labels: {} };

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "An unexpected request error occurred.";
}

function assignmentCopy(value: ProjectAssignment | undefined): ProjectAssignment {
  return {
    collection_ids: [...(value?.collection_ids ?? [])],
    labels: structuredClone(value?.labels ?? {})
  };
}

function updatePayload(library: ProjectManagementLibrary): ProjectManagementUpdate {
  return {
    schema_version: 1,
    collections: library.collections,
    label_definitions: library.label_definitions,
    assignments: library.assignments
  };
}

function labelValueText(value: ProjectLabelValue): string {
  if (Array.isArray(value)) return value.join(", ");
  if (typeof value === "boolean") return value ? "Yes" : "No";
  return String(value);
}

/** Share of Cellpose nuclei inside a drawn cell, or of the field inside cells when there are no proposals. */
function completeness(progress: AnnotationProgress | null): number | null {
  if (!progress) return null;
  if (progress.proposals) return (progress.proposals_in_cells ?? 0) / progress.proposals;
  return progress.area_fraction;
}

function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

const relativeTime = new Intl.RelativeTimeFormat(undefined, { numeric: "auto" });

function editedText(seconds: number | null): string {
  if (seconds === null) return "–";
  const minutes = (seconds * 1000 - Date.now()) / 60000;
  if (minutes > -60) return relativeTime.format(Math.round(minutes), "minute");
  if (minutes > -60 * 24) return relativeTime.format(Math.round(minutes / 60), "hour");
  return relativeTime.format(Math.round(minutes / (60 * 24)), "day");
}

function defaultLabelFilter(definition: LabelDefinition | undefined): string {
  if (!definition) return "";
  return "__assigned__";
}

export function ProjectDashboard() {
  const [loadState, setLoadState] = useState<LoadState>({ status: "loading" });
  const [reloadKey, setReloadKey] = useState(0);
  const [search, setSearch] = useState("");
  const [collectionFilter, setCollectionFilter] = useState(() => new URLSearchParams(window.location.search).get("collection") ?? "");
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [organizing, setOrganizing] = useState(false);
  const [creatingCollection, setCreatingCollection] = useState(false);
  const [newCollectionName, setNewCollectionName] = useState("");
  const [groupByLabel, setGroupByLabel] = useState("");
  const [sortBy, setSortBy] = useState("title");
  const [labelFilterId, setLabelFilterId] = useState("");
  const [labelFilterValue, setLabelFilterValue] = useState("");
  const [editingProject, setEditingProject] = useState<ManagedProject | null>(null);
  const [managingDefinitions, setManagingDefinitions] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [conflict, setConflict] = useState(false);
  const [restarting, setRestarting] = useState(false);

  useEffect(() => {
    let active = true;
    setLoadState({ status: "loading" });
    Promise.all([getProjects(), getProjectManagement()])
      .then(([index, library]) => {
        if (active) setLoadState({ status: "ready", index, library });
      })
      .catch((error: unknown) => {
        if (active) setLoadState({ status: "error", message: errorMessage(error) });
      });
    return () => {
      active = false;
    };
  }, [reloadKey]);

  const ready = loadState.status === "ready" ? loadState : null;
  const library = ready?.library;
  const selectedLabel = library?.label_definitions.find((item) => item.id === labelFilterId);
  const projects = (ready?.index.projects ?? []) as ManagedProject[];
  const activeCollection = library?.collections.find((item) => item.id === collectionFilter);

  function openCollection(id: string): void {
    setCollectionFilter(id);
    const url = new URL(window.location.href);
    if (id) url.searchParams.set("collection", id);
    else url.searchParams.delete("collection");
    window.history.pushState(null, "", url);
  }

  useEffect(() => {
    const restore = () => setCollectionFilter(new URLSearchParams(window.location.search).get("collection") ?? "");
    window.addEventListener("popstate", restore);
    return () => window.removeEventListener("popstate", restore);
  }, []);

  useEffect(() => { setSelectedIds(new Set()); }, [collectionFilter, search, labelFilterId, labelFilterValue]);

  const visibleProjects = useMemo(() => {
    if (!library) return [];
    const collectionNames = new Map(library.collections.map((item) => [item.id, item.name]));
    const labels = new Map(library.label_definitions.map((item) => [item.id, item]));
    const query = search.trim().toLocaleLowerCase();
    return projects.filter((project) => {
      const assignment = library.assignments[project.project_id] ?? EMPTY_ASSIGNMENT;
      if (
        collectionFilter === "__unassigned__"
          ? assignment.collection_ids.length > 0
          : collectionFilter && !assignment.collection_ids.includes(collectionFilter)
      ) return false;
      if (labelFilterId) {
        const value = assignment.labels[labelFilterId];
        if (labelFilterValue === "__assigned__") {
          if (value === undefined) return false;
        } else if (value === undefined) {
          return false;
        } else if (selectedLabel?.type === "multi_choice") {
          if (!Array.isArray(value) || !value.includes(labelFilterValue)) return false;
        } else if (selectedLabel?.type === "text") {
          if (!String(value).toLocaleLowerCase().includes(labelFilterValue.toLocaleLowerCase())) {
            return false;
          }
        } else if (selectedLabel?.type === "number") {
          if (labelFilterValue && Number(labelFilterValue) !== value) return false;
        } else if (selectedLabel?.type === "boolean") {
          if (value !== (labelFilterValue === "true")) return false;
        } else if (labelFilterValue && value !== labelFilterValue) {
          return false;
        }
      }
      if (!query) return true;
      const metadataText = [
        ...assignment.collection_ids.map((id) => collectionNames.get(id) ?? ""),
        ...Object.entries(assignment.labels).flatMap(([id, value]) => [
          labels.get(id)?.name ?? "",
          labelValueText(value)
        ])
      ];
      return [
        project.title,
        project.description,
        project.project_id,
        project.dataset_id ?? "",
        ...metadataText
      ].some((value) => value.toLocaleLowerCase().includes(query));
    }).sort((a, b) => sortBy === "progress"
      ? (completeness(b.progress) ?? -1) - (completeness(a.progress) ?? -1)
      : sortBy === "edited"
        ? (b.progress?.edited_at ?? 0) - (a.progress?.edited_at ?? 0)
        : a.title.localeCompare(b.title));
  }, [collectionFilter, labelFilterId, labelFilterValue, library, projects, search, selectedLabel, sortBy]);

  useEffect(() => {
    const visible = new Set(visibleProjects.map((project) => project.project_id));
    setSelectedIds((current) => [...current].every((id) => visible.has(id))
      ? current : new Set([...current].filter((id) => visible.has(id))));
  }, [visibleProjects]);

  const projectGroups = useMemo(() => {
    if (!groupByLabel || !library) return [["", visibleProjects]] as [string, ManagedProject[]][];
    const groups = new Map<string, ManagedProject[]>();
    for (const project of visibleProjects) {
      const value = library.assignments[project.project_id]?.labels[groupByLabel];
      const heading = value === undefined ? "Not labeled" : labelValueText(value);
      groups.set(heading, [...(groups.get(heading) ?? []), project]);
    }
    return [...groups].sort(([a], [b]) => a.localeCompare(b));
  }, [visibleProjects, groupByLabel, library]);

  async function organize(change: OrganizationChange): Promise<void> {
    if (!library) return;
    if (await commit({ ...updatePayload(library), assignments: organizeProjects(library.assignments, [...selectedIds], change) })) {
      setOrganizing(false);
      setSelectedIds(new Set());
    }
  }

  async function commit(update: ProjectManagementUpdate): Promise<boolean> {
    if (!library) return false;
    setSaving(true);
    setSaveError(null);
    try {
      const saved = await putProjectManagement(update, library.revision, library.csrf_token);
      setLoadState((current) =>
        current.status === "ready" ? { ...current, library: saved } : current
      );
      setConflict(false);
      return true;
    } catch (error) {
      if (error instanceof ApiError && error.status === 412) setConflict(true);
      setSaveError(errorMessage(error));
      return false;
    } finally {
      setSaving(false);
    }
  }

  function reload(): void {
    setOrganizing(false);
    setCreatingCollection(false);
    setSelectedIds(new Set());
    setEditingProject(null);
    setManagingDefinitions(false);
    setConflict(false);
    setSaveError(null);
    setReloadKey((value) => value + 1);
  }

  async function restart(): Promise<void> {
    if (!ready || restarting) return;
    setRestarting(true);
    setSaveError(null);
    try {
      await restartServer(ready.index.csrf_token);
      await waitForRestart();
      window.location.reload();
    } catch (error) {
      setSaveError(errorMessage(error));
      setRestarting(false);
    }
  }

  return (
    <main className="dashboard pm-dashboard">
      <header className="dashboard-header">
        <strong>Bruegel</strong>
        <span>Image annotation</span>
        <a className="dashboard-panels-link" href={`${basePath}/panels/`}>Transcript panels</a>
        {ready?.index.restart_available && (
          <Button className="pm-restart" disabled={restarting} onClick={() => void restart()}>
            {restarting ? "Restarting…" : "Restart server"}
          </Button>
        )}
      </header>

      <section className="project-section pm-project-section" aria-labelledby="projects-heading">
        <header className="pm-title-row">
          <div>
            <div className="pm-heading-line">
              <h1 id="projects-heading">Fields</h1>
              {ready && <Badge>{visibleProjects.length} of {projects.length}</Badge>}
            </div>
          </div>
          {ready && (
            <Button onClick={() => setManagingDefinitions(true)}>Manage collections &amp; labels</Button>
          )}
        </header>

        {saveError && !editingProject && !managingDefinitions && !organizing && !creatingCollection && (
          <Notice tone="danger" className="pm-notice">
            {saveError}
          </Notice>
        )}
        {conflict && (
          <Notice tone="warning" className="pm-conflict">
            <span>Another browser changed this shared metadata. Your changes were not saved.</span>
            <Button onClick={reload}>Reload shared metadata</Button>
          </Notice>
        )}
        {loadState.status === "loading" && (
          <div className="loading"><span className="loading-rule" />Loading projects and shared metadata</div>
        )}
        {loadState.status === "error" && (
          <Notice tone="danger" className="pm-load-error">
            <strong>Could not load projects</strong>
            <span>{loadState.message}</span>
            <Button onClick={reload}>Retry</Button>
          </Notice>
        )}

        {ready && library && (
          <div className="pm-browser">
            <nav className="pm-folders" aria-label="Collections">
              <h2>Collections</h2>
              <Button active={!collectionFilter} onClick={() => openCollection("")}>All fields <span>{projects.length}</span></Button>
              <Button active={collectionFilter === "__unassigned__"} onClick={() => openCollection("__unassigned__")}>Unfiled <span>{projects.filter((p) => !(library.assignments[p.project_id]?.collection_ids.length)).length}</span></Button>
              {library.collections.map((collection) => <Button key={collection.id} active={collectionFilter === collection.id} onClick={() => openCollection(collection.id)}>
                <span className="pm-folder-name"><FolderIcon color={collection.color} />{collection.name}</span>
                <span>{projects.filter((p) => library.assignments[p.project_id]?.collection_ids.includes(collection.id)).length}</span>
              </Button>)}
              <Button onClick={() => { setNewCollectionName(""); setCreatingCollection(true); }}>+ New collection</Button>
            </nav>
            <div className="pm-folder-content">
            <div className="pm-breadcrumb"><button onClick={() => openCollection("")}>All fields</button>{collectionFilter && <><span>/</span><strong>{activeCollection?.name ?? (collectionFilter === "__unassigned__" ? "Unfiled" : "Unknown collection")}</strong></>}</div>
            <CollectionSummary projects={visibleProjects} />
            <div className="pm-filters" aria-label="Project filters">
              <label className="pm-search-field">
                <span>Search</span>
                <input
                  type="search"
                  value={search}
                  onChange={(event) => setSearch(event.target.value)}
                  placeholder="Title, dataset, collection, or label"
                />
              </label>
              <label>
                <span>Label</span>
                <select
                  value={labelFilterId}
                  onChange={(event) => {
                    const id = event.target.value;
                    setLabelFilterId(id);
                    setLabelFilterValue(
                      defaultLabelFilter(library.label_definitions.find((item) => item.id === id))
                    );
                  }}
                >
                  <option value="">Any label</option>
                  {library.label_definitions.map((label) => (
                    <option value={label.id} key={label.id}>{label.name}</option>
                  ))}
                </select>
              </label>
              {selectedLabel && (
                <LabelFilter
                  definition={selectedLabel}
                  value={labelFilterValue}
                  onChange={setLabelFilterValue}
                />
              )}
              <label><span>Group by</span><select value={groupByLabel} onChange={(event) => setGroupByLabel(event.target.value)}>
                <option value="">No grouping</option>
                {library.label_definitions.map((label) => <option key={label.id} value={label.id}>{label.name}</option>)}
              </select></label>
              <label><span>Sort by</span><select value={sortBy} onChange={(event) => setSortBy(event.target.value)}><option value="title">Title</option><option value="progress">Nuclei covered</option><option value="edited">Last edited</option></select></label>
            </div>
            <div className="pm-selection-bar">
              <label><input type="checkbox" aria-label="Select all visible fields" checked={visibleProjects.length > 0 && visibleProjects.every((p) => selectedIds.has(p.project_id))} onChange={(event) => setSelectedIds(new Set(event.target.checked ? visibleProjects.map((p) => p.project_id) : []))} /> Select all</label>
              {selectedIds.size > 0 && <span>{selectedIds.size} selected</span>}
              {selectedIds.size > 0 && <><Button onClick={() => { setSaveError(null); setOrganizing(true); }}>Organize selected…</Button><Button onClick={() => setSelectedIds(new Set())}>Clear selection</Button></>}
              {(search || labelFilterId) && <Button onClick={() => { setSearch(""); setLabelFilterId(""); setLabelFilterValue(""); }}>Clear filters</Button>}
            </div>

            {projects.length === 0 && (
              <div className="empty-state">
                <strong>No projects discovered</strong>
                <span>Start the server with a root containing a bruegel.toml manifest.</span>
              </div>
            )}
            {projects.length > 0 && visibleProjects.length === 0 && (
              <div className="empty-state">
                <strong>No projects match these filters</strong>
                <span>Change the search or metadata filters to see more projects.</span>
              </div>
            )}
            <div className="pm-project-list">
              {projectGroups.map(([heading, items]) => <section key={heading}>
                {groupByLabel && <h3 className="pm-group-heading">{heading} <Badge>{items.length}</Badge></h3>}
                {items.length > 0 && <div className="pm-project-columns" aria-hidden="true">
                  <span /><span>Field</span>
                  <span title="Share of Cellpose nuclei that lie inside a drawn cell (or share of the field inside cells when a field has no Cellpose proposals)">Nuclei covered</span>
                  <span>Cells</span><span>Typed</span><span>Nuclei</span><span>Cell types</span><span>Edited</span><span />
                </div>}
                {items.map((project) => (
                <ProjectRow
                  key={project.project_id}
                  project={project}
                  assignment={library.assignments[project.project_id] ?? EMPTY_ASSIGNMENT}
                  collections={library.collections.filter((item) => item.id !== collectionFilter)}
                  titlePrefix={activeCollection ? `${activeCollection.name} - ` : ""}
                  labels={library.label_definitions}
                  selected={selectedIds.has(project.project_id)}
                  onSelect={(checked) => setSelectedIds((current) => {
                    const next = new Set(current);
                    if (checked) next.add(project.project_id); else next.delete(project.project_id);
                    return next;
                  })}
                  onCollection={openCollection}
                  onLabel={(id, value) => { setLabelFilterId(id); setLabelFilterValue(Array.isArray(value) ? value[0] ?? "__assigned__" : String(value)); }}
                  onEdit={() => {
                    setSaveError(null);
                    setEditingProject(project);
                  }}
                />
              ))}</section>)}
            </div>
            </div>
          </div>
        )}
      </section>

      {organizing && library && <OrganizeDialog count={selectedIds.size} library={library} fromCollection={activeCollection} saving={saving} error={saveError} conflict={conflict} onReload={reload} onClose={() => { setOrganizing(false); setSaveError(null); }} onSave={organize} onCreateCollection={() => { setOrganizing(false); setNewCollectionName(""); setCreatingCollection(true); }} />}
      {creatingCollection && library && <DialogFrame title="New collection" onClose={() => setCreatingCollection(false)}>
        <form onSubmit={(event) => {
          event.preventDefault();
          const name = newCollectionName.trim();
          if (!name || saving || conflict) return;
          const id = `collection-${crypto.randomUUID()}`;
          void commit({ ...updatePayload(library), collections: [...library.collections, { id, name, color: null }], assignments: organizeProjects(library.assignments, [...selectedIds], { kind: "add", collectionId: id }) }).then((saved) => {
            if (saved) { setCreatingCollection(false); openCollection(id); setSelectedIds(new Set()); }
          });
        }}>
          <div className="pm-dialog-body"><label className="pm-field"><span>Collection name</span><input autoFocus required maxLength={120} value={newCollectionName} onChange={(event) => setNewCollectionName(event.target.value)} /></label>
          {selectedIds.size > 0 && <p>The {selectedIds.size} selected fields will be added to this collection.</p>}
          {saveError && <Notice tone="danger">{saveError}{conflict && <Button onClick={reload}>Reload shared metadata</Button>}</Notice>}</div>
          <footer className="pm-dialog-actions"><Button disabled={saving || conflict || !newCollectionName.trim()} type="submit">{saving ? "Creating…" : "Create collection"}</Button></footer>
        </form>
      </DialogFrame>}

      {editingProject && library && (
        <ProjectMetadataDialog
          project={editingProject}
          library={library}
          saving={saving}
          error={saveError}
          conflict={conflict}
          onReload={reload}
          onClose={() => {
            setEditingProject(null);
            setSaveError(null);
          }}
          onSave={async (assignment) => {
            const succeeded = await commit({
              ...updatePayload(library),
              assignments: { ...library.assignments, [editingProject.project_id]: assignment }
            });
            if (succeeded) setEditingProject(null);
          }}
        />
      )}

      {managingDefinitions && library && (
        <DefinitionsDialog
          library={library}
          saving={saving}
          error={saveError}
          conflict={conflict}
          onReload={reload}
          onClose={() => {
            setManagingDefinitions(false);
            setSaveError(null);
          }}
          onSave={async (update) => {
            const succeeded = await commit(update);
            if (succeeded) setManagingDefinitions(false);
          }}
        />
      )}
    </main>
  );
}

function FolderIcon({ color }: { color?: string | null }) {
  return <svg className="pm-folder-icon" viewBox="0 0 24 24" aria-hidden="true" style={{ color: color ?? undefined }}><path d="M3 5h7l2 3h9v12H3z" fill="currentColor" fillOpacity=".16" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" /></svg>;
}

function OrganizeDialog({ count, library, fromCollection, saving, error, conflict, onReload, onClose, onSave, onCreateCollection }: {
  count: number;
  library: ProjectManagementLibrary;
  fromCollection?: CollectionDefinition;
  saving: boolean;
  error: string | null;
  conflict: boolean;
  onReload: () => void;
  onClose: () => void;
  onSave: (change: OrganizationChange) => Promise<void>;
  onCreateCollection: () => void;
}) {
  const [action, setAction] = useState<"add" | "move" | "remove" | "label">("add");
  const [collectionId, setCollectionId] = useState("");
  const [labelId, setLabelId] = useState("");
  const [value, setValue] = useState<ProjectLabelValue | undefined>();
  const [removeLabel, setRemoveLabel] = useState(false);
  const definition = library.label_definitions.find((label) => label.id === labelId);
  const valid = action === "label" ? Boolean(definition && (removeLabel || value !== undefined)) : Boolean(collectionId && (action !== "move" || collectionId !== fromCollection?.id));
  return <DialogFrame title={`Organize ${count} selected ${count === 1 ? "field" : "fields"}`} onClose={onClose}>
    <div className="pm-dialog-body">
      {error && <Notice tone={conflict ? "warning" : "danger"}>{error}{conflict && <Button onClick={onReload}>Reload shared metadata</Button>}</Notice>}
      <label className="pm-field"><span>Action</span><select value={action} onChange={(event) => setAction(event.target.value as typeof action)}>
        <option value="add">Add to collection</option>
        {fromCollection && <option value="move">Move from {fromCollection.name} to…</option>}
        <option value="remove">Remove from collection</option>
        <option value="label">Set or remove label</option>
      </select></label>
      {action === "label" ? <>
        <label className="pm-field"><span>Label</span><select value={labelId} onChange={(event) => { setLabelId(event.target.value); setValue(undefined); }}>
          <option value="">Choose label…</option>{library.label_definitions.map((label) => <option key={label.id} value={label.id}>{label.name}</option>)}
        </select></label>
        {definition && <><label><input type="checkbox" checked={removeLabel} onChange={(event) => setRemoveLabel(event.target.checked)} /> Remove this label</label>
          {!removeLabel && <TypedLabelEditor key={labelId} definition={definition} value={value} onChange={setValue} />}
          <p>Only this label will change. Setting a value replaces its existing value on each selected field.</p></>}
        {!library.label_definitions.length && <p>Create label types in “Manage collections &amp; labels” first.</p>}
      </> : <>
        <label className="pm-field"><span>Collection</span><select value={collectionId} onChange={(event) => setCollectionId(event.target.value)}>
          <option value="">Choose collection…</option>{library.collections.map((collection) => <option key={collection.id} value={collection.id}>{collection.name}</option>)}
        </select></label>
        <Button onClick={onCreateCollection}>New collection with selected fields…</Button>
        <p>{action === "move" ? `Removes membership in ${fromCollection?.name} and adds the destination. Other memberships are kept.` : action === "remove" ? "Removes only this collection membership. Fields and annotations are kept." : "Adds membership without changing other collections or labels."}</p>
      </>}
    </div>
    <footer className="pm-dialog-actions"><Button disabled={saving} onClick={onClose}>Cancel</Button><Button tone="primary" disabled={saving || conflict || !valid} onClick={() => void onSave(
      action === "label" ? { kind: "label", labelId, value: removeLabel ? undefined : value } : action === "move" ? { kind: "move", collectionId, fromCollectionId: fromCollection!.id } : { kind: action, collectionId }
    )}>{saving ? "Saving…" : `Apply to ${count} fields`}</Button></footer>
  </DialogFrame>;
}

function LabelFilter({
  definition,
  value,
  onChange
}: {
  definition: LabelDefinition;
  value: string;
  onChange: (value: string) => void;
}) {
  if (definition.type === "single_choice" || definition.type === "multi_choice") {
    return (
      <label>
        <span>Value</span>
        <select value={value} onChange={(event) => onChange(event.target.value)}>
          <option value="__assigned__">Any assigned value</option>
          {definition.choices.map((choice) => <option key={choice}>{choice}</option>)}
        </select>
      </label>
    );
  }
  if (definition.type === "boolean") {
    return (
      <label>
        <span>Value</span>
        <select value={value} onChange={(event) => onChange(event.target.value)}>
          <option value="__assigned__">Any assigned value</option>
          <option value="true">Yes</option>
          <option value="false">No</option>
        </select>
      </label>
    );
  }
  return (
    <label>
      <span>{definition.type === "number" ? "Exact value" : "Contains"}</span>
      <input
        type={definition.type === "number" ? "number" : "search"}
        value={value === "__assigned__" ? "" : value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={definition.type === "number" ? "Any value" : "Any text"}
      />
    </label>
  );
}

function CollectionSummary({ projects }: { projects: ManagedProject[] }) {
  const tracked = projects.filter((project) => project.progress);
  if (!tracked.length) return null;
  const started = tracked.filter((project) => project.progress!.cells > 0).length;
  const cells = tracked.reduce((total, project) => total + project.progress!.cells, 0);
  const typed = tracked.reduce((total, project) => total + project.progress!.typed_cells, 0);
  return <p className="pm-collection-summary">
    <strong>{started}</strong> of {tracked.length} fields started · <strong>{cells.toLocaleString()}</strong> cells
    {cells > typed && <> · <strong>{(cells - typed).toLocaleString()}</strong> untyped</>}
  </p>;
}

function TypeComposition({ progress }: { progress: AnnotationProgress }) {
  const colors = cellTypeVocabularyColors(progress.cell_types);
  const counts = Object.entries(progress.type_counts).sort(([, a], [, b]) => b - a);
  if (!counts.length) return <span className="pm-muted-cell">–</span>;
  const summary = counts.map(([type, count]) => `${type}: ${count}`).join("\n");
  return <span className="pm-composition" title={summary}>
    <span className="pm-composition-bar">
      {counts.map(([type, count]) => <i key={type} style={{ flexGrow: count, backgroundColor: colors.get(type) ?? "#8a929c" }} />)}
    </span>
    <span>{counts.length}</span>
  </span>;
}

function ProjectRow({
  project,
  assignment,
  collections,
  titlePrefix,
  labels,
  onEdit,
  selected, onSelect, onCollection, onLabel
}: {
  project: ManagedProject;
  assignment: ProjectAssignment;
  collections: CollectionDefinition[];
  titlePrefix: string;
  labels: LabelDefinition[];
  onEdit: () => void;
  selected: boolean;
  onSelect: (checked: boolean) => void;
  onCollection: (id: string) => void;
  onLabel: (id: string, value: ProjectLabelValue) => void;
}) {
  const collectionMap = new Map(collections.map((item) => [item.id, item]));
  const labelMap = new Map(labels.map((item) => [item.id, item]));
  const progress = project.progress;
  const done = completeness(progress);
  const title = titlePrefix && project.title.startsWith(titlePrefix) ? project.title.slice(titlePrefix.length) : project.title;
  const coverageTitle = progress?.proposals
    ? `${progress.proposals_in_cells} of ${progress.proposals} Cellpose nuclei lie inside a drawn cell`
    : "Share of the field inside drawn cells or empty regions";
  return (
    <article className={`pm-project-row ${selected ? "pm-selected" : ""}`}>
      <input type="checkbox" checked={selected} aria-label={`Select ${project.title}`} onChange={(event) => onSelect(event.target.checked)} />
      <div className="pm-project-main">
        <a href={project.href} title={project.title}>{title}</a>
        <div className="pm-badges">
          {assignment.collection_ids.map((id) => {
            const collection = collectionMap.get(id);
            return collection ? (
              <button onClick={() => onCollection(id)} className="pm-collection-badge" key={id}>
                {collection.color && <i style={{ backgroundColor: collection.color }} />}
                {collection.name}
              </button>
            ) : null;
          })}
          {Object.entries(assignment.labels).map(([id, value]) => {
            const definition = labelMap.get(id);
            return definition ? (
              <button className="pm-label-badge" key={id} onClick={() => onLabel(id, value)}>{definition.name}: {labelValueText(value)}</button>
            ) : null;
          })}
        </div>
      </div>
      {!progress || done === null ? <span className="pm-no-progress">No cell annotation profile</span>
        : progress.cells === 0 && progress.nuclei === 0 ? <span className="pm-no-progress">Not started</span> : <>
        <span className="pm-coverage" title={coverageTitle}>
          <span className="pm-coverage-bar"><i style={{ width: percent(done) }} /></span>
          <span>{progress.proposals ? percent(done) : `${percent(done)} area`}</span>
        </span>
        <span className="pm-number">{progress.cells || "–"}</span>
        <span className={`pm-number ${progress.typed_cells < progress.cells ? "pm-attention" : ""}`}
          title={`${progress.typed_cells} of ${progress.cells} cells have a type`}>
          {progress.cells ? percent(progress.typed_cells / progress.cells) : "–"}
        </span>
        <span className="pm-number" title={`${progress.nuclei_without_cell} nuclei are not inside a drawn cell`}>
          {progress.nuclei || "–"}
          {progress.nuclei_without_cell > 0 && <small>{progress.nuclei_without_cell} without cell</small>}
        </span>
        <TypeComposition progress={progress} />
        <span className="pm-muted-cell">{editedText(progress.edited_at)}</span>
      </>}
      <Button className="pm-row-edit" aria-label={`Collections and labels for ${project.title}`} title="Collections and labels" onClick={onEdit}>Labels</Button>
    </article>
  );
}

function DialogFrame({
  title,
  children,
  onClose
}: {
  title: string;
  children: React.ReactNode;
  onClose: () => void;
}) {
  const dialogRef = useRef<HTMLElement>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    const previousFocus = document.activeElement instanceof HTMLElement
      ? document.activeElement
      : null;
    const dialog = dialogRef.current;
    const focusableSelector = [
      "button:not([disabled])",
      "input:not([disabled])",
      "select:not([disabled])",
      "textarea:not([disabled])",
      "a[href]",
      "[tabindex]:not([tabindex='-1'])"
    ].join(",");

    dialog?.querySelector<HTMLElement>(focusableSelector)?.focus();
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") {
        event.preventDefault();
        onCloseRef.current();
        return;
      }
      if (event.key !== "Tab" || !dialog) return;
      const focusable = Array.from(dialog.querySelectorAll<HTMLElement>(focusableSelector));
      if (focusable.length === 0) {
        event.preventDefault();
        dialog.focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      const focusIsOutside = !dialog.contains(document.activeElement);
      if (event.shiftKey && (document.activeElement === first || document.activeElement === dialog || focusIsOutside)) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && (document.activeElement === last || document.activeElement === dialog || focusIsOutside)) {
        event.preventDefault();
        first.focus();
      }
    }
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      previousFocus?.focus();
    };
  }, []);

  return (
    <div className="pm-dialog-backdrop" role="presentation" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <section
        className="pm-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="pm-dialog-title"
        ref={dialogRef}
        tabIndex={-1}
      >
        <header>
          <h2 id="pm-dialog-title">{title}</h2>
          <Button aria-label="Close dialog" onClick={onClose}>Close</Button>
        </header>
        {children}
      </section>
    </div>
  );
}

function ProjectMetadataDialog({
  project,
  library,
  saving,
  error,
  conflict,
  onReload,
  onClose,
  onSave
}: {
  project: ManagedProject;
  library: ProjectManagementLibrary;
  saving: boolean;
  error: string | null;
  conflict: boolean;
  onReload: () => void;
  onClose: () => void;
  onSave: (assignment: ProjectAssignment) => Promise<void>;
}) {
  const [assignment, setAssignment] = useState(() =>
    assignmentCopy(library.assignments[project.project_id])
  );

  function setLabel(id: string, value: ProjectLabelValue | undefined): void {
    setAssignment((current) => {
      const labels = { ...current.labels };
      if (value === undefined) delete labels[id];
      else labels[id] = value;
      return { ...current, labels };
    });
  }

  return (
    <DialogFrame title={`Project metadata — ${project.title}`} onClose={onClose}>
      <div className="pm-dialog-body">
        <p className="pm-dialog-intro">
          Shared organizational metadata for <code>{project.project_id}</code>. The project title and dataset identity remain defined by its manifest.
        </p>
        {error && (
          <Notice tone={conflict ? "warning" : "danger"} className="pm-dialog-error">
            <span>{error}</span>
            {conflict && <Button onClick={onReload}>Reload shared metadata</Button>}
          </Notice>
        )}
        <fieldset>
          <legend>Collections</legend>
          {library.collections.length === 0 && <p className="pm-muted">No collections are defined.</p>}
          <div className="pm-check-grid">
            {library.collections.map((collection) => (
              <label key={collection.id}>
                <input
                  type="checkbox"
                  checked={assignment.collection_ids.includes(collection.id)}
                  onChange={(event) => setAssignment((current) => ({
                    ...current,
                    collection_ids: event.target.checked
                      ? [...current.collection_ids, collection.id]
                      : current.collection_ids.filter((id) => id !== collection.id)
                  }))}
                />
                {collection.color && <i style={{ backgroundColor: collection.color }} />}
                <span>{collection.name}</span>
              </label>
            ))}
          </div>
        </fieldset>
        <fieldset>
          <legend>Labels</legend>
          {library.label_definitions.length === 0 && <p className="pm-muted">No label types are defined.</p>}
          <div className="pm-label-editors">
            {library.label_definitions.map((definition) => (
              <TypedLabelEditor
                key={definition.id}
                definition={definition}
                value={assignment.labels[definition.id]}
                onChange={(value) => setLabel(definition.id, value)}
              />
            ))}
          </div>
        </fieldset>
      </div>
      <footer className="pm-dialog-actions">
        <Button disabled={saving} onClick={onClose}>Cancel</Button>
        <Button tone="primary" disabled={saving} onClick={() => void onSave(assignment)}>
          {saving ? "Saving…" : "Save metadata"}
        </Button>
      </footer>
    </DialogFrame>
  );
}

function TypedLabelEditor({
  definition,
  value,
  onChange
}: {
  definition: LabelDefinition;
  value: ProjectLabelValue | undefined;
  onChange: (value: ProjectLabelValue | undefined) => void;
}) {
  if (definition.type === "single_choice") {
    return (
      <label className="pm-field">
        <span>{definition.name}</span>
        <select value={typeof value === "string" ? value : ""} onChange={(event) => onChange(event.target.value || undefined)}>
          <option value="">Not set</option>
          {definition.choices.map((choice) => <option key={choice}>{choice}</option>)}
        </select>
      </label>
    );
  }
  if (definition.type === "multi_choice") {
    const selected = Array.isArray(value) ? value : [];
    return (
      <fieldset className="pm-multi-field">
        <legend>{definition.name}</legend>
        <div className="pm-check-grid">
          {definition.choices.map((choice) => (
            <label key={choice}>
              <input
                type="checkbox"
                checked={selected.includes(choice)}
                onChange={(event) => {
                  const next = event.target.checked
                    ? [...selected, choice]
                    : selected.filter((item) => item !== choice);
                  onChange(next.length ? next : undefined);
                }}
              />
              <span>{choice}</span>
            </label>
          ))}
        </div>
      </fieldset>
    );
  }
  if (definition.type === "boolean") {
    return (
      <label className="pm-field">
        <span>{definition.name}</span>
        <select
          value={typeof value === "boolean" ? String(value) : ""}
          onChange={(event) => onChange(event.target.value ? event.target.value === "true" : undefined)}
        >
          <option value="">Not set</option>
          <option value="true">Yes</option>
          <option value="false">No</option>
        </select>
      </label>
    );
  }
  if (definition.type === "number") {
    return (
      <label className="pm-field">
        <span>{definition.name}</span>
        <input
          type="number"
          value={typeof value === "number" ? value : ""}
          onChange={(event) => onChange(event.target.value === "" ? undefined : Number(event.target.value))}
        />
      </label>
    );
  }
  return (
    <label className="pm-field">
      <span>{definition.name}</span>
      <textarea
        rows={3}
        maxLength={4000}
        value={typeof value === "string" ? value : ""}
        onChange={(event) => onChange(event.target.value || undefined)}
      />
    </label>
  );
}

function DefinitionsDialog({
  library,
  saving,
  error,
  conflict,
  onReload,
  onClose,
  onSave
}: {
  library: ProjectManagementLibrary;
  saving: boolean;
  error: string | null;
  conflict: boolean;
  onReload: () => void;
  onClose: () => void;
  onSave: (update: ProjectManagementUpdate) => Promise<void>;
}) {
  const [collections, setCollections] = useState(() => structuredClone(library.collections));
  const [labels, setLabels] = useState(() => structuredClone(library.label_definitions));
  const [choiceDrafts, setChoiceDrafts] = useState<Record<string, string>>(() =>
    Object.fromEntries(library.label_definitions.map((item) => [item.id, item.choices.join("\n")]))
  );
  const [validationError, setValidationError] = useState<string | null>(null);

  const submittedLabels = useMemo(() => labels.map((label) => ({
    ...label,
    name: label.name.trim(),
    choices: label.type === "single_choice" || label.type === "multi_choice"
      ? (choiceDrafts[label.id] ?? "").split("\n").map((value) => value.trim()).filter(Boolean)
      : []
  })), [choiceDrafts, labels]);
  const reconciliation = useMemo(
    () => reconcileProjectAssignments(library.assignments, collections, submittedLabels),
    [collections, library.assignments, submittedLabels]
  );

  function save(): void {
    const names = [...collections.map((item) => item.name), ...labels.map((item) => item.name)];
    if (names.some((name) => !name.trim())) {
      setValidationError("Collection and label names cannot be empty.");
      return;
    }
    const invalidChoice = submittedLabels.find(
      (label) => ["single_choice", "multi_choice"].includes(label.type) && label.choices.length === 0
    );
    if (invalidChoice) {
      setValidationError(`${invalidChoice.name.trim()} requires at least one choice.`);
      return;
    }
    const duplicateChoice = submittedLabels.find(
      (label) => new Set(label.choices).size !== label.choices.length
    );
    if (duplicateChoice) {
      setValidationError(`${duplicateChoice.name} has duplicate choices.`);
      return;
    }
    setValidationError(null);
    void onSave({
      schema_version: 1,
      collections: collections.map((item) => ({
        ...item,
        name: item.name.trim(),
        color: item.color?.trim() || null
      })),
      label_definitions: submittedLabels,
      assignments: reconciliation.assignments
    });
  }

  return (
    <DialogFrame title="Manage collections and label types" onClose={onClose}>
      <div className="pm-dialog-body pm-definition-body">
        <p className="pm-dialog-intro">
          Definitions and assignments are shared across browsers. Collections are flat and a project may belong to several.
          Machine IDs shown below are immutable.
        </p>
        {(validationError || error) && (
          <Notice tone={conflict ? "warning" : "danger"} className="pm-dialog-error">
            <span>{validationError || error}</span>
            {conflict && <Button onClick={onReload}>Reload shared metadata</Button>}
          </Notice>
        )}
        {(reconciliation.impact.labelAssignments > 0 || reconciliation.impact.collectionMemberships > 0) && (
          <Notice tone="warning" className="pm-definition-impact">
            Saving will {reconciliation.impact.labelAssignments > 0 && (
              <>remove or prune {reconciliation.impact.labelAssignments} label {reconciliation.impact.labelAssignments === 1 ? "assignment" : "assignments"}</>
            )}
            {reconciliation.impact.labelAssignments > 0 && reconciliation.impact.collectionMemberships > 0 && <> and </>}
            {reconciliation.impact.collectionMemberships > 0 && (
              <>remove {reconciliation.impact.collectionMemberships} collection {reconciliation.impact.collectionMemberships === 1 ? "membership" : "memberships"}</>
            )}.
          </Notice>
        )}

        <section className="pm-definition-section">
          <header><h3>Collections</h3><Button onClick={() => setCollections((current) => [...current, {
            id: `collection-${crypto.randomUUID()}`,
            name: "New collection",
            color: null
          }])}>Add collection</Button></header>
          {collections.length === 0 && <p className="pm-muted">No collections defined.</p>}
          {collections.map((collection, index) => (
            <div className="pm-definition-row pm-collection-definition" key={collection.id}>
              <span className="pm-machine-id">Machine ID <code>{collection.id}</code></span>
              <label><span>Name</span><input value={collection.name} onChange={(event) => setCollections((current) => current.map((item, position) => position === index ? { ...item, name: event.target.value } : item))} /></label>
              <label><span>Color (optional)</span><input value={collection.color ?? ""} placeholder="#2463a8" pattern="#[0-9a-fA-F]{6}" onChange={(event) => setCollections((current) => current.map((item, position) => position === index ? { ...item, color: event.target.value || null } : item))} /></label>
              <Button tone="danger" onClick={() => {
                setCollections((current) => current.filter((item) => item.id !== collection.id));
              }}>Remove</Button>
            </div>
          ))}
        </section>

        <section className="pm-definition-section">
          <header><h3>Label types</h3><Button onClick={() => setLabels((current) => [...current, {
            id: `label-${crypto.randomUUID()}`,
            name: "New label",
            type: "text",
            choices: []
          }])}>Add label type</Button></header>
          {labels.length === 0 && <p className="pm-muted">No label types defined.</p>}
          {labels.map((label, index) => (
            <div className="pm-definition-row pm-label-definition" key={label.id}>
              <span className="pm-machine-id">Machine ID <code>{label.id}</code></span>
              <label><span>Name</span><input value={label.name} onChange={(event) => setLabels((current) => current.map((item, position) => position === index ? { ...item, name: event.target.value } : item))} /></label>
              <label>
                <span>Type</span>
                <select value={label.type} onChange={(event) => {
                  const type = event.target.value as ProjectLabelType;
                  setLabels((current) => current.map((item, position) => position === index ? {
                    ...item,
                    type,
                    choices: type === "single_choice" || type === "multi_choice" ? item.choices : []
                  } : item));
                  if (type === "single_choice" || type === "multi_choice") {
                    setChoiceDrafts((current) => ({
                      ...current,
                      [label.id]: current[label.id] ?? label.choices.join("\n")
                    }));
                  }
                }}>
                  <option value="single_choice">Single choice</option>
                  <option value="multi_choice">Multiple choice</option>
                  <option value="text">Text</option>
                  <option value="number">Number</option>
                  <option value="boolean">Yes / no</option>
                </select>
              </label>
              {(label.type === "single_choice" || label.type === "multi_choice") && (
                <label className="pm-choice-list">
                  <span>Choices (one per line)</span>
                  <textarea rows={4} value={choiceDrafts[label.id] ?? ""} onChange={(event) => {
                    setChoiceDrafts((current) => ({ ...current, [label.id]: event.target.value }));
                  }} />
                </label>
              )}
              <Button tone="danger" onClick={() => {
                setLabels((current) => current.filter((item) => item.id !== label.id));
              }}>Remove</Button>
            </div>
          ))}
          <p className="pm-muted">Existing values are preserved when they remain exactly valid. Removed choices are pruned, and incompatible values are removed only when definitions are saved.</p>
        </section>
      </div>
      <footer className="pm-dialog-actions">
        <Button disabled={saving} onClick={onClose}>Cancel</Button>
        <Button tone="primary" disabled={saving} onClick={save}>
          {saving ? "Saving…" : "Save definitions"}
        </Button>
      </footer>
    </DialogFrame>
  );
}
