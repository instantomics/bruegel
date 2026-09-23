import { useEffect, useId, useMemo, useRef, useState } from "react";

import {
  analyzeAnnotations,
  getColorProfileSeeds,
  getMarkerPanels,
  putMarkerPanels,
  type AnnotationAssistanceResponse,
  type CellAssistanceResult,
  type ColorProfileSeed,
  type MarkerPanel,
  type MarkerPanelEntry,
  type MarkerPanelLibrary,
  type MarkerPanelLibraryUpdate,
  type PolarityEvidence
} from "./annotationAssistanceApi";
import type { GroupPayload, OverlayViewStates, ProjectDetail, VectorGroupSpec } from "./types";
import { Badge, Button, Notice } from "./ui";
import { currentViewMarkers } from "./currentViewMarkers";
import { depthLabel } from "./depth";
import "./annotationAssistance.css";

export interface AnnotationAssistanceProps {
  open: boolean;
  canEdit: boolean;
  project: ProjectDetail;
  overlayViewStates: OverlayViewStates;
  document: { spec: VectorGroupSpec; payload: GroupPayload; version: number };
  onLocate: (id: string) => void;
  onApplyType: (id: string, cellType: string, candidate: boolean) => void;
  onClose: () => void;
}

type ReviewFilter = "all" | "flagged" | "untyped" | "ambiguous" | "mismatch";
type AnalysisEnvelope = {
  response: AnnotationAssistanceResponse;
  documentVersion: number;
  geometrySignature: GroupPayload["geojson"];
  panelRevision: string;
  panelId: string;
  overlayId: string;
  markerSignature: string;
};

const DEFAULT_PANEL: Omit<MarkerPanel, "id" | "name"> = {
  entries: [],
  minimum_cell_transcripts: 20,
  minimum_positive_genes: 1,
  ambiguity_margin: 0.25
};

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "An unexpected request error occurred.";
}

function libraryUpdate(library: MarkerPanelLibrary): MarkerPanelLibraryUpdate {
  return {
    schema_version: 1,
    panels: library.panels,
    assignments: library.assignments
  };
}

function clonePanel(panel: MarkerPanel): MarkerPanel {
  return structuredClone(panel);
}

function markerText(markers: string[]): string {
  return markers.join("\n");
}

function parseMarkers(value: string): string[] {
  return value
    .split(/[\n,]/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function panelIdFromName(name: string, existing: Set<string>): string {
  const root = name
    .normalize("NFKD")
    .replace(/[^A-Za-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 70) || "marker-panel";
  let id = root;
  let suffix = 2;
  while (existing.has(id)) id = `${root.slice(0, 74)}-${suffix++}`;
  return id;
}

function formatScore(value: number | null): string {
  return value === null ? "not scored" : value.toFixed(3);
}

export function AnnotationAssistance({
  open,
  canEdit,
  project,
  overlayViewStates,
  document,
  onLocate,
  onApplyType,
  onClose
}: AnnotationAssistanceProps) {
  const [library, setLibrary] = useState<MarkerPanelLibrary | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);
  const [selectedPanelId, setSelectedPanelId] = useState("");
  const [markerSource, setMarkerSource] = useState<"current" | "advanced">("current");
  const autoStarted = useRef(false);
  const [selectedOverlayId, setSelectedOverlayId] = useState("");
  const [allDepths, setAllDepths] = useState(false);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [editingPanel, setEditingPanel] = useState<MarkerPanel | null>(null);
  const [editingExistingId, setEditingExistingId] = useState<string | null>(null);
  const [seedProfiles, setSeedProfiles] = useState<ColorProfileSeed[] | null>(null);
  const [seedProfileName, setSeedProfileName] = useState("");
  const [seedNotice, setSeedNotice] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisEnvelope | null>(null);
  const [reviewFilter, setReviewFilter] = useState<ReviewFilter>("flagged");
  const titleId = useId();
  const dialogRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLSpanElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(
    window.document.activeElement as HTMLElement | null
  );
  const onCloseRef = useRef(onClose);
  const editorOpenRef = useRef(false);
  const requestRef = useRef<AbortController | null>(null);
  onCloseRef.current = onClose;
  editorOpenRef.current = editingPanel !== null;

  const geometrySignature = document.payload.geojson;
  const cellTypes = useMemo(
    () =>
      (document.spec.fields.find((field) => field.name === "cell_type")?.choices ?? []).filter(
        (value): value is string => typeof value === "string"
      ),
    [document.spec.fields]
  );
  const transcriptOverlays = useMemo(
    () =>
      project.overlays.filter(
        (overlay) => Boolean(overlay.transcript_enrichment_url || overlay.cell_density_url)
      ),
    [project.overlays]
  );
  const currentMarkers = useMemo(() => {
    const { entries, unmatched } = currentViewMarkers(overlayViewStates[selectedOverlayId]?.groups ?? [], cellTypes);
    const panel: MarkerPanel = {
      ...DEFAULT_PANEL, id: "current-view", name: "Current transcript groups",
      entries
    };
    return { panel, unmatched };
  }, [overlayViewStates, selectedOverlayId, cellTypes]);
  const markerSignature = JSON.stringify(markerSource === "current" ? currentMarkers.panel : selectedPanelId);
  const hasMarkers = markerSource === "current" ? currentMarkers.panel.entries.length > 0 : Boolean(selectedPanelId);
  const selectedDepth = transcriptOverlays.find(overlay => overlay.overlay_id === selectedOverlayId)?.selected_depth;
  const analysisSignature = `${markerSignature}:${allDepths ? "all" : JSON.stringify(selectedDepth)}`;

  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    setRefreshing(true);
    setLoadError(null);
    getMarkerPanels(controller.signal)
      .then((loaded) => {
        if (controller.signal.aborted) return;
        setLibrary(loaded);
        if (!library) setSelectedPanelId(loaded.assignments[project.project_id] ?? "");
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setLoadError(errorMessage(error));
      })
      .finally(() => { if (!controller.signal.aborted) setRefreshing(false); });
    return () => controller.abort();
  }, [project.project_id, reloadKey, open]);

  useEffect(() => {
    if (transcriptOverlays.length === 1) {
      setSelectedOverlayId(transcriptOverlays[0].overlay_id);
    } else if (
      selectedOverlayId &&
      !transcriptOverlays.some((overlay) => overlay.overlay_id === selectedOverlayId)
    ) {
      setSelectedOverlayId("");
    }
  }, [selectedOverlayId, transcriptOverlays]);

  useEffect(() => {
    requestRef.current?.abort();
    requestRef.current = null;
    setAnalyzing(false);
    setAnalysis(null);
    setAnalysisError(null);
  }, [document.version, geometrySignature, selectedPanelId, selectedOverlayId, library?.revision, analysisSignature]);

  useEffect(() => {
    if (!open) return;
    previousFocusRef.current = window.document.activeElement as HTMLElement | null;
    closeRef.current?.querySelector("button")?.focus();
    function keyDown(event: KeyboardEvent): void {
      if (editorOpenRef.current) return;
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopImmediatePropagation();
        onCloseRef.current();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = [...(dialogRef.current?.querySelectorAll<HTMLElement>(
        'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
      ) ?? [])];
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable.at(-1)!;
      if (!dialogRef.current?.contains(window.document.activeElement)) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
      } else if (event.shiftKey && window.document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && window.document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    window.addEventListener("keydown", keyDown, true);
    return () => {
      window.removeEventListener("keydown", keyDown, true);
      requestRef.current?.abort();
      requestRef.current = null;
      setAnalyzing(false);
      previousFocusRef.current?.focus();
    };
  }, [open]);

  const selectedPanel = library?.panels.find((panel) => panel.id === selectedPanelId) ?? null;
  const assignmentDirty = (library?.assignments[project.project_id] ?? "") !== selectedPanelId;
  const isFresh = Boolean(
    !refreshing && !loadError &&
    analysis &&
      library &&
      analysis.documentVersion === document.version &&
      analysis.geometrySignature === geometrySignature &&
      analysis.panelRevision === library.revision &&
      (markerSource === "current" || analysis.response.panel_revision === library.revision) &&
      analysis.markerSignature === analysisSignature &&
      analysis.panelId === selectedPanelId &&
      analysis.overlayId === selectedOverlayId
  );
  const visibleResults = useMemo(
    () =>
      (analysis?.response.results ?? []).filter((result) => {
        if (reviewFilter === "all") return true;
        if (reviewFilter === "flagged") return result.flags.length > 0;
        if (reviewFilter === "untyped") {
          return result.current_cell_type === null && result.current_candidates.length === 0;
        }
        if (reviewFilter === "ambiguous") return result.suggestion_state === "ambiguous";
        return result.flags.some((flag) => flag.code === "assigned_type_mismatch");
      }),
    [analysis, reviewFilter]
  );

  async function saveUpdate(update: MarkerPanelLibraryUpdate): Promise<MarkerPanelLibrary | null> {
    if (!library) return null;
    setSaving(true);
    setSaveError(null);
    try {
      const saved = await putMarkerPanels(update, library.revision, library.csrf_token);
      setLibrary(saved);
      return saved;
    } catch (error) {
      setSaveError(errorMessage(error));
      return null;
    } finally {
      setSaving(false);
    }
  }

  async function saveAssignment(): Promise<void> {
    if (!library) return;
    const assignments = { ...library.assignments };
    if (selectedPanelId) assignments[project.project_id] = selectedPanelId;
    else delete assignments[project.project_id];
    await saveUpdate({ ...libraryUpdate(library), assignments });
  }

  function startNewPanel(): void {
    setSaveError(null);
    const existing = new Set(library?.panels.map((panel) => panel.id) ?? []);
    setEditingExistingId(null);
    setEditingPanel({
      id: panelIdFromName("New marker panel", existing),
      name: "New marker panel",
      ...structuredClone(DEFAULT_PANEL)
    });
    setSeedNotice(null);
  }

  async function savePanel(): Promise<void> {
    if (!library || !editingPanel) return;
    const panels = library.panels.filter((panel) => panel.id !== editingExistingId);
    if (!editingExistingId && panels.some((panel) => panel.id === editingPanel.id)) {
      setSaveError("A marker panel with this ID already exists.");
      return;
    }
    const saved = await saveUpdate({
      ...libraryUpdate(library),
      panels: [...panels, editingPanel]
    });
    if (saved) {
      setSelectedPanelId(editingPanel.id);
      setEditingPanel(null);
      setEditingExistingId(null);
    }
  }

  async function deletePanel(panelId: string): Promise<void> {
    if (!library) return;
    const assignments = Object.fromEntries(
      Object.entries(library.assignments).filter(([, assigned]) => assigned !== panelId)
    );
    const saved = await saveUpdate({
      ...libraryUpdate(library),
      panels: library.panels.filter((panel) => panel.id !== panelId),
      assignments
    });
    if (saved && selectedPanelId === panelId) setSelectedPanelId("");
  }

  async function loadSeeds(): Promise<void> {
    setSaveError(null);
    try {
      const profiles = await getColorProfileSeeds();
      setSeedProfiles(profiles);
      setSeedProfileName(profiles[0]?.name ?? "");
      if (!profiles.length) setSeedNotice("No shared color profiles are available to import.");
    } catch (error) {
      setSaveError(errorMessage(error));
    }
  }

  function importSeed(): void {
    if (!library || !seedProfiles) return;
    const profile = seedProfiles.find((item) => item.name === seedProfileName);
    if (!profile) return;
    const allowed = new Set(cellTypes);
    const imported = new Map<string, string[]>();
    const skipped: string[] = [];
    for (const group of profile.groups) {
      if (!allowed.has(group.name)) {
        skipped.push(group.name);
        continue;
      }
      const genes = imported.get(group.name) ?? [];
      for (const gene of group.genes) {
        if (gene.enabled && !genes.includes(gene.name)) genes.push(gene.name);
      }
      imported.set(group.name, genes);
    }
    const id = panelIdFromName(profile.name, new Set(library.panels.map((panel) => panel.id)));
    setEditingExistingId(null);
    setEditingPanel({
      id,
      name: `${profile.name} markers`,
      ...structuredClone(DEFAULT_PANEL),
      entries: [...imported].map(([cell_type, positive_genes]) => ({
        cell_type,
        positive_genes,
        negative_genes: []
      }))
    });
    setSeedNotice(
      skipped.length
        ? `Skipped nonmatching color groups (no alias mapping): ${skipped.join(", ")}. Review all imported genes before saving.`
        : "Imported enabled color-profile genes as positive markers. Review them before saving."
    );
  }

  async function runAnalysis(): Promise<void> {
    if (!library || analyzing || refreshing || loadError) return;
    if (hasMarkers && !selectedOverlayId) {
      setAnalysisError("Choose a transcript overlay for marker analysis.");
      return;
    }
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    setAnalyzing(true);
    setAnalysisError(null);
    const captured = {
      documentVersion: document.version,
      geometrySignature,
      panelRevision: library.revision,
      panelId: selectedPanelId,
      overlayId: selectedOverlayId,
      markerSignature: analysisSignature
    };
    try {
      const response = await analyzeAnnotations(
        project.project_id,
        {
          group_id: document.spec.group_id,
          geojson: document.payload.geojson,
          document_version: document.version,
          panel_id: markerSource === "advanced" ? selectedPanelId || null : null,
          ...(markerSource === "current" && hasMarkers ? { current_view_panel: currentMarkers.panel } : {}),
          ...(hasMarkers && selectedOverlayId ? { overlay_id: selectedOverlayId } : {}),
          ...(!allDepths && selectedDepth ? { depth: selectedDepth } : {})
        },
        project.csrf_token,
        controller.signal
      );
      if (!controller.signal.aborted) setAnalysis({ response, ...captured });
    } catch (error) {
      if (!controller.signal.aborted) setAnalysisError(errorMessage(error));
    } finally {
      if (requestRef.current === controller) {
        requestRef.current = null;
        setAnalyzing(false);
      }
    }
  }

  useEffect(() => {
    if (!open) { autoStarted.current = false; return; }
    if (!library || refreshing || loadError || analyzing || autoStarted.current) return;
    if (transcriptOverlays.length && !selectedOverlayId) return;
    autoStarted.current = true;
    void runAnalysis();
  }, [open, library, refreshing, loadError, selectedOverlayId]);

  if (!open) return null;
  return (
    <div
      className="aa-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <section
        ref={dialogRef}
        className="aa-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
      >
        <header className="aa-header">
          <div>
            <span className="aa-kicker">Automatic checks</span>
            <h2 id={titleId}>Check annotations</h2>
            <p>{project.title} · marker evidence is reviewed before any label is applied</p>
          </div>
          <span ref={closeRef}>
            <Button aria-label="Close annotation assistance" onClick={onClose}>Close</Button>
          </span>
        </header>

        {loadError && (
          <Notice tone="danger" className="aa-load-error">
            <span>{loadError}</span>
            <Button onClick={() => setReloadKey((value) => value + 1)}>Retry</Button>
          </Notice>
        )}
        {!library && !loadError && <div className="aa-loading">Loading shared marker panels…</div>}

        {library && (
          <div className="aa-layout">
            <aside className="aa-setup" aria-label="Marker analysis setup">
              {selectedDepth && <label className="depth-scope">Depth <select aria-label="Annotation checks depth" value={allDepths ? "all" : "view"} onChange={event => setAllDepths(event.target.value === "all")}><option value="view">{depthLabel(selectedDepth)} · view</option><option value="all">All depths</option></select></label>}
              <label className="aa-field">
                <span>Marker evidence</span>
                <select value={markerSource} onChange={(event) => setMarkerSource(event.target.value as "current" | "advanced")}>
                  <option value="current">Current transcript groups</option>
                  <option value="advanced">Advanced marker panel</option>
                </select>
              </label>
              {markerSource === "current" && <section>
                <h3>Genes already configured in this view</h3>
                <p>Enabled genes in matching cell-type groups are positive markers. Hidden groups are still included; colors and point sizes do not affect checks.</p>
                <details><summary>{currentMarkers.panel.entries.length} cell-type gene groups</summary>
                  {currentMarkers.panel.entries.map((entry) => <p key={entry.cell_type}><strong>{entry.cell_type}</strong><br />{entry.positive_genes.join(", ")}</p>)}
                </details>
                {currentMarkers.unmatched.length > 0 && <Notice tone="warning">Groups without an exact cell-type match are skipped: {currentMarkers.unmatched.join(", ")}.</Notice>}
                {!hasMarkers && <Notice>No matching gene groups configured. Running structural checks only. Configure transcripts in the viewer to include marker evidence.</Notice>}
              </section>}
              {markerSource === "advanced" && <section>
                <div className="aa-section-heading">
                  <div>
                    <h3>Marker panel</h3>
                    <p>Shared separately from visual color profiles.</p>
                  </div>
                  <Button onClick={startNewPanel}>New</Button>
                </div>
                <label className="aa-field">
                  <span>Panel for this analysis</span>
                  <select
                    value={selectedPanelId}
                    onChange={(event) => setSelectedPanelId(event.target.value)}
                  >
                    <option value="">No panel — structural checks only</option>
                    {library.panels.map((panel) => (
                      <option key={panel.id} value={panel.id}>{panel.name}</option>
                    ))}
                  </select>
                </label>
                {selectedPanel && (
                  <div className="aa-panel-actions">
                     <Button onClick={() => {
                       setSaveError(null);
                      setEditingExistingId(selectedPanel.id);
                      setEditingPanel(clonePanel(selectedPanel));
                      setSeedNotice(null);
                    }}>Edit panel</Button>
                    <Button tone="danger" disabled={saving} onClick={() => void deletePanel(selectedPanel.id)}>
                      Delete
                    </Button>
                  </div>
                )}
                <div className="aa-assignment-row">
                  <span>
                    {assignmentDirty ? "Project assignment has unsaved changes." : "Project assignment is saved."}
                  </span>
                  <Button disabled={!assignmentDirty || saving} onClick={() => void saveAssignment()}>
                    {saving ? "Saving…" : "Save assignment"}
                  </Button>
                </div>
                {selectedPanelId && transcriptOverlays.length === 0 && (
                  <Notice tone="warning">This project exposes no semantic transcript overlay.</Notice>
                )}
                <div className="aa-seed-tools">
                  <Button onClick={() => void loadSeeds()}>Import color profile as draft…</Button>
                  {seedProfiles && seedProfiles.length > 0 && (
                    <div className="aa-seed-picker">
                      <select
                        aria-label="Color profile"
                        value={seedProfileName}
                        onChange={(event) => setSeedProfileName(event.target.value)}
                      >
                        {seedProfiles.map((profile) => <option key={profile.name}>{profile.name}</option>)}
                      </select>
                      <Button onClick={importSeed}>Create editable draft</Button>
                    </div>
                  )}
                </div>
              </section>}
              {transcriptOverlays.length > 1 && <label className="aa-field">
                <span>Transcript overlay</span>
                <select value={selectedOverlayId} onChange={(event) => setSelectedOverlayId(event.target.value)}>
                  <option value="">Choose transcript data…</option>
                  {transcriptOverlays.map((overlay) => <option key={overlay.overlay_id} value={overlay.overlay_id}>{overlay.label}</option>)}
                </select>
              </label>}

              <section className="aa-method-note">
                <h3>Interpretation</h3>
                <p>
                  Scores are marker-evidence heuristics, not probabilities or validated cell-type
                  classifications. Each polarity mean uses only markers observed at least once in
                  the full transcript dataset; counts use the selected depth. Markers not observed anywhere have unknown assay
                  availability and are excluded, not treated as negative evidence. A type must have
                  a positive net score to be suggested.
                </p>
              </section>
              {saveError && (
                <Notice tone="danger">
                  <span>{saveError}</span>
                  <Button onClick={() => setReloadKey((value) => value + 1)}>Reload library</Button>
                </Notice>
              )}
              <Button
                tone="primary"
                className="aa-analyze"
                disabled={analyzing || refreshing || Boolean(loadError) || Boolean(hasMarkers && !selectedOverlayId)}
                onClick={() => void runAnalysis()}
              >
                {analyzing ? "Analyzing…" : "Run automatic checks"}
              </Button>
            </aside>

            <main className="aa-review">
              <header className="aa-review-header">
                <div>
                  <h3>Review results</h3>
                  <p>Labels remain unchanged until you choose Apply type or Add candidate.</p>
                </div>
                {analysis && (
                  <Badge tone={isFresh ? "success" : "warning"}>
                    {isFresh ? "Current" : "Stale — rerun"}
                  </Badge>
                )}
              </header>
              {analysisError && (
                <Notice tone="danger" className="aa-analysis-error">
                  <span>{analysisError}</span>
                  <Button disabled={analyzing} onClick={() => void runAnalysis()}>Retry</Button>
                </Notice>
              )}
              {!analysis && !analysisError && (
                <div className="aa-empty-results">
                  <strong>No analysis yet</strong>
                  <span>Run checks against the current in-memory annotation geometry.</span>
                </div>
              )}
              {analysis && (
                <>
                  <AnalysisSummary analysis={analysis.response} />
                  {!isFresh && (
                    <Notice tone="warning">
                      Annotation geometry/version or the panel library changed. These results cannot be applied.
                    </Notice>
                  )}
                  <div className="aa-filters" aria-label="Result filters">
                    {(["all", "flagged", "untyped", "ambiguous", "mismatch"] as ReviewFilter[]).map(
                      (filter) => (
                        <Button
                          key={filter}
                          active={reviewFilter === filter}
                          onClick={() => setReviewFilter(filter)}
                        >
                          {filter[0].toUpperCase() + filter.slice(1)}
                        </Button>
                      )
                    )}
                  </div>
                  <div className="aa-results" aria-live="polite">
                    {visibleResults.length === 0 && (
                      <div className="aa-empty-results"><span>No cells match this filter.</span></div>
                    )}
                    {visibleResults.map((result) => (
                      <ResultCard
                        key={result.annotation_id}
                        result={result}
                        canApply={isFresh && canEdit}
                        onLocate={() => onLocate(result.annotation_id)}
                        onApply={(cellType, candidate) =>
                          onApplyType(result.annotation_id, cellType, candidate)
                        }
                      />
                    ))}
                  </div>
                </>
              )}
            </main>
          </div>
        )}

        {editingPanel && library && (
          <PanelEditor
            panel={editingPanel}
            isExisting={editingExistingId !== null}
            cellTypes={cellTypes}
            saving={saving}
            notice={saveError ?? seedNotice}
            onChange={setEditingPanel}
            onCancel={() => {
              setEditingPanel(null);
              setEditingExistingId(null);
              setSeedNotice(null);
            }}
            onSave={() => void savePanel()}
          />
        )}
      </section>
    </div>
  );
}

function AnalysisSummary({ analysis }: { analysis: AnnotationAssistanceResponse }) {
  const flagged = analysis.results.filter((result) => result.flags.length > 0).length;
  return (
    <div className="aa-summary">
      <div><strong>{analysis.counts.cell_count}</strong><span>cells</span></div>
      <div><strong>{flagged}</strong><span>flagged</span></div>
      <div><strong>{analysis.counts.transcript_count.toLocaleString()}</strong><span>transcripts</span></div>
      <div><strong>{analysis.counts.observed_gene_count.toLocaleString()}</strong><span>observed genes</span></div>
      <p>
        {analysis.provenance.depth && <strong>{depthLabel(analysis.provenance.depth)} · </strong>}
        <code>{analysis.provenance.algorithm_id}</code>
        {analysis.provenance.panel_name
          ? ` · ${analysis.provenance.panel_name}`
          : " · structural checks only"}
      </p>
      {analysis.unsupported_panel_cell_types.length > 0 && (
        <Notice tone="warning">
          Panel entries outside this manifest's cell_type vocabulary were not scored: {" "}
          {analysis.unsupported_panel_cell_types.join(", ")}.
        </Notice>
      )}
    </div>
  );
}

function ResultCard({
  result,
  canApply,
  onLocate,
  onApply
}: {
  result: CellAssistanceResult;
  canApply: boolean;
  onLocate: () => void;
  onApply: (cellType: string, candidate: boolean) => void;
}) {
  return (
    <article className={`aa-result ${result.flags.length ? "aa-result-flagged" : ""}`}>
      <header>
        <div>
          <code>{result.annotation_id}</code>
          <span>
            {result.current_cell_type ??
              (result.current_candidates.length
                ? `Candidates: ${result.current_candidates.join(", ")}`
                : "Untyped")}
          </span>
        </div>
        <div className="aa-result-status">
          <Badge tone={result.flags.length ? "warning" : "success"}>
            {result.flags.length ? `${result.flags.length} checks` : "No flags"}
          </Badge>
          <Button onClick={onLocate}>Locate</Button>
        </div>
      </header>
      {result.flags.length > 0 && (
        <ul className="aa-flags">
          {result.flags.map((flag, index) => (
            <li key={`${flag.code}-${index}`}><strong>{flag.code.replaceAll("_", " ")}</strong> — {flag.message}</li>
          ))}
        </ul>
      )}
      <div className="aa-result-meta">
        <span>{result.transcript_count === null
          ? result.suggestion_state === "no_panel"
            ? "Transcript signal not analyzed"
            : "Geometry not countable"
          : `${result.transcript_count} transcripts`}</span>
        <span>Call: {result.suggestion_state.replaceAll("_", " ")}</span>
        {result.score_gap !== null && <span>Top gap: {result.score_gap.toFixed(3)}</span>}
      </div>
      {result.suggestions.length > 0 && (
        <div className="aa-suggestions">
          {result.suggestions.slice(0, 3).map((suggestion) => (
            <div key={suggestion.cell_type}>
              <span>
                <strong>{suggestion.cell_type}</strong>
                <small>score {suggestion.score.toFixed(3)} · {suggestion.detected_positive_genes} positive genes</small>
              </span>
              <span className="aa-suggestion-actions">
                <Button
                  tone="primary"
                  disabled={!canApply}
                  onClick={() => onApply(suggestion.cell_type, false)}
                >Apply type</Button>
                <Button
                  disabled={!canApply || result.current_cell_type === suggestion.cell_type || result.current_candidates.includes(suggestion.cell_type)}
                  onClick={() => onApply(suggestion.cell_type, true)}
                >Add candidate</Button>
              </span>
            </div>
          ))}
        </div>
      )}
      {result.marker_evidence.length > 0 && (
        <details className="aa-evidence">
          <summary>Positive and negative marker evidence</summary>
          <div className="aa-evidence-grid">
            {result.marker_evidence.map((evidence) => (
              <section key={evidence.cell_type}>
                <header>
                  <strong>{evidence.cell_type}</strong>
                  <span>{formatScore(evidence.score)}</span>
                </header>
                {!evidence.eligible && <p>Not eligible: {evidence.ineligibility_reason?.replaceAll("_", " ")}</p>}
                <EvidencePolarity label="Positive" evidence={evidence.positive} />
                <EvidencePolarity label="Negative" evidence={evidence.negative} />
              </section>
            ))}
          </div>
        </details>
      )}
    </article>
  );
}

function EvidencePolarity({ label, evidence }: { label: string; evidence: PolarityEvidence }) {
  return (
    <div className="aa-polarity">
      <strong>{label}</strong>
      <span>
        Detected in this cell: {evidence.detected_in_cell.length
          ? evidence.detected_in_cell.map((gene) => `${gene.gene} (${gene.count})`).join(", ")
          : "none"}
      </span>
      <span>
        Observed elsewhere in dataset, not detected in this cell: {evidence.not_detected_in_cell.join(", ") || "none"}
      </span>
      <span>
        Not observed anywhere in supplied dataset (assay availability unknown): {evidence.not_observed_in_dataset.join(", ") || "none"}
      </span>
    </div>
  );
}

function PanelEditor({
  panel,
  isExisting,
  cellTypes,
  saving,
  notice,
  onChange,
  onCancel,
  onSave
}: {
  panel: MarkerPanel;
  isExisting: boolean;
  cellTypes: string[];
  saving: boolean;
  notice: string | null;
  onChange: (panel: MarkerPanel) => void;
  onCancel: () => void;
  onSave: () => void;
}) {
  const titleId = useId();
  const editorRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLSpanElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(
    window.document.activeElement as HTMLElement | null
  );
  const onCancelRef = useRef(onCancel);
  onCancelRef.current = onCancel;
  const used = new Set(panel.entries.map((entry) => entry.cell_type));
  const addable = cellTypes.filter((cellType) => !used.has(cellType));

  useEffect(() => {
    closeRef.current?.querySelector("button")?.focus();
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopImmediatePropagation();
        onCancelRef.current();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = [...(editorRef.current?.querySelectorAll<HTMLElement>(
        'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [href], [tabindex]:not([tabindex="-1"])'
      ) ?? [])];
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable.at(-1)!;
      if (!editorRef.current?.contains(window.document.activeElement)) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
      } else if (event.shiftKey && window.document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && window.document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    window.addEventListener("keydown", handleKeyDown, true);
    return () => {
      window.removeEventListener("keydown", handleKeyDown, true);
      previousFocusRef.current?.focus();
    };
  }, []);

  function updateEntry(index: number, update: Partial<MarkerPanelEntry>): void {
    onChange({
      ...panel,
      entries: panel.entries.map((entry, position) =>
        position === index ? { ...entry, ...update } : entry
      )
    });
  }

  return (
    <div className="aa-editor-backdrop" role="presentation">
      <section
        ref={editorRef}
        className="aa-panel-editor"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
      >
        <header>
          <div>
            <span className="aa-kicker">Editable marker evidence</span>
            <h3 id={titleId}>{isExisting ? "Edit marker panel" : "Create marker panel"}</h3>
          </div>
          <span ref={closeRef}><Button onClick={onCancel}>Close</Button></span>
        </header>
        <div className="aa-editor-body">
          {notice && <Notice tone="warning">{notice}</Notice>}
          <div className="aa-panel-identity">
            <label className="aa-field">
              <span>Stable ID</span>
              <input
                value={panel.id}
                disabled={isExisting}
                pattern="[A-Za-z0-9][A-Za-z0-9._-]*"
                onChange={(event) => onChange({ ...panel, id: event.target.value })}
              />
            </label>
            <label className="aa-field">
              <span>Name</span>
              <input value={panel.name} onChange={(event) => onChange({ ...panel, name: event.target.value })} />
            </label>
          </div>
          <fieldset className="aa-thresholds">
            <legend>Transparent call thresholds</legend>
            <label>
              <span>Minimum cell transcripts</span>
              <input
                type="number"
                min={0}
                value={panel.minimum_cell_transcripts}
                onChange={(event) => onChange({ ...panel, minimum_cell_transcripts: Number(event.target.value) })}
              />
            </label>
            <label>
              <span>Minimum detected positive genes</span>
              <input
                type="number"
                min={1}
                value={panel.minimum_positive_genes}
                onChange={(event) => onChange({ ...panel, minimum_positive_genes: Number(event.target.value) })}
              />
            </label>
            <label>
              <span>Ambiguity score margin</span>
              <input
                type="number"
                min={0}
                step="0.05"
                value={panel.ambiguity_margin}
                onChange={(event) => onChange({ ...panel, ambiguity_margin: Number(event.target.value) })}
              />
            </label>
          </fieldset>
          <div className="aa-entry-heading">
            <div>
              <h4>Cell-type entries</h4>
              <p>Gene names are matched exactly. The same gene may be used for multiple cell types.</p>
            </div>
            <select
              aria-label="Add cell type"
              value=""
              disabled={addable.length === 0}
              onChange={(event) => {
                if (!event.target.value) return;
                onChange({
                  ...panel,
                  entries: [
                    ...panel.entries,
                    { cell_type: event.target.value, positive_genes: [], negative_genes: [] }
                  ]
                });
              }}
            >
              <option value="">Add manifest cell type…</option>
              {addable.map((cellType) => <option key={cellType}>{cellType}</option>)}
            </select>
          </div>
          <div className="aa-entry-list">
            {panel.entries.length === 0 && (
              <div className="aa-empty-results">No marker entries. Add a manifest cell type above.</div>
            )}
            {panel.entries.map((entry, index) => {
              const supported = cellTypes.includes(entry.cell_type);
              return (
                <section className="aa-entry" key={`${entry.cell_type}-${index}`}>
                  <header>
                    <strong>{entry.cell_type}</strong>
                    {!supported && <Badge tone="warning">Not in this manifest</Badge>}
                    <Button
                      tone="danger"
                      onClick={() => onChange({
                        ...panel,
                        entries: panel.entries.filter((_, position) => position !== index)
                      })}
                    >Remove</Button>
                  </header>
                  <div>
                    <label>
                      <span>Positive genes</span>
                      <textarea
                        rows={4}
                        defaultValue={markerText(entry.positive_genes)}
                        placeholder="One exact gene name per line"
                        onChange={(event) => updateEntry(index, { positive_genes: parseMarkers(event.target.value) })}
                      />
                    </label>
                    <label>
                      <span>Negative genes</span>
                      <textarea
                        rows={4}
                        defaultValue={markerText(entry.negative_genes)}
                        placeholder="One exact gene name per line"
                        onChange={(event) => updateEntry(index, { negative_genes: parseMarkers(event.target.value) })}
                      />
                    </label>
                  </div>
                </section>
              );
            })}
          </div>
        </div>
        <footer>
          <span>No fabricated marker genes are added automatically.</span>
          <div>
            <Button disabled={saving} onClick={onCancel}>Cancel</Button>
            <Button tone="primary" disabled={saving || !panel.id || !panel.name} onClick={onSave}>
              {saving ? "Saving…" : "Save shared panel"}
            </Button>
          </div>
        </footer>
      </section>
    </div>
  );
}
