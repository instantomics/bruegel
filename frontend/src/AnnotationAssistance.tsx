import { useEffect, useId, useMemo, useRef, useState } from "react";

import {
  analyzeAnnotations,
  type AnnotationAssistanceResponse,
  type CellAssistanceResult,
  type MarkerPanel,
  type PolarityEvidence
} from "./annotationAssistanceApi";
import { basePath } from "./api";
import type { GroupPayload, ProjectDetail, VectorGroupSpec } from "./types";
import { Badge, Button, Notice } from "./ui";
import { depthLabel } from "./depth";
import "./annotationAssistance.css";

export interface AnnotationAssistanceProps {
  open: boolean;
  canEdit: boolean;
  project: ProjectDetail;
  // The panel outside zones; without one, only geometry and missing types are checked there.
  panel: MarkerPanel | null;
  // The panels that score cells lying in each zone.
  zonePanels: Record<string, MarkerPanel>;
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
  overlayId: string;
  markerSignature: string;
};

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "An unexpected request error occurred.";
}

function formatScore(value: number | null): string {
  return value === null ? "not scored" : value.toFixed(3);
}

export function AnnotationAssistance({
  open,
  canEdit,
  project,
  panel,
  zonePanels,
  document,
  onLocate,
  onApplyType,
  onClose
}: AnnotationAssistanceProps) {
  const autoStarted = useRef(false);
  const [selectedOverlayId, setSelectedOverlayId] = useState("");
  // the checks count each cell through the whole section first, as its suggestion does
  const [allDepths, setAllDepths] = useState(true);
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
  const requestRef = useRef<AbortController | null>(null);
  onCloseRef.current = onClose;

  const geometrySignature = document.payload.geojson;
  const transcriptOverlays = useMemo(
    () =>
      project.overlays.filter(
        (overlay) => Boolean(overlay.transcript_enrichment_url || overlay.cell_density_url)
      ),
    [project.overlays]
  );
  const zoneMarkers = Object.fromEntries(Object.entries(zonePanels).filter(([, item]) => item.entries.length));
  const markerSignature = JSON.stringify([panel, zoneMarkers]);
  const hasMarkers = Boolean(panel?.entries.length || Object.keys(zoneMarkers).length);
  const selectedDepth = transcriptOverlays.find(overlay => overlay.overlay_id === selectedOverlayId)?.selected_depth;
  const analysisSignature = `${markerSignature}:${allDepths ? "all" : JSON.stringify(selectedDepth)}`;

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
  }, [document.version, geometrySignature, selectedOverlayId, analysisSignature]);

  useEffect(() => {
    if (!open) return;
    previousFocusRef.current = window.document.activeElement as HTMLElement | null;
    closeRef.current?.querySelector("button")?.focus();
    function keyDown(event: KeyboardEvent): void {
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

  const isFresh = Boolean(
    analysis &&
      analysis.documentVersion === document.version &&
      analysis.geometrySignature === geometrySignature &&
      analysis.markerSignature === analysisSignature &&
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

  async function runAnalysis(): Promise<void> {
    if (analyzing) return;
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
          ...(panel?.entries.length ? { panel } : {}),
          ...(Object.keys(zoneMarkers).length ? { zone_panels: zoneMarkers } : {}),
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
    if (analyzing || autoStarted.current) return;
    if (transcriptOverlays.length && !selectedOverlayId) return;
    autoStarted.current = true;
    void runAnalysis();
  }, [open, selectedOverlayId]);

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

        {(
          <div className="aa-layout">
            <aside className="aa-setup" aria-label="Marker analysis setup">
              {selectedDepth && <label className="depth-scope">Depth <select aria-label="Annotation checks depth" value={allDepths ? "all" : "view"} onChange={event => setAllDepths(event.target.value === "all")}><option value="view">{depthLabel(selectedDepth)} · view</option><option value="all">All depths</option></select></label>}
              <section>
                <h3>Marker evidence</h3>
                {Object.keys(zoneMarkers).length > 0 && (
                  <p>
                    Cells lying in a zone are scored with its panel:{" "}
                    {Object.entries(zoneMarkers).map(([zone, item]) => `${zone}: ${item.name}`).join(" · ")}.
                    Elsewhere the panel below applies.
                  </p>
                )}
                {panel ? (
                  <>
                    <p>From <strong>{panel.name}</strong>, the panel chosen in the transcript sidebar. All of its genes count, including hidden ones.</p>
                    <details><summary>{panel.entries.length} cell types with markers</summary>
                      {panel.entries.map((entry) => (
                        <p key={entry.cell_type}>
                          <strong>{entry.cell_type}</strong><br />{entry.positive_genes.join(", ")}
                          {entry.negative_genes.length > 0 && <><br /><small>not: {entry.negative_genes.join(", ")}</small></>}
                        </p>
                      ))}
                    </details>
                  </>
                ) : (
                  <Notice>
                    No panel with cell-type markers is active, so only geometry and missing types are checked.
                    Choose or link one in the transcript sidebar or on the <a href={`${basePath}/panels/`} target="_blank" rel="noreferrer">Panels page</a>.
                  </Notice>
                )}
              </section>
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
              <Button
                tone="primary"
                className="aa-analyze"
                disabled={analyzing || Boolean(hasMarkers && !selectedOverlayId)}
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
                      The annotations or the panel changed. These results cannot be applied.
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
        {result.zone && <span>Zone: {result.zone}{result.panel_id ? ` · panel ${result.panel_id}` : ""}</span>}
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
