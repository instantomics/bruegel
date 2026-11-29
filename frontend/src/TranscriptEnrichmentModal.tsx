import { useEffect,useId,useRef,useState } from "react";
import type { Geometry } from "geojson";
import {
calculateTranscriptEnrichment
} from "./api";
import { depthUrl,depthLabel } from "./depth";
import { Button,Notice } from "./ui";
import type {
AnnotationRegion,OverlayLayerSpec,SelectedAnnotation,
TranscriptEnrichmentReferenceMode,
TranscriptEnrichmentResponse
} from "./types";
import { GroupDocument,messageFrom } from "./workbenchModel";

export interface EnrichmentAnnotationOption {
  key: string;
  label: string;
  kind: string;
  region: AnnotationRegion;
}

export function enrichmentAnnotationOptions(documents: GroupDocument[]): EnrichmentAnnotationOption[] {
  return documents.flatMap((document) => document.payload.geojson.features.flatMap((feature, index) => {
    if (!feature.geometry || !["Polygon", "MultiPolygon"].includes(feature.geometry.type)) return [];
    const properties = feature.properties ?? {};
    const rawId = feature.id ?? properties.instance_id;
    const id = rawId === null || rawId === undefined
      ? `row-${index + 1}`
      : String(rawId);
    const kind = String(properties.annotation_kind ?? document.spec.label);
    const key = `${document.spec.group_id}\0${id}`;
    return [{
      key,
      label: `${kind} · ${id}`,
      kind,
      region: {
        annotation_id: `${document.spec.group_id}:${id}`,
        geometry: structuredClone(feature.geometry)
      }
    }];
  }));
}

export function formatProbability(value: number): string {
  return value < 0.0001 ? value.toExponential(2) : value.toFixed(4);
}

export function TranscriptEnrichmentModal({
  overlay,
  target,
  documents,
  referencesPending,
  referenceLoadError,
  onRetryReferences,
  csrfToken,
  onClose
}: {
  overlay: OverlayLayerSpec;
  target: SelectedAnnotation;
  documents: GroupDocument[];
  referencesPending: boolean;
  referenceLoadError: string | null;
  onRetryReferences: () => void;
  csrfToken: string;
  onClose: () => void;
}) {
  const [referenceMode, setReferenceMode] = useState<TranscriptEnrichmentReferenceMode>("annotated_cells");
  // a shape's genes through the whole section first, as its suggestion counts them
  const [allDepths, setAllDepths] = useState(true);
  const [referenceKey, setReferenceKey] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TranscriptEnrichmentResponse | null>(null);
  const titleId = useId();
  const dialogRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(document.activeElement as HTMLElement | null);
  const onCloseRef = useRef(onClose);
  const requestRef = useRef<AbortController | null>(null);
  onCloseRef.current = onClose;
  const options = enrichmentAnnotationOptions(documents);
  const targetKey = `${target.groupId}\0${target.id}`;
  const comparisonOptions = options.filter((option) => option.key !== targetKey);
  const cellReferences = comparisonOptions.filter((option) => option.kind === "Cell");

  useEffect(() => {
    closeRef.current?.focus();
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopImmediatePropagation();
        onCloseRef.current();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = [...(dialogRef.current?.querySelectorAll<HTMLElement>(
        'button:not([disabled]), select:not([disabled]), [href], [tabindex]:not([tabindex="-1"])'
      ) ?? [])];
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable.at(-1)!;
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    window.addEventListener("keydown", handleKeyDown, true);
    return () => {
      window.removeEventListener("keydown", handleKeyDown, true);
      requestRef.current?.abort();
      previousFocusRef.current?.focus();
    };
  }, []);

  async function runAnalysis(): Promise<void> {
    if (referencesPending && referenceMode !== "field") return;
    const url = allDepths ? depthUrl(overlay.transcript_enrichment_url ?? undefined, null) : overlay.transcript_enrichment_url;
    const geometry = target.feature.geometry;
    if (!url || !geometry || !["Polygon", "MultiPolygon"].includes(geometry.type)) return;
    let references: AnnotationRegion[] = [];
    if (referenceMode === "annotated_cells") references = cellReferences.map((option) => option.region);
    if (referenceMode === "annotation") {
      const selected = comparisonOptions.find((option) => option.key === referenceKey);
      if (!selected) {
        setError("Choose a reference annotation.");
        return;
      }
      references = [selected.region];
    }
    if (referenceMode === "annotated_cells" && references.length === 0) {
      setError("No other annotated cells are available as a reference.");
      return;
    }
    setPending(true);
    setError(null);
    setResult(null);
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    try {
      const response = await calculateTranscriptEnrichment(
        url,
        { annotation_id: `${target.groupId}:${target.id}`, geometry: structuredClone(geometry) as Geometry },
        referenceMode,
        references,
        csrfToken,
        controller.signal
      );
      if (requestRef.current === controller) setResult(response);
    } catch (analysisError) {
      if (!(analysisError instanceof DOMException && analysisError.name === "AbortError")) {
        setError(messageFrom(analysisError));
      }
    } finally {
      if (requestRef.current === controller) {
        requestRef.current = null;
        setPending(false);
      }
    }
  }

  return (
    <div className="overlay-modal-backdrop" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <section
        ref={dialogRef}
        className="overlay-modal enrichment-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
      >
        <header className="overlay-modal-header">
          <div>
            <h2 id={titleId}>Transcript enrichment</h2>
            <small>{target.properties.annotation_kind ?? "Annotation"} · {target.id}</small>
          </div>
          <button ref={closeRef} type="button" className="overlay-modal-close" aria-label="Close transcript enrichment" onClick={onClose}>
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="m4 4 12 12M16 4 4 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>
          </button>
        </header>
        <div className="overlay-modal-body enrichment-modal-body">
          <section className="enrichment-controls">
            {overlay.selected_depth && <label className="depth-scope">Depth <select aria-label="Enrichment depth" disabled={pending} value={allDepths ? "all" : "view"} onChange={event => { setAllDepths(event.target.value === "all"); setResult(null); setError(null); }}><option value="view">{depthLabel(overlay.selected_depth)} · view</option><option value="all">All depths</option></select></label>}
            <label>
              <span>Transcript source</span>
              <strong>{overlay.label}</strong>
            </label>
            <label>
              <span>Reference</span>
              <select
                className="pt-input"
                value={referenceMode}
                disabled={pending}
                aria-label="Transcript enrichment reference"
                onChange={(event) => {
                  setReferenceMode(event.target.value as TranscriptEnrichmentReferenceMode);
                  setError(null);
                  setResult(null);
                }}
              >
                <option value="annotated_cells">All other annotated cells</option>
                <option value="field">Whole remaining field</option>
                <option value="annotation">Another annotation</option>
              </select>
            </label>
            {referenceMode === "annotation" && (
              <label>
                <span>Reference annotation</span>
                <select
                  className="pt-input"
                  value={referenceKey}
                  disabled={pending}
                  aria-label="Reference annotation"
                  onChange={(event) => {
                    setReferenceKey(event.target.value);
                    setError(null);
                    setResult(null);
                  }}
                >
                  <option value="">Choose annotation</option>
                  {comparisonOptions.map((option) => <option key={option.key} value={option.key}>{option.label}</option>)}
                </select>
              </label>
            )}
            {referencesPending && (
              referenceLoadError ? (
                <div className="operation-error" role="alert">
                  <span>{referenceLoadError}</span>
                  <Button onClick={onRetryReferences}>Retry loading references</Button>
                </div>
              ) : <small role="status">Loading reference groups…</small>
            )}
            {referenceMode === "annotated_cells" && !referencesPending && <small>{cellReferences.length} other cell boundaries will be pooled.</small>}
            {referenceMode === "field" && <small>Every molecule outside the target boundary will be pooled.</small>}
            <Button tone="primary" disabled={pending || (referencesPending && referenceMode !== "field")} onClick={() => void runAnalysis()}>
              {pending ? "Calculating..." : "Calculate enrichment"}
            </Button>
            {error && <p className="operation-error" role="alert">{error}</p>}
          </section>
          {result && (
            <section className="enrichment-results" aria-label="Transcript enrichment results">
              <div className="enrichment-summary">
                <strong>{result.target_total.toLocaleString()} target molecules</strong>
                <span>
                  {result.reference_total.toLocaleString()} reference molecules · showing {result.features.length.toLocaleString()} of {result.tested_feature_count.toLocaleString()} features
                </span>
              </div>
              <Notice tone="warning">{result.warning}</Notice>
              <div className="enrichment-table-scroll">
                <table>
                  <thead><tr><th>Feature</th><th>Target</th><th>Reference</th><th>log2 enrichment</th><th>FDR</th></tr></thead>
                  <tbody>
                    {result.features.map((feature) => (
                      <tr key={feature.feature}>
                        <td><strong>{feature.feature}</strong></td>
                        <td>{feature.target_count.toLocaleString()} <small>({(feature.target_fraction * 100).toFixed(2)}%)</small></td>
                        <td>{feature.reference_count.toLocaleString()} <small>({(feature.reference_fraction * 100).toFixed(2)}%)</small></td>
                        <td className={feature.log2_enrichment >= 0 ? "enriched" : "depleted"}>{feature.log2_enrichment.toFixed(2)}</td>
                        <td title={`p = ${formatProbability(feature.p_value)}`}>{formatProbability(feature.adjusted_p_value)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      </section>
    </div>
  );
}
