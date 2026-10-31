import { useEffect, useId, useRef, useState } from "react";
import type { Geometry } from "geojson";

import { calculateTranscriptEnrichment } from "./api";
import type { OverlayLayerSpec, SelectedAnnotation, TranscriptEnrichmentResponse } from "./types";

const SHOWN_GENES = 20;
const MIN_COPIES = 2;

/** Genes most enriched in one selected shape against the rest of the field; opened with G, closed with Esc or G. */
export function CellGenesModal({ overlay, target, csrfToken, onClose }: {
  overlay: OverlayLayerSpec;
  target: SelectedAnnotation;
  csrfToken: string;
  onClose: () => void;
}) {
  const [result, setResult] = useState<TranscriptEnrichmentResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const titleId = useId();
  const closeRef = useRef<HTMLButtonElement>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (event.key === "Escape" || event.key.toLowerCase() === "g") {
        event.preventDefault();
        event.stopImmediatePropagation();
        onCloseRef.current();
      }
    }
    window.addEventListener("keydown", handleKeyDown, true);
    return () => {
      window.removeEventListener("keydown", handleKeyDown, true);
      previous?.focus();
    };
  }, []);

  useEffect(() => {
    const geometry = target.feature.geometry;
    if (!overlay.transcript_enrichment_url || !geometry) return;
    const controller = new AbortController();
    calculateTranscriptEnrichment(
      overlay.transcript_enrichment_url,
      { annotation_id: `${target.groupId}:${target.id}`, geometry: structuredClone(geometry) as Geometry },
      "field",
      [],
      csrfToken,
      controller.signal
    ).then(setResult).catch((failure: unknown) => {
      if (!(failure instanceof DOMException && failure.name === "AbortError")) {
        setError(failure instanceof Error ? failure.message : String(failure));
      }
    });
    return () => controller.abort();
  }, [overlay.transcript_enrichment_url, target.groupId, target.id, JSON.stringify(target.feature.geometry)]);

  // The response is ranked by significance in either direction; this view lists only what the shape gains,
  // and a single molecule is too little to call a gene enriched.
  const enriched = result?.features
    .filter((feature) => feature.log2_enrichment > 0 && feature.target_count >= MIN_COPIES)
    .slice(0, SHOWN_GENES) ?? [];
  const cellType = typeof target.properties.cell_type === "string" ? target.properties.cell_type : null;

  return (
    <div className="overlay-modal-backdrop" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <section className="overlay-modal cell-genes-modal" role="dialog" aria-modal="true" aria-labelledby={titleId}>
        <header className="overlay-modal-header">
          <div>
            <h2 id={titleId}>Top genes in this {String(target.properties.annotation_kind ?? "shape").toLowerCase()}</h2>
            <small>{cellType ?? "untyped"} · vs. rest of the field · <kbd>Esc</kbd> to close</small>
          </div>
          <button ref={closeRef} type="button" className="overlay-modal-close" aria-label="Close top genes" onClick={onClose}>
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="m4 4 12 12M16 4 4 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>
          </button>
        </header>
        <div className="overlay-modal-body">
          {error && <p className="operation-error" role="alert">{error}</p>}
          {!result && !error && <p role="status">Counting transcripts…</p>}
          {result && (
            <>
              <p className="cell-genes-summary">
                <strong>{result.target_total.toLocaleString()}</strong> transcripts inside
              </p>
              {enriched.length === 0 ? <p>No gene is enriched in this shape.</p> : (
                <table className="cell-genes-table">
                  <thead><tr><th>Gene</th><th>In shape</th><th>Fold</th><th>p</th></tr></thead>
                  <tbody>
                    {enriched.map((feature) => (
                      <tr key={feature.feature}>
                        <td><strong>{feature.feature}</strong></td>
                        <td>{feature.target_count}</td>
                        <td>×{Math.pow(2, feature.log2_enrichment).toFixed(feature.log2_enrichment >= 3.33 ? 0 : 1)}</td>
                        <td title={`FDR ${feature.adjusted_p_value.toExponential(1)}`}>{feature.p_value.toExponential(0)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              <small className="cell-genes-note">Fold is the gene's share of the shape's transcripts over its share elsewhere in the field. Genes with a single copy are hidden; trust genes with several copies and a small p.</small>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
