import { useEffect, useMemo, useState } from "react";

import { analyzeAnnotations, type MarkerPanel } from "./annotationAssistanceApi";
import { currentViewMarkers } from "./currentViewMarkers";
import { cellTypeChoices } from "./displayColors";
import type { GroupPayload, OverlayViewStates, ProjectDetail, SelectedAnnotation, VectorGroupSpec } from "./types";

const AMBIGUITY_MARGIN = 0.25;
const MAX_OPTIONS = 3;

export interface CellSuggestion {
  cellId: string;
  state: "suggested" | "ambiguous" | "insufficient_evidence";
  cellType: string | null;
  // Every type within the ambiguity margin of the best one, best first (at most three).
  options: string[];
  transcriptCount: number | null;
  markers: Array<{ gene: string; count: number }>;
  // The type the cell had when it was scored; a different type now means the annotator decided.
  scoredType: string | null;
}

/** Score the focused profile cell against the sidebar marker groups whenever its outline changes. */
export function useCellSuggestion(
  project: ProjectDetail | null,
  document: { spec: VectorGroupSpec; payload: GroupPayload; version: number } | undefined,
  selection: SelectedAnnotation | null,
  overlayViewStates: OverlayViewStates,
  enabled: boolean
): CellSuggestion | null {
  const [suggestion, setSuggestion] = useState<CellSuggestion | null>(null);
  const cell = enabled && document && selection?.groupId === document.spec.group_id &&
    selection.properties.annotation_kind === "Cell" && selection.feature.geometry
    ? selection
    : null;
  const request = useMemo(() => {
    if (!project || !document || !cell) return null;
    const cellTypes = cellTypeChoices(document.spec);
    for (const overlay of project.overlays) {
      if (!overlay.transcript_enrichment_url) continue;
      const { entries } = currentViewMarkers(overlayViewStates[overlay.overlay_id]?.groups ?? [], cellTypes);
      if (!entries.length) continue;
      const panel: MarkerPanel = {
        id: "current-view", name: "Current transcript groups", entries,
        minimum_cell_transcripts: 20, minimum_positive_genes: 1, ambiguity_margin: AMBIGUITY_MARGIN
      };
      return { overlay, panel };
    }
    return null;
  }, [project, document?.spec, cell !== null, overlayViewStates]);
  const geometryKey = cell ? JSON.stringify(cell.feature.geometry) : "";
  const markerKey = request ? `${request.overlay.overlay_id}:${JSON.stringify(request.panel.entries)}:${JSON.stringify(request.overlay.selected_depth)}` : "";

  useEffect(() => {
    const geometry = cell?.feature.geometry;
    if (!project || !document || !cell || !geometry || !request) {
      setSuggestion(null);
      return;
    }
    // An edited outline invalidates the old call until the new one arrives.
    setSuggestion(null);
    const controller = new AbortController();
    const scoredType = typeof cell.properties.cell_type === "string" ? cell.properties.cell_type : null;
    analyzeAnnotations(
      project.project_id,
      {
        group_id: document.spec.group_id,
        geojson: {
          type: "FeatureCollection",
          features: [{
            type: "Feature",
            id: cell.id,
            geometry,
            properties: {
              instance_id: cell.id,
              annotation_kind: "Cell",
              cell_type: scoredType,
              cell_type_candidates: Array.isArray(cell.properties.cell_type_candidates)
                ? cell.properties.cell_type_candidates.filter((item) => item !== scoredType)
                : []
            }
          }]
        },
        document_version: document.version,
        current_view_panel: request.panel,
        overlay_id: request.overlay.overlay_id,
        ...(request.overlay.selected_depth ? { depth: request.overlay.selected_depth } : {})
      },
      project.csrf_token,
      controller.signal
    ).then((response) => {
      const result = response.results[0];
      if (controller.signal.aborted || !result) return;
      const state = result.suggestion_state;
      if (state !== "suggested" && state !== "ambiguous" && state !== "insufficient_evidence") {
        setSuggestion(null);
        return;
      }
      const best = result.suggestions[0]?.cell_type ?? null;
      const evidence = result.marker_evidence.find((item) => item.cell_type === best);
      setSuggestion({
        cellId: cell.id,
        state,
        cellType: best,
        options: result.suggestions
          .filter((item) => result.suggestions[0].score - item.score < AMBIGUITY_MARGIN)
          .slice(0, MAX_OPTIONS)
          .map((item) => item.cell_type),
        transcriptCount: result.transcript_count,
        markers: (evidence?.positive.detected_in_cell ?? [])
          .map(({ gene, count }) => ({ gene, count }))
          .sort((a, b) => b.count - a.count),
        scoredType
      });
    }).catch(() => {
      // A suggestion is optional help; a failed request simply shows none.
      if (!controller.signal.aborted) setSuggestion(null);
    });
    return () => controller.abort();
  }, [project?.project_id, document?.spec.group_id, cell?.id, geometryKey, markerKey]);

  if (!cell || suggestion?.cellId !== cell.id) return null;
  return suggestion;
}

/** The suggestion still awaits a decision: confident, different from the current type, not overridden. */
export function pendingSuggestion(
  suggestion: CellSuggestion | null,
  currentType: unknown
): string | null {
  if (suggestion?.state !== "suggested" || !suggestion.cellType) return null;
  const current = typeof currentType === "string" ? currentType : null;
  if (current === suggestion.cellType || current !== suggestion.scoredType) return null;
  return suggestion.cellType;
}
