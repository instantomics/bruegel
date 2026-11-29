import { useEffect, useMemo, useState } from "react";

import { analyzeAnnotations, type MarkerPanel } from "./annotationAssistanceApi";
import type { GroupPayload, OverlayLayerSpec, ProjectDetail, SelectedAnnotation, VectorGroupSpec } from "./types";

const MAX_OPTIONS = 3;

export interface SuggestionOption {
  cellType: string;
  markers: Array<{ gene: string; count: number }>;
}

export interface CellSuggestion {
  cellId: string;
  // The zone the cell lies in, when its zone's panel scored it.
  zone: string | null;
  panelId: string | null;
  // Best first; several when they are within the ambiguity margin, none without clear evidence.
  options: SuggestionOption[];
  transcriptCount: number | null;
  // The type the cell had when it was scored; a different type now means the annotator decided.
  scoredType: string | null;
}

/**
 * Score the focused profile cell whenever its outline changes: against the panel of the saved zone it
 * lies in, else against the active marker panel.
 */
export function useCellSuggestion(
  project: ProjectDetail | null,
  document: { spec: VectorGroupSpec; payload: GroupPayload; version: number } | undefined,
  selection: SelectedAnnotation | null,
  overlay: OverlayLayerSpec | undefined,
  panel: MarkerPanel | null,
  zonePanels: Record<string, MarkerPanel>,
  zonesRevision: string | null,
  enabled: boolean
): CellSuggestion | null {
  const [suggestion, setSuggestion] = useState<CellSuggestion | null>(null);
  const cell = enabled && document && selection?.groupId === document.spec.group_id &&
    selection.properties.annotation_kind === "Cell" && selection.feature.geometry
    ? selection
    : null;
  const request = useMemo(() => {
    const zones = Object.fromEntries(Object.entries(zonePanels).filter(([, item]) => item.entries.length));
    return overlay && (panel?.entries.length || Object.keys(zones).length)
      ? { overlay, panel: panel?.entries.length ? panel : null, zones }
      : null;
  }, [overlay, panel, zonePanels]);
  const geometryKey = cell ? JSON.stringify(cell.feature.geometry) : "";
  // A cell's outline stands for it through the whole section: it is scored with its transcripts
  // at every depth, whichever slice the map shows (one 1 µm slice holds a fraction of them).
  const markerKey = request ? `${request.overlay.overlay_id}:${JSON.stringify(request.panel)}:${JSON.stringify(request.zones)}:${zonesRevision}` : "";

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
        ...(request.panel ? { panel: request.panel } : {}),
        zone_panels: request.zones,
        overlay_id: request.overlay.overlay_id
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
      const scoring = [request.panel, ...Object.values(request.zones)].find((item) => item?.id === result.panel_id);
      const margin = scoring?.ambiguity_margin ?? 0;
      setSuggestion({
        cellId: cell.id,
        zone: result.zone ?? null,
        panelId: result.panel_id ?? null,
        options: result.suggestions
          .filter((item) => result.suggestions[0].score - item.score < margin)
          .slice(0, MAX_OPTIONS)
          .map((item) => ({
            cellType: item.cell_type,
            markers: (result.marker_evidence.find((evidence) => evidence.cell_type === item.cell_type)
              ?.positive.detected_in_cell ?? [])
              .map(({ gene, count }) => ({ gene, count }))
              .sort((a, b) => b.count - a.count)
          })),
        transcriptCount: result.transcript_count,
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

/** The suggestion awaits a decision: the cell is not one of the options and was not retyped since scoring. */
export function suggestionPending(suggestion: CellSuggestion | null, currentType: unknown): boolean {
  if (!suggestion?.options.length) return false;
  const current = typeof currentType === "string" ? currentType : null;
  return current === suggestion.scoredType && !suggestion.options.some((option) => option.cellType === current);
}
