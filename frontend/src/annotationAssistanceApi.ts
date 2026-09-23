import type { FeatureCollection, GeoJsonProperties, Geometry } from "geojson";

import { ApiError, basePath } from "./api";
import type { DepthRange } from "./depth";

export interface MarkerPanelEntry {
  cell_type: string;
  positive_genes: string[];
  negative_genes: string[];
}

export interface MarkerPanel {
  id: string;
  name: string;
  entries: MarkerPanelEntry[];
  minimum_cell_transcripts: number;
  minimum_positive_genes: number;
  ambiguity_margin: number;
}

export interface MarkerPanelLibrary {
  schema_version: 1;
  panels: MarkerPanel[];
  assignments: Record<string, string>;
  revision: string;
  csrf_token: string;
}

export type MarkerPanelLibraryUpdate = Pick<
  MarkerPanelLibrary,
  "schema_version" | "panels" | "assignments"
>;

export interface AutomaticFlag {
  code: string;
  message: string;
  details: Record<string, unknown>;
}

export interface GeneEvidence {
  gene: string;
  count: number;
  log_normalized: number;
}

export interface PolarityEvidence {
  configured_markers: string[];
  dataset_observed_markers: string[];
  detected_in_cell: GeneEvidence[];
  not_detected_in_cell: string[];
  not_observed_in_dataset: string[];
  mean_log_normalized: number | null;
}

export interface CellTypeEvidence {
  cell_type: string;
  eligible: boolean;
  ineligibility_reason: string | null;
  score: number | null;
  positive: PolarityEvidence;
  negative: PolarityEvidence;
}

export interface RankedSuggestion {
  cell_type: string;
  score: number;
  detected_positive_genes: number;
}

export interface CellAssistanceResult {
  annotation_id: string;
  current_cell_type: string | null;
  current_candidates: string[];
  transcript_count: number | null;
  flags: AutomaticFlag[];
  suggestion_state:
    | "suggested"
    | "ambiguous"
    | "insufficient_evidence"
    | "no_panel"
    | "invalid_geometry";
  best_supported_type: string | null;
  score_gap: number | null;
  suggestions: RankedSuggestion[];
  marker_evidence: CellTypeEvidence[];
}

export interface AnnotationAssistanceResponse {
  project_id: string;
  group_id: string;
  document_version: number;
  annotation_revision: string;
  panel_revision: string;
  supported_cell_types: string[];
  unsupported_panel_cell_types: string[];
  counts: {
    feature_count: number;
    cell_count: number;
    valid_cell_count: number;
    transcript_count: number;
    observed_gene_count: number;
  };
  provenance: {
    depth?: DepthRange | null;
    algorithm_id: string;
    panel_id: string | null;
    panel_name: string | null;
    panel_revision: string;
    panel_source: "request" | "project_assignment" | "none" | "current_view";
    overlay_id: string | null;
    score_definition: string;
  };
  resource_limits: Record<string, number>;
  results: CellAssistanceResult[];
}

export interface ColorProfileSeed {
  name: string;
  groups: Array<{
    name: string;
    genes: Array<{ name: string; enabled: boolean }>;
  }>;
}

interface ColorProfileLibrary {
  profiles: ColorProfileSeed[];
}

async function readResponse<T>(response: Response): Promise<T> {
  const text = await response.text();
  let payload: unknown = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = text;
    }
  }
  if (!response.ok) {
    let message = response.statusText || `Request failed with status ${response.status}`;
    if (payload && typeof payload === "object" && "error" in payload) {
      const error = (payload as { error: unknown }).error;
      if (error && typeof error === "object" && "message" in error) {
        message = String((error as { message: unknown }).message);
      }
    }
    throw new ApiError(response.status, message, payload);
  }
  return payload as T;
}

export function getMarkerPanels(signal?: AbortSignal): Promise<MarkerPanelLibrary> {
  return fetch(`${basePath}/api/v1/marker-panels`, {
    headers: { Accept: "application/json" },
    cache: "no-store",
    signal
  }).then(readResponse<MarkerPanelLibrary>);
}

export async function putMarkerPanels(
  update: MarkerPanelLibraryUpdate,
  revision: string,
  csrfToken: string,
  signal?: AbortSignal
): Promise<MarkerPanelLibrary> {
  const response = await fetch(`${basePath}/api/v1/marker-panels`, {
    method: "PUT",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      "If-Match": revision,
      "X-Bruegel-CSRF": csrfToken
    },
    body: JSON.stringify(update),
    signal
  });
  return readResponse<MarkerPanelLibrary>(response);
}

export async function analyzeAnnotations(
  projectId: string,
  request: {
    group_id: string;
    geojson: FeatureCollection<Geometry, GeoJsonProperties>;
    document_version: number;
    panel_id?: string | null;
    current_view_panel?: MarkerPanel;
    depth?: DepthRange;
    overlay_id?: string;
  },
  csrfToken: string,
  signal: AbortSignal
): Promise<AnnotationAssistanceResponse> {
  const response = await fetch(
    `${basePath}/api/v1/annotations/${encodeURIComponent(projectId)}/assistance`,
    {
      method: "POST",
      headers: {
        Accept: "application/json",
        "Content-Type": "application/json",
        "X-Bruegel-CSRF": csrfToken
      },
      body: JSON.stringify(request),
      signal
    }
  );
  return readResponse<AnnotationAssistanceResponse>(response);
}

export function getColorProfileSeeds(signal?: AbortSignal): Promise<ColorProfileSeed[]> {
  return fetch(`${basePath}/api/v1/color-profiles`, {
    headers: { Accept: "application/json" },
    cache: "no-store",
    signal
  })
    .then(readResponse<ColorProfileLibrary>)
    .then((library) => library.profiles);
}
