import type { Feature, FeatureCollection, GeoJsonProperties, Geometry } from "geojson";
import type {
  AnnotationRegion,
  CellTranscriptDensityResponse,
  ExpressionSearchResponse,
  GroupPayload,
  NucleusProposalAcceptResponse,
  OverlayCategorySearchResponse,
  PolygonNormalizationResponse,
  ProjectDetail,
  ProjectIndex,
  TranscriptEnrichmentReferenceMode,
  TranscriptEnrichmentResponse,
  TypingComparisonResult,
  TypeAreaComparisonResult
} from "./types";
import type { Panel, StoredPanel } from "./panelSemantics";

// Read from the page; a module loaded without one (a test) has none.
export const basePath = typeof document === "undefined"
  ? ""
  : document.querySelector<HTMLMetaElement>('meta[name="bruegel-base-path"]')?.content ?? "";

const CELL_DENSITY_BATCH_CELL_LIMIT = 10_000;
const CELL_DENSITY_BATCH_BYTE_LIMIT = 9 * 1024 * 1024;

function publicUrl(path: string): string {
  return `${basePath}${path}`;
}

export class ApiError extends Error {
  status: number;
  payload: unknown;

  constructor(status: number, message: string, payload: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.payload = payload;
  }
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
    let detail = response.statusText || `Request failed with status ${response.status}`;
    if (payload && typeof payload === "object" && "detail" in payload) {
      detail = String((payload as { detail: unknown }).detail);
    } else if (payload && typeof payload === "object" && "error" in payload) {
      const errorBody = (payload as { error: unknown }).error;
      if (errorBody && typeof errorBody === "object" && "message" in errorBody) {
        detail = String((errorBody as { message: unknown }).message);
      }
    }
    throw new ApiError(response.status, detail, payload);
  }
  return payload as T;
}

export function getProjects(): Promise<ProjectIndex> {
  return fetch(publicUrl("/api/v1/annotations"), { headers: { Accept: "application/json" } })
    .then(readResponse<ProjectIndex>);
}

export function getProject(projectId: string): Promise<ProjectDetail> {
  return fetch(publicUrl(`/api/v1/annotations/${encodeURIComponent(projectId)}`), {
    headers: { Accept: "application/json" }
  })
    .then(readResponse<ProjectDetail>)
    .then(normalizeProject);
}

export function getTypingComparison(url: string, signal: AbortSignal): Promise<TypingComparisonResult> {
  return fetch(url, { signal, headers: { Accept: "application/json" } }).then(readResponse<TypingComparisonResult>);
}

export function getTypeAreaComparison(url: string, signal: AbortSignal): Promise<TypeAreaComparisonResult> {
  const selected = new URL(url, window.location.href);
  selected.searchParams.set("view", "areas");
  return fetch(selected, { signal, headers: { Accept: "application/json" } }).then(readResponse<TypeAreaComparisonResult>);
}

export function getDirectView(descriptor: string): Promise<ProjectDetail> {
  const query = new URLSearchParams({ descriptor });
  return fetch(publicUrl(`/api/v1/view?${query}`), {
    headers: { Accept: "application/json" }
  })
    .then(readResponse<ProjectDetail>)
    .then(normalizeProject);
}

function normalizeProject(project: ProjectDetail): ProjectDetail {
  if (project.width !== undefined && project.height !== undefined) {
    return { ...project, expressions: project.expressions ?? [] };
  }
  const extent = project.coordinate_extent;
  if (!extent) throw new Error("Project descriptor has no image width, height, or coordinate extent");
  return {
    ...project,
    expressions: project.expressions ?? [],
    width: extent[2] - extent[0],
    height: extent[3] - extent[1]
  };
}

export function getGroup(url: string, signal?: AbortSignal): Promise<GroupPayload> {
  return fetch(url, { signal, headers: { Accept: "application/json" } }).then(
    readResponse<GroupPayload>
  );
}

export function searchExpressionFeatures(
  url: string,
  query: string,
  signal: AbortSignal
): Promise<ExpressionSearchResponse> {
  const requestUrl = new URL(url, window.location.href);
  requestUrl.searchParams.set("q", query);
  return fetch(requestUrl, {
    headers: { Accept: "application/json" },
    signal
  }).then(readResponse<ExpressionSearchResponse>);
}

export function searchOverlayCategories(
  url: string,
  query: string,
  signal: AbortSignal
): Promise<OverlayCategorySearchResponse> {
  const requestUrl = new URL(url, window.location.href);
  requestUrl.searchParams.set("q", query);
  return fetch(requestUrl, {
    headers: { Accept: "application/json" },
    signal
  }).then(readResponse<OverlayCategorySearchResponse>);
}

export async function calculateTranscriptEnrichment(
  url: string,
  target: AnnotationRegion,
  referenceMode: TranscriptEnrichmentReferenceMode,
  references: AnnotationRegion[],
  csrfToken: string,
  signal?: AbortSignal
): Promise<TranscriptEnrichmentResponse> {
  const response = await fetch(url, {
    method: "POST",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      "X-Bruegel-CSRF": csrfToken
    },
    signal,
    body: JSON.stringify({
      target,
      reference_mode: referenceMode,
      references,
      limit: 200
    })
  });
  return readResponse<TranscriptEnrichmentResponse>(response);
}

export async function calculateCellTranscriptDensity(
  url: string,
  feature: string,
  cells: AnnotationRegion[],
  csrfToken: string,
  signal?: AbortSignal
): Promise<CellTranscriptDensityResponse> {
  const encoder = new TextEncoder();
  const emptyRequestSize = encoder.encode(JSON.stringify({ feature, cells: [] })).byteLength;
  const batches: AnnotationRegion[][] = [];
  let batch: AnnotationRegion[] = [];
  let batchSize = emptyRequestSize;
  for (const cell of cells) {
    const cellSize = encoder.encode(JSON.stringify(cell)).byteLength + (batch.length ? 1 : 0);
    if (emptyRequestSize + cellSize > CELL_DENSITY_BATCH_BYTE_LIMIT) {
      throw new Error(`Cell ${cell.annotation_id} is too detailed for density calculation.`);
    }
    if (
      batch.length >= CELL_DENSITY_BATCH_CELL_LIMIT ||
      batchSize + cellSize > CELL_DENSITY_BATCH_BYTE_LIMIT
    ) {
      batches.push(batch);
      batch = [];
      batchSize = emptyRequestSize;
    }
    batch.push(cell);
    batchSize += cellSize;
  }
  if (batch.length) batches.push(batch);

  const results: CellTranscriptDensityResponse[] = [];
  for (const cellsBatch of batches) {
    results.push(
      await requestCellTranscriptDensity(url, feature, cellsBatch, csrfToken, signal)
    );
  }
  const first = results[0];
  if (!first) throw new Error("Cell density calculation requires at least one cell.");
  return { ...first, cells: results.flatMap((result) => result.cells) };
}

async function requestCellTranscriptDensity(
  url: string,
  feature: string,
  cells: AnnotationRegion[],
  csrfToken: string,
  signal?: AbortSignal
): Promise<CellTranscriptDensityResponse> {
  const response = await fetch(url, {
    method: "POST",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      "X-Bruegel-CSRF": csrfToken
    },
    signal,
    body: JSON.stringify({ feature, cells })
  });
  return readResponse<CellTranscriptDensityResponse>(response);
}

export interface PanelLibrary {
  panels: StoredPanel[];
  sources: Array<{ id: string; path: string }>;
  projects: Array<{ project_id: string; title: string; source: string; zones?: string[] }>;
  zone_conflicts?: Array<{ project_id: string; zone: string; panel_ids: string[] }>;
  csrf_token: string;
}

export function getPanelLibrary(signal?: AbortSignal): Promise<PanelLibrary> {
  return fetch(publicUrl("/api/v1/panels"), {
    headers: { Accept: "application/json" },
    cache: "no-store",
    signal
  }).then(readResponse<PanelLibrary>);
}

export function getProjectPanels(projectId: string, signal?: AbortSignal): Promise<StoredPanel[]> {
  return fetch(publicUrl(`/api/v1/annotations/${encodeURIComponent(projectId)}/panels`), {
    headers: { Accept: "application/json" },
    cache: "no-store",
    signal
  }).then(readResponse<{ panels: StoredPanel[] }>).then((payload) => payload.panels);
}

/** Replace a panel at its loaded revision, or create it in a source when revision is null. */
/** Save a panel: one of a project's under the project (the host knows whose it is; a new one
 *  goes where the project's panels are), else in the library (``source`` for a new one). */
export async function putPanel(
  panelId: string,
  panel: Panel,
  revision: string | null,
  source: string | null,
  csrfToken: string,
  projectId?: string
): Promise<StoredPanel> {
  const path = projectId
    ? `/api/v1/annotations/${encodeURIComponent(projectId)}/panels/${encodeURIComponent(panelId)}`
    : `/api/v1/panels/${encodeURIComponent(panelId)}`;
  const response = await fetch(publicUrl(path), {
    method: "PUT",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      ...(revision ? { "If-Match": `"${revision}"` } : {}),
      "X-Bruegel-CSRF": csrfToken
    },
    body: JSON.stringify(revision ? { panel } : { panel, source })
  });
  return readResponse<StoredPanel>(response);
}

export async function deletePanel(panelId: string, revision: string, csrfToken: string): Promise<void> {
  const response = await fetch(publicUrl(`/api/v1/panels/${encodeURIComponent(panelId)}`), {
    method: "DELETE",
    headers: { Accept: "application/json", "If-Match": `"${revision}"`, "X-Bruegel-CSRF": csrfToken }
  });
  await readResponse<null>(response);
}

export async function importGeneratedInitial(
  url: string,
  initialRevision: string,
  csrfToken: string
): Promise<void> {
  const response = await fetch(url, {
    method: "POST",
    headers: {
      Accept: "application/json",
      "If-Match": initialRevision,
      "X-Bruegel-CSRF": csrfToken
    }
  });
  await readResponse<unknown>(response);
}

export async function putGroup(
  url: string,
  revision: string,
  csrfToken: string,
  geojson: FeatureCollection<Geometry, GeoJsonProperties>
): Promise<Pick<GroupPayload, "group_id" | "revision" | "geojson" | "diagnostics">> {
  const response = await fetch(url, {
    method: "PUT",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      "If-Match": revision,
      "X-Bruegel-CSRF": csrfToken
    },
    body: JSON.stringify({ geojson })
  });
  const payload = await readResponse<Pick<GroupPayload, "group_id" | "revision" | "geojson" | "diagnostics">>(response);
  const etag = response.headers.get("ETag")?.replace(/^W\//, "").replace(/^"|"$/g, "");
  return { ...payload, revision: payload.revision ?? etag ?? revision };
}

export interface GroupChangesResult {
  group_id: string;
  revision: string;
  changed: Feature<Geometry, GeoJsonProperties>[];
  deleted: string[];
  diagnostics: GroupPayload["diagnostics"];
}

export async function patchGroup(
  url: string,
  revision: string,
  csrfToken: string,
  changes: { upsert: Feature<Geometry, GeoJsonProperties>[]; delete: string[] }
): Promise<GroupChangesResult> {
  const response = await fetch(url, {
    method: "PATCH",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      "If-Match": revision,
      "X-Bruegel-CSRF": csrfToken
    },
    body: JSON.stringify(changes)
  });
  return readResponse<GroupChangesResult>(response);
}

export async function acceptNucleusProposals(
  url: string,
  revision: string,
  proposalRevision: string,
  viewportExtent: [number, number, number, number],
  csrfToken: string,
  proposalInstanceIds?: string[]
): Promise<NucleusProposalAcceptResponse> {
  const response = await fetch(url, {
    method: "POST",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      "If-Match": revision,
      "X-Bruegel-CSRF": csrfToken
    },
    body: JSON.stringify({
      proposal_revision: proposalRevision,
      viewport_extent: viewportExtent,
      ...(proposalInstanceIds ? { proposal_instance_ids: proposalInstanceIds } : {})
    })
  });
  return readResponse<NucleusProposalAcceptResponse>(response);
}

export async function normalizeGroupPolygons(
  url: string,
  revision: string,
  csrfToken: string
): Promise<PolygonNormalizationResponse> {
  const response = await fetch(url, {
    method: "POST",
    headers: {
      Accept: "application/json",
      "If-Match": revision,
      "X-Bruegel-CSRF": csrfToken
    }
  });
  return readResponse<PolygonNormalizationResponse>(response);
}

export async function exportReviewed(
  url: string,
  revision: string,
  csrfToken: string
): Promise<unknown> {
  const response = await fetch(url, {
    method: "POST",
    headers: {
      Accept: "application/json",
      "If-Match": revision,
      "X-Bruegel-CSRF": csrfToken
    }
  });
  return readResponse<unknown>(response);
}

export async function restartServer(csrfToken: string): Promise<void> {
  try {
    const response = await fetch(publicUrl("/api/v1/restart"), {
      method: "POST",
      headers: { Accept: "application/json", "X-Bruegel-CSRF": csrfToken }
    });
    await readResponse<unknown>(response);
  } catch (error) {
    if (error instanceof ApiError) throw error;
  }
}

export async function waitForRestart(timeoutMs = 60_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  await new Promise((resolve) => window.setTimeout(resolve, 700));
  while (Date.now() < deadline) {
    try {
      const response = await fetch(publicUrl(`/healthz?restart=${Date.now()}`), {
        cache: "no-store"
      });
      if (response.ok) return;
    } catch {
      // Expected while the child process is restarting.
    }
    await new Promise((resolve) => window.setTimeout(resolve, 900));
  }
  throw new Error("The server did not become available within one minute");
}
