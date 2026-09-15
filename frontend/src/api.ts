import type { FeatureCollection, GeoJsonProperties, Geometry } from "geojson";
import type {
  AnnotationRegion,
  ColorProfileLibrary,
  ExpressionSearchResponse,
  GroupPayload,
  NucleusProposalAcceptResponse,
  OverlayCategorySearchResponse,
  ProjectDetail,
  ProjectIndex,
  SavedColorProfileGroup,
  TranscriptEnrichmentReferenceMode,
  TranscriptEnrichmentResponse
} from "./types";

export const basePath =
  document.querySelector<HTMLMetaElement>('meta[name="bruegel-base-path"]')?.content ?? "";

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
    .then(readResponse<ProjectIndex>)
    .then((result) => ({
      ...result,
      projects: result.projects.map((project) => ({
        ...project,
        raster_available: project.raster_available ?? (project.raster_count ?? 0) > 0
      }))
    }));
}

export function getProject(projectId: string): Promise<ProjectDetail> {
  return fetch(publicUrl(`/api/v1/annotations/${encodeURIComponent(projectId)}`), {
    headers: { Accept: "application/json" }
  })
    .then(readResponse<ProjectDetail>)
    .then(normalizeProject);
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

export function getGroup(url: string): Promise<GroupPayload> {
  return fetch(url, { headers: { Accept: "application/json" } }).then(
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

export function getColorProfiles(): Promise<ColorProfileLibrary> {
  return fetch(publicUrl("/api/v1/color-profiles"), {
    headers: { Accept: "application/json" },
    cache: "no-store"
  }).then(readResponse<ColorProfileLibrary>);
}

export async function putColorProfile(
  name: string,
  groups: SavedColorProfileGroup[],
  revision: string,
  csrfToken: string
): Promise<ColorProfileLibrary> {
  const response = await fetch(publicUrl(`/api/v1/color-profiles/${encodeURIComponent(name)}`), {
    method: "PUT",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      "If-Match": revision,
      "X-Bruegel-CSRF": csrfToken
    },
    body: JSON.stringify({ groups })
  });
  return readResponse<ColorProfileLibrary>(response);
}

export async function deleteColorProfile(
  name: string,
  revision: string,
  csrfToken: string
): Promise<ColorProfileLibrary> {
  const response = await fetch(publicUrl(`/api/v1/color-profiles/${encodeURIComponent(name)}`), {
    method: "DELETE",
    headers: {
      Accept: "application/json",
      "If-Match": revision,
      "X-Bruegel-CSRF": csrfToken
    }
  });
  return readResponse<ColorProfileLibrary>(response);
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
