import { ApiError, basePath } from "./api";

export type ProjectLabelType =
  | "single_choice"
  | "multi_choice"
  | "text"
  | "number"
  | "boolean";

export interface CollectionDefinition {
  id: string;
  name: string;
  color?: string | null;
}

export interface LabelDefinition {
  id: string;
  name: string;
  type: ProjectLabelType;
  choices: string[];
}

export type ProjectLabelValue = string | string[] | number | boolean;

export interface ProjectAssignment {
  collection_ids: string[];
  labels: Record<string, ProjectLabelValue>;
}

export interface ProjectManagementLibrary {
  schema_version: 1;
  revision: string;
  csrf_token: string;
  collections: CollectionDefinition[];
  label_definitions: LabelDefinition[];
  assignments: Record<string, ProjectAssignment>;
}

export type ProjectManagementUpdate = Pick<
  ProjectManagementLibrary,
  "schema_version" | "collections" | "label_definitions" | "assignments"
>;

function publicUrl(path: string): string {
  return `${basePath}${path}`;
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
      const body = (payload as { error?: unknown }).error;
      if (body && typeof body === "object" && "message" in body) {
        message = String((body as { message?: unknown }).message);
      }
    }
    throw new ApiError(response.status, message, payload);
  }
  return payload as T;
}

export function getProjectManagement(): Promise<ProjectManagementLibrary> {
  return fetch(publicUrl("/api/v1/project-management"), {
    headers: { Accept: "application/json" },
    cache: "no-store"
  }).then(readResponse<ProjectManagementLibrary>);
}

export async function putProjectManagement(
  update: ProjectManagementUpdate,
  revision: string,
  csrfToken: string
): Promise<ProjectManagementLibrary> {
  const response = await fetch(publicUrl("/api/v1/project-management"), {
    method: "PUT",
    headers: {
      Accept: "application/json",
      "Content-Type": "application/json",
      "If-Match": revision,
      "X-Bruegel-CSRF": csrfToken
    },
    body: JSON.stringify(update)
  });
  return readResponse<ProjectManagementLibrary>(response);
}
