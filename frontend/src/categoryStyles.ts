export interface CategoryStyleEntry {
  gene: string;
  color: string;
  size: number;
}

/** Transcript colours outside every zone (fallback) and inside each zone that has a panel. */
export interface CategoryStyleSpec {
  fallback: CategoryStyleEntry[];
  zones: Record<string, CategoryStyleEntry[]>;
}

const registered = new Map<string, { url: string; body: string; csrfToken: string }>();
const recovering = new Map<string, Promise<boolean>>();

function post(url: string, body: string, csrfToken: string, signal?: AbortSignal): Promise<Response> {
  return fetch(url, {
    method: "POST",
    headers: { Accept: "application/json", "Content-Type": "application/json", "X-Bruegel-CSRF": csrfToken },
    body,
    signal
  });
}

/** Register a style with the server; tiles then name it by the returned digest. */
export async function registerCategoryStyle(
  url: string,
  spec: CategoryStyleSpec,
  csrfToken: string,
  signal?: AbortSignal
): Promise<string> {
  const body = JSON.stringify(spec);
  const response = await post(url, body, csrfToken, signal);
  if (!response.ok) throw new Error(`The transcript style could not be registered (${response.status}).`);
  const { style } = await response.json() as { style: string };
  registered.set(style, { url, body, csrfToken });
  return style;
}

/** Register a failed tile's style again, as a restarted server has forgotten it; true when worth retrying. */
export function recoverCategoryStyle(tileUrl: string): Promise<boolean> {
  const digest = new URL(tileUrl, window.location.href).searchParams.get("style");
  const entry = digest ? registered.get(digest) : undefined;
  if (!digest || !entry) return Promise.resolve(false);
  let pending = recovering.get(digest);
  if (!pending) {
    pending = post(entry.url, entry.body, entry.csrfToken)
      .then((response) => response.ok, () => false)
      .finally(() => recovering.delete(digest));
    recovering.set(digest, pending);
  }
  return pending;
}
