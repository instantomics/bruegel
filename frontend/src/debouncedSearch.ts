import { useCallback, useEffect, useState } from "react";
import { searchExpressionFeatures, searchOverlayCategories } from "./api";
import type { ExpressionFeature, OverlayCategory } from "./types";

export type SearchPhase = "idle" | "waiting" | "searching" | "done" | "error";

export function searchGenes(url: string, query: string, signal: AbortSignal): Promise<OverlayCategory[]> {
  return searchOverlayCategories(url, query, signal).then((response) => response.categories);
}

export function searchExpression(url: string, query: string, signal: AbortSignal): Promise<ExpressionFeature[]> {
  return searchExpressionFeatures(url, query, signal).then((response) => response.features);
}

interface SearchState<T> {
  key: string;
  results: T[];
  phase: SearchPhase;
  error: string | null;
}

/**
 * Searches `url` for the trimmed query after a short pause; no `url` or an empty query means idle.
 * Results belong to the query they answer, so a stale response never shows. `dismiss` hides the
 * results until the query changes. `search` must be a stable, module-level function.
 */
export function useDebouncedSearch<T>(
  url: string | null | undefined,
  query: string,
  search: (url: string, query: string, signal: AbortSignal) => Promise<T[]>
): { results: T[]; phase: SearchPhase; error: string | null; dismiss: () => void } {
  const normalized = query.trim();
  const key = url && normalized ? `${url}\n${normalized}` : "";
  const [state, setState] = useState<SearchState<T>>({ key: "", results: [], phase: "idle", error: null });
  const [dismissedKey, setDismissedKey] = useState<string | null>(null);
  const dismiss = useCallback(() => setDismissedKey(key), [key]);

  useEffect(() => {
    if (!url || !normalized) return;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setState({ key, results: [], phase: "searching", error: null });
      search(url, normalized, controller.signal).then(
        (results) => {
          if (!controller.signal.aborted) setState({ key, results, phase: "done", error: null });
        },
        (error: unknown) => {
          if (controller.signal.aborted) return;
          setState({ key, results: [], phase: "error", error: error instanceof Error ? error.message : "Search failed." });
        }
      );
    }, 180);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [key]);

  if (!key) return { results: [], phase: "idle", error: null, dismiss };
  if (state.key !== key) return { results: [], phase: "waiting", error: null, dismiss };
  return { ...state, results: dismissedKey === key ? [] : state.results, dismiss };
}
