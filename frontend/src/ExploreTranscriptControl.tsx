import { useEffect, useMemo, useRef, useState } from "react";

import { searchOverlayCategories } from "./api";
import { ANNOTATION_PALETTE } from "./displayColors";
import { MAX_OVERLAY_GENES } from "./overlaySemantics";
import type {
  OverlayCategory,
  OverlayLayerSpec,
  OverlayViewState,
  TranscriptColorGroup,
  TranscriptGene
} from "./types";
import { Badge, Button } from "./ui";
import "./ExploreTranscriptControl.css";

export interface ExploreTranscriptControlProps {
  depthControl?: React.ReactNode;
  overlay: OverlayLayerSpec;
  setting?: { visible: boolean; opacity: number };
  viewState?: OverlayViewState;
  onLayerChange: (change: Partial<{ visible: boolean; opacity: number }>) => void;
  onViewStateChange: (change: Partial<OverlayViewState>) => void;
}

type SearchPhase = "idle" | "waiting" | "searching" | "done" | "error";

interface GeneRow {
  group: TranscriptColorGroup;
  gene: TranscriptGene;
  geneIndex: number;
}

function requestErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Gene search failed.";
}

function validInputColor(color: string): string {
  return /^#[0-9a-f]{6}$/i.test(color) ? color : ANNOTATION_PALETTE[0];
}

function clampDotSize(size: number): number {
  return Number.isFinite(size) ? Math.min(10, Math.max(1, size)) : 4;
}

function newGroupId(): string {
  return `explore-${crypto.randomUUID()}`;
}

export function ExploreTranscriptControl({
  depthControl,
  overlay,
  setting,
  viewState,
  onLayerChange,
  onViewStateChange
}: ExploreTranscriptControlProps) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<OverlayCategory[]>([]);
  const [searchPhase, setSearchPhase] = useState<SearchPhase>("idle");
  const [searchError, setSearchError] = useState<string | null>(null);
  const requestVersionRef = useRef(0);
  const groups = viewState?.groups ?? [];
  const semanticSearchAvailable = Boolean(
    overlay.available && overlay.category_search_url && overlay.category_tile_url
  );
  const visible = setting?.visible ?? overlay.visible;
  const opacity = setting?.opacity ?? overlay.opacity;

  const geneRows = useMemo<GeneRow[]>(
    () =>
      groups.flatMap((group) =>
        group.genes.map((gene, geneIndex) => ({ group, gene, geneIndex }))
      ),
    [groups]
  );
  const selectedNames = useMemo(
    () => new Set(geneRows.map(({ gene }) => gene.name)),
    [geneRows]
  );
  const availableResults = results.filter((category) => !selectedNames.has(category.name));
  const limitReached = geneRows.length >= MAX_OVERLAY_GENES;

  useEffect(() => {
    const normalizedQuery = query.trim();
    const requestVersion = ++requestVersionRef.current;
    setResults([]);
    setSearchError(null);

    if (!semanticSearchAvailable || normalizedQuery === "" || limitReached) {
      setSearchPhase("idle");
      return;
    }

    setSearchPhase("waiting");
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      if (requestVersion !== requestVersionRef.current) return;
      setSearchPhase("searching");
      searchOverlayCategories(overlay.category_search_url!, normalizedQuery, controller.signal)
        .then((response) => {
          if (controller.signal.aborted || requestVersion !== requestVersionRef.current) return;
          setResults(response.categories);
          setSearchPhase("done");
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted || requestVersion !== requestVersionRef.current) return;
          setResults([]);
          setSearchError(requestErrorMessage(error));
          setSearchPhase("error");
        });
    }, 180);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [limitReached, overlay.category_search_url, query, semanticSearchAvailable]);

  function changeQuery(value: string): void {
    requestVersionRef.current += 1;
    setQuery(value);
    setResults([]);
    setSearchError(null);
    setSearchPhase(value.trim() ? "waiting" : "idle");
  }

  function addGene(category: OverlayCategory): void {
    if (geneRows.length >= MAX_OVERLAY_GENES || selectedNames.has(category.name)) return;
    const size = 4;
    const color = ANNOTATION_PALETTE[geneRows.length % ANNOTATION_PALETTE.length];
    const gene: TranscriptGene = { ...category, enabled: true, size };
    const group: TranscriptColorGroup = {
      id: newGroupId(),
      name: category.name,
      color,
      size,
      enabled: true,
      genes: [gene]
    };
    onViewStateChange({ groups: [...groups, group] });
    onLayerChange({ visible: true });
    changeQuery("");
  }

  function updateGene(
    groupId: string,
    geneIndex: number,
    change: Partial<Pick<TranscriptGene, "enabled" | "size">>,
    groupChange?: Partial<Pick<TranscriptColorGroup, "enabled">>
  ): void {
    onViewStateChange({
      groups: groups.map((group) =>
        group.id === groupId
          ? {
              ...group,
              ...groupChange,
              genes: group.genes.map((gene, index) =>
                index === geneIndex ? { ...gene, ...change } : gene
              )
            }
          : group
      )
    });
  }

  function splitGene(
    groupId: string,
    geneIndex: number,
    change: {
      color?: string;
      enabled?: boolean;
      geneEnabled?: boolean;
    }
  ): void {
    onViewStateChange({
      groups: groups.flatMap((group) => {
        if (group.id !== groupId) return [group];
        const gene = group.genes[geneIndex];
        if (!gene) return [group];
        const remaining = group.genes.filter((_, index) => index !== geneIndex);
        return [
          ...(remaining.length ? [{ ...group, genes: remaining }] : []),
          {
            id: newGroupId(),
            name: gene.name,
            color: change.color ?? group.color,
            size: gene.size,
            enabled: change.enabled ?? group.enabled,
            genes: [{ ...gene, enabled: change.geneEnabled ?? gene.enabled }]
          }
        ];
      })
    });
  }

  function setGeneColor(group: TranscriptColorGroup, geneIndex: number, color: string): void {
    if (group.genes.length === 1) {
      onViewStateChange({
        groups: groups.map((item) => (item.id === group.id ? { ...item, color } : item))
      });
      return;
    }
    splitGene(group.id, geneIndex, { color });
  }

  function toggleGene(group: TranscriptColorGroup, gene: TranscriptGene, geneIndex: number): void {
    const effectivelyVisible = group.enabled && gene.enabled;
    if (effectivelyVisible) {
      updateGene(group.id, geneIndex, { enabled: false });
    } else if (group.enabled) {
      updateGene(group.id, geneIndex, { enabled: true });
    } else if (group.genes.length === 1) {
      updateGene(group.id, geneIndex, { enabled: true }, { enabled: true });
    } else {
      splitGene(group.id, geneIndex, { enabled: true, geneEnabled: true });
    }
  }

  function removeGene(groupId: string, geneIndex: number): void {
    onViewStateChange({
      groups: groups.map((group) =>
        group.id === groupId
          ? { ...group, genes: group.genes.filter((_, index) => index !== geneIndex) }
          : group
      ).filter((group) => group.genes.length > 0)
    });
  }

  function clearGenes(): void {
    onViewStateChange({ groups: [] });
  }

  function searchStatus(): string {
    if (limitReached) return `${MAX_OVERLAY_GENES} gene maximum reached.`;
    if (!query.trim()) return "Search by gene name to add a transcript display.";
    if (searchPhase === "waiting" || searchPhase === "searching") return "Searching…";
    if (searchPhase === "error") return searchError ?? "Gene search failed.";
    if (searchPhase === "done") {
      return `${availableResults.length} ${availableResults.length === 1 ? "result" : "results"}`;
    }
    return "";
  }

  return (
    <section
      className={`explore-transcript-control ${overlay.available ? "" : "is-unavailable"}`}
      aria-label={`${overlay.label} transcript exploration`}
    >
      <header className="explore-transcript-header">
        <label className="explore-transcript-visibility">
          <input
            type="checkbox"
            checked={visible}
            disabled={!overlay.available}
            aria-label={`${visible ? "Hide" : "Show"} ${overlay.label}`}
            onChange={(event) => onLayerChange({ visible: event.target.checked })}
          />
          <span aria-hidden="true" />
        </label>
        <div>
          <strong>{overlay.label}</strong>
          <small>
            {!overlay.available
              ? "Overlay unavailable"
              : overlay.n_points === undefined
                ? "Transcript overlay"
                : `${overlay.n_points.toLocaleString()} transcripts`}
          </small>
        </div>
        <Badge tone={limitReached ? "warning" : "default"}>
          {geneRows.length}/{MAX_OVERLAY_GENES}
        </Badge>
      </header>

      <label className="explore-transcript-opacity">
        <span>Opacity</span>
        <input
          type="range"
          min="0"
          max="1"
          step="0.05"
          value={opacity}
          disabled={!overlay.available}
          aria-label={`Opacity for ${overlay.label}`}
          onChange={(event) => onLayerChange({ opacity: Number(event.target.value) })}
        />
        <output>{Math.round(opacity * 100)}</output>
      </label>
      {depthControl}

      {!overlay.available ? (
        <p className="explore-transcript-unavailable" role="status">
          This transcript overlay is not available for the current project.
        </p>
      ) : !semanticSearchAvailable ? (
        <p className="explore-transcript-unavailable" role="status">
          This overlay does not expose searchable semantic gene categories.
        </p>
      ) : (
        <div className="explore-transcript-body">
          <label className="explore-transcript-search">
            <span>Find genes</span>
            <input
              type="search"
              value={query}
              autoComplete="off"
              disabled={limitReached}
              placeholder={limitReached ? `${MAX_OVERLAY_GENES} gene maximum` : "Search genes"}
              aria-label={`Search genes in ${overlay.label}`}
              onChange={(event) => changeQuery(event.target.value)}
            />
          </label>
          <div
            className={`explore-transcript-search-status ${searchPhase === "error" ? "is-error" : ""}`}
            role="status"
            aria-live="polite"
          >
            {searchStatus()}
          </div>
          {availableResults.length > 0 && (
            <div
              className="explore-transcript-results"
              aria-label={`${overlay.label} exploration gene search results`}
            >
              {availableResults.map((category) => (
                <button
                  type="button"
                  key={category.name}
                  disabled={limitReached}
                  aria-label={`Add ${category.name}, ${category.count.toLocaleString()} transcripts`}
                  onClick={() => addGene(category)}
                >
                  <strong>{category.name}</strong>
                  <small title={overlay.depth ? "Field total across all depths" : undefined}>{category.count.toLocaleString()} transcripts</small>
                </button>
              ))}
            </div>
          )}

          <div className="explore-transcript-selection-heading">
            <span>{geneRows.length === 1 ? "1 selected gene" : `${geneRows.length} selected genes`}</span>
            <Button
              disabled={geneRows.length === 0}
              aria-label={`Clear all genes from ${overlay.label}`}
              onClick={clearGenes}
            >
              Clear all
            </Button>
          </div>

          {geneRows.length === 0 ? (
            <p className="explore-transcript-empty">No genes selected.</p>
          ) : (
            <div className="explore-transcript-genes" aria-label={`${overlay.label} selected genes`}>
              {geneRows.map(({ group, gene, geneIndex }) => {
                const effectivelyVisible = group.enabled && gene.enabled;
                const size = clampDotSize(gene.size);
                return (
                  <article
                    className={`explore-transcript-gene ${effectivelyVisible ? "" : "is-hidden"}`}
                    key={`${group.id}-${gene.name}-${geneIndex}`}
                  >
                    <div className="explore-transcript-gene-title">
                      <input
                        type="color"
                        value={validInputColor(group.color)}
                        aria-label={`Color for ${gene.name}`}
                        onChange={(event) => setGeneColor(group, geneIndex, event.target.value)}
                      />
                      <div>
                        <strong>{gene.name}</strong>
                        <small title={overlay.depth ? "Field total across all depths" : undefined}>{gene.count.toLocaleString()} transcripts</small>
                      </div>
                      <Button
                        active={effectivelyVisible}
                        aria-label={`${effectivelyVisible ? "Hide" : "Show"} gene ${gene.name}`}
                        onClick={() => toggleGene(group, gene, geneIndex)}
                      >
                        {effectivelyVisible ? "Visible" : "Hidden"}
                      </Button>
                    </div>
                    <div className="explore-transcript-gene-controls">
                      <label>
                        <span>Dot size</span>
                        <input
                          type="range"
                          min="1"
                          max="10"
                          step="0.5"
                          value={size}
                          aria-label={`Dot size for ${gene.name}`}
                          onChange={(event) =>
                            updateGene(group.id, geneIndex, { size: Number(event.target.value) })
                          }
                        />
                        <output>{size}×</output>
                      </label>
                      <Button
                        tone="danger"
                        aria-label={`Remove gene ${gene.name}`}
                        onClick={() => removeGene(group.id, geneIndex)}
                      >
                        Remove
                      </Button>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
