import { useLayoutEffect, useMemo, useRef, useState } from "react";
import type { MouseEvent } from "react";
import type { Feature, FeatureCollection, GeoJsonProperties, Geometry } from "geojson";
import { Button, Loading } from "./ui";
import type { AnnotationValue, SelectedAnnotation, VectorGroupSpec } from "./types";

interface TableDocument {
  spec: VectorGroupSpec;
  payload: { geojson: FeatureCollection };
}

export interface AnnotationRow {
  id: string;
  displayId: string;
  geometryType: string;
  properties: Record<string, AnnotationValue>;
  index: number;
  nuclei: AnnotationRow[];
}

const OVERSCAN_ROWS = 12;

/**
 * One row per feature, except that a nucleus whose parent cell is in the same group is folded
 * under that cell instead of getting its own top-level row. Row ids follow the map's feature
 * identifiers: a unique feature id, else a synthetic id from the row position.
 */
export function annotationRows(
  groupId: string,
  features: Feature<Geometry | null, GeoJsonProperties>[]
): AnnotationRow[] {
  const rawIds = features.map((feature) => {
    const rawId = feature.id ?? feature.properties?.instance_id;
    return rawId === null || rawId === undefined ? null : String(rawId);
  });
  const idCounts = new Map<string, number>();
  for (const rawId of rawIds) if (rawId !== null) idCounts.set(rawId, (idCounts.get(rawId) ?? 0) + 1);
  const rows = features.map((feature, index): AnnotationRow => {
    const rawId = rawIds[index];
    return {
      id: rawId !== null && idCounts.get(rawId) === 1 ? rawId : `__bruegel_row__:${groupId}:${index}`,
      displayId: rawId ?? `Row ${index + 1}`,
      geometryType: feature.geometry?.type ?? "Unknown",
      properties: (feature.properties ?? {}) as Record<string, AnnotationValue>,
      index,
      nuclei: []
    };
  });
  const cells = new Map(
    rows.filter((row) => row.properties.annotation_kind === "Cell").map((row) => [row.id, row])
  );
  return rows.filter((row) => {
    const parent = row.properties.annotation_kind === "Nucleus"
      ? cells.get(String(row.properties.parent_cell_id ?? ""))
      : undefined;
    parent?.nuclei.push(row);
    return !parent;
  });
}

interface DisplayRow {
  row: AnnotationRow;
  parent: AnnotationRow | null;
  /** Shown only because a folded nucleus matches the filters. */
  context: boolean;
  /** A cell whose nuclei are listed directly below it. */
  open: boolean;
}

interface TableFilters {
  query: string;
  kind: string;
  cellType: string;
  expanded: ReadonlySet<string>;
}

export function AnnotationTable({
  document,
  documents,
  activeSpec,
  groupSpecs,
  groupLoads,
  onRetry,
  selections,
  open,
  compactWhenClosed = false,
  bulkSelectMode,
  onToggleOpen,
  onActivate,
  onToggleBulk,
  onSelect,
  onShow,
  onDeleteNucleus,
  onZoom,
  onClear
}: {
  document: TableDocument | null;
  documents: TableDocument[];
  activeSpec: VectorGroupSpec;
  groupSpecs: VectorGroupSpec[];
  groupLoads: Record<string, { status: "loading" } | { status: "error"; error: string }>;
  onRetry: () => void;
  selections: SelectedAnnotation[];
  open: boolean;
  bulkSelectMode: boolean;
  onToggleOpen: () => void;
  /** Closed, one small button instead of the groups' tabs (Studio). */
  compactWhenClosed?: boolean;
  onActivate: (groupId: string) => void;
  onToggleBulk: () => void;
  onSelect: (ids: string[], mode: "replace" | "add" | "toggle") => void;
  /** Select one annotation (with its cell unit) as the focused item and zoom the map to it. */
  onShow: (id: string) => void;
  /** Deletes a nucleus listed under its cell, leaving the cell; absent when the group is read-only. */
  onDeleteNucleus?: (id: string) => void;
  onZoom: () => void;
  onClear: () => void;
}) {
  // Filters and unfolded cells survive collapsing the table.
  const [filters, setFilters] = useState<TableFilters>(
    () => ({ query: "", kind: "", cellType: "", expanded: new Set() })
  );
  const tabHeader = (
    <header className="annotation-table-tabs">
      <div className="annotation-table-tablist" role="tablist" aria-label="Vector groups">
        {groupSpecs.map((spec) => {
          const item = documents.find((candidate) => candidate.spec.group_id === spec.group_id);
          const active = spec.group_id === activeSpec.group_id;
          const loadState = groupLoads[spec.group_id];
          const selectedCount = selections.filter(
            (selection) => selection.groupId === spec.group_id
          ).length;
          return (
            <button
              id={`annotation-table-tab-${spec.group_id}`}
              type="button"
              role="tab"
              aria-selected={active}
              aria-controls={active && open ? "annotation-table-content" : undefined}
              className={active ? "active" : ""}
              onClick={() => onActivate(spec.group_id)}
              key={spec.group_id}
            >
              <span>{spec.label}</span>
              <small>{selectedCount > 0 ? `${selectedCount} selected · ` : ""}{item
                ? item.payload.geojson.features.length
                : loadState?.status === "loading" ? "Loading…"
                  : loadState?.status === "error" ? "Load failed" : "Not loaded"}</small>
            </button>
          );
        })}
      </div>
      <button
        type="button"
        className="annotation-table-toggle"
        aria-label={open ? "Collapse annotation tables" : "Expand annotation tables"}
        title={open ? "Collapse annotation tables" : "Expand annotation tables"}
        aria-expanded={open}
        aria-controls="annotation-table-content"
        onClick={onToggleOpen}
      >
        <svg viewBox="0 0 12 12" aria-hidden="true">
          <path d={open ? "m2 4 4 4 4-4" : "m2 8 4-4 4 4"} />
        </svg>
      </button>
    </header>
  );
  if (!open && compactWhenClosed) {
    return (
      <section className="annotation-table-panel is-compact" aria-label="Annotation tables">
        <button
          type="button"
          className="annotation-table-open"
          aria-expanded={false}
          title="Show the annotations of each group as a table"
          onClick={onToggleOpen}
        ><i className="bi bi-table" aria-hidden="true" />Table</button>
      </section>
    );
  }
  if (!open || !document) {
    const loadState = groupLoads[activeSpec.group_id];
    return (
      <section className="annotation-table-panel" aria-label="Annotation tables">
        {tabHeader}
        {open && (
          <div
            id="annotation-table-content"
            className="annotation-table-content"
            role="tabpanel"
            aria-labelledby={`annotation-table-tab-${activeSpec.group_id}`}
            aria-busy={loadState?.status !== "error"}
          >
            {loadState?.status === "error" ? (
              <div className="operation-error" role="alert">
                <span>{loadState.error}</span>
                <Button onClick={onRetry}>Retry loading {activeSpec.label}</Button>
              </div>
            ) : <Loading label={`Loading ${activeSpec.label}`} />}
          </div>
        )}
      </section>
    );
  }
  return (
    <section className="annotation-table-panel" aria-label="Annotation tables">
      {tabHeader}
      <AnnotationTableContent
        document={document}
        filters={filters}
        onFiltersChange={(change) => setFilters((current) => ({ ...current, ...change }))}
        selections={selections}
        bulkSelectMode={bulkSelectMode}
        onToggleBulk={onToggleBulk}
        onSelect={onSelect}
        onShow={onShow}
        onDeleteNucleus={onDeleteNucleus}
        onZoom={onZoom}
        onClear={onClear}
      />
    </section>
  );
}

function AnnotationTableContent({
  document,
  filters,
  onFiltersChange,
  selections,
  bulkSelectMode,
  onToggleBulk,
  onSelect,
  onShow,
  onDeleteNucleus,
  onZoom,
  onClear
}: {
  document: TableDocument;
  filters: TableFilters;
  onFiltersChange: (change: Partial<TableFilters>) => void;
  selections: SelectedAnnotation[];
  bulkSelectMode: boolean;
  onToggleBulk: () => void;
  onSelect: (ids: string[], mode: "replace" | "add" | "toggle") => void;
  onShow: (id: string) => void;
  onDeleteNucleus?: (id: string) => void;
  onZoom: () => void;
  onClear: () => void;
}) {
  const { query, kind: kindFilter, cellType: cellTypeFilter, expanded } = filters;
  const scrollRef = useRef<HTMLDivElement>(null);
  const [viewport, setViewport] = useState({ top: 0, height: 0 });
  const [rowHeight, setRowHeight] = useState(24);
  const groupId = document.spec.group_id;
  const features = document.payload.geojson.features;

  const rows = useMemo(() => annotationRows(groupId, features), [groupId, features]);
  const kindCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const feature of features) {
      const kind = feature.properties?.annotation_kind;
      if (kind !== null && kind !== undefined) counts.set(String(kind), (counts.get(String(kind)) ?? 0) + 1);
    }
    return [...counts];
  }, [features]);

  const normalizedQuery = query.trim().toLowerCase();
  const filtering = Boolean(normalizedQuery || kindFilter || cellTypeFilter);
  const matchingIds = useMemo(() => {
    const matches = (row: AnnotationRow) =>
      (!normalizedQuery ||
        [row.displayId, row.geometryType, ...Object.values(row.properties).map(String)]
          .join(" ")
          .toLowerCase()
          .includes(normalizedQuery)) &&
      (!kindFilter || String(row.properties.annotation_kind ?? "") === kindFilter) &&
      (!cellTypeFilter || String(row.properties.cell_type ?? "") === cellTypeFilter);
    const ids: string[] = [];
    for (const row of rows) {
      if (matches(row)) ids.push(row.id);
      for (const nucleus of row.nuclei) if (matches(nucleus)) ids.push(nucleus.id);
    }
    return ids;
  }, [rows, normalizedQuery, kindFilter, cellTypeFilter]);

  const selectedIds = useMemo(() => new Set(
    selections.filter((selection) => selection.groupId === groupId).map((selection) => selection.id)
  ), [selections, groupId]);
  const focusedId = selections.find((selection) => selection.groupId === groupId && selection.focused)?.id ?? null;

  const displayRows = useMemo(() => {
    const matching = new Set(matchingIds);
    const unitSelected = (row: AnnotationRow) =>
      selectedIds.has(row.id) || row.nuclei.some((nucleus) => selectedIds.has(nucleus.id));
    const shown = rows
      .filter((row) =>
        matching.has(row.id) || unitSelected(row) || row.nuclei.some((nucleus) => matching.has(nucleus.id))
      )
      .sort((left, right) => Number(unitSelected(right)) - Number(unitSelected(left)) || left.index - right.index);
    const flat: DisplayRow[] = [];
    for (const row of shown) {
      // A filter that matches folded nuclei, or a focused nucleus, unfolds its cell.
      const open = row.nuclei.length > 0 && (expanded.has(row.id) || row.nuclei.some((nucleus) =>
        nucleus.id === focusedId || (filtering && matching.has(nucleus.id))
      ));
      flat.push({ row, parent: null, context: filtering && !matching.has(row.id) && !unitSelected(row), open });
      if (open) for (const nucleus of row.nuclei) flat.push({ row: nucleus, parent: row, context: false, open: false });
    }
    return flat;
  }, [rows, matchingIds, selectedIds, focusedId, expanded, filtering]);

  // Only the rows inside the scrolled viewport are rendered. A hidden table (collapsed panel or
  // another mobile tab) has no height and renders none.
  useLayoutEffect(() => {
    const element = scrollRef.current;
    if (!element) return;
    let frame = 0;
    const measure = () => {
      frame = 0;
      setViewport((current) =>
        current.top === element.scrollTop && current.height === element.clientHeight
          ? current
          : { top: element.scrollTop, height: element.clientHeight }
      );
    };
    const schedule = () => { if (!frame) frame = requestAnimationFrame(measure); };
    measure();
    element.addEventListener("scroll", schedule, { passive: true });
    const observer = new ResizeObserver(schedule);
    observer.observe(element);
    return () => {
      element.removeEventListener("scroll", schedule);
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }, []);
  const first = viewport.height > 0 ? Math.max(0, Math.floor(viewport.top / rowHeight) - OVERSCAN_ROWS) : 0;
  const last = viewport.height > 0
    ? Math.min(displayRows.length, Math.ceil((viewport.top + viewport.height) / rowHeight) + OVERSCAN_ROWS)
    : 0;
  // Rows share one height (the tallest rendered so far) so the spacer arithmetic stays exact.
  useLayoutEffect(() => {
    const rendered = scrollRef.current?.querySelectorAll<HTMLTableRowElement>("tbody tr[data-row]");
    let tallest = rowHeight;
    for (const element of rendered ?? []) tallest = Math.max(tallest, element.offsetHeight);
    if (tallest > rowHeight) setRowHeight(tallest);
  });

  function clickRow(event: MouseEvent, item: DisplayRow): void {
    const add = event.shiftKey || event.ctrlKey || event.metaKey;
    if (add || (bulkSelectMode && item.parent)) onSelect([item.row.id], "add");
    // Multiple select mode builds a selection without moving the map on every row.
    else if (bulkSelectMode) onSelect([item.row.id], "toggle");
    else onShow(item.row.id);
  }

  function toggleExpanded(id: string): void {
    const next = new Set(expanded);
    if (!next.delete(id)) next.add(id);
    onFiltersChange({ expanded: next });
  }

  const fields = document.spec.fields;
  const kindChoices = fields.find((field) => field.name === "annotation_kind")?.choices;
  const cellTypeOptions = fields.find((field) => field.name === "cell_type")?.choices;
  const total = features.length;

  return (
    <div
      id="annotation-table-content"
      className="annotation-table-content"
      role="tabpanel"
      aria-labelledby={`annotation-table-tab-${groupId}`}
    >
      <div className="annotation-table-tools">
        <input
          className="pt-input"
          type="search"
          value={query}
          placeholder="Filter ID or fields"
          aria-label="Filter annotations"
          onChange={(event) => onFiltersChange({ query: event.target.value })}
        />
        {kindChoices && (
          <select
            className="pt-input"
            value={kindFilter}
            aria-label="Filter annotation kind"
            onChange={(event) => onFiltersChange({ kind: event.target.value })}
          >
            <option value="">All annotation kinds</option>
            {kindChoices.map((choice) => <option key={String(choice)}>{String(choice)}</option>)}
          </select>
        )}
        {cellTypeOptions && (
          <select
            className="pt-input"
            value={cellTypeFilter}
            aria-label="Filter cell type"
            onChange={(event) => onFiltersChange({ cellType: event.target.value })}
          >
            <option value="">All cell types</option>
            {cellTypeOptions.map((choice) => <option key={String(choice)}>{String(choice)}</option>)}
          </select>
        )}
        <Button active={bulkSelectMode} aria-pressed={bulkSelectMode} onClick={onToggleBulk}>
          Multiple select
        </Button>
        <Button
          disabled={matchingIds.length === 0}
          onClick={() => onSelect(matchingIds, "replace")}
        >
          Select matches ({matchingIds.length})
        </Button>
        <Button disabled={selectedIds.size === 0} title="Zoom the map to the selection (L)" onClick={onZoom}>
          Zoom to selection
        </Button>
        <Button disabled={selectedIds.size === 0} onClick={onClear}>Clear selection</Button>
      </div>
      <p className="annotation-table-count" role="status">
        {filtering ? `${matchingIds.length} of ${total} annotations match` : `${total} annotations`}
        {kindCounts.length > 0 && ` · ${kindCounts.map(([kind, count]) => `${count} ${kind}`).join(" · ")}`}
        {selectedIds.size > 0 && ` · ${selectedIds.size} selected`}
      </p>
      <div className="annotation-table-scroll" ref={scrollRef}>
        <table>
          <thead>
            <tr>
              <th aria-label="Selected" />
              <th>Instance</th>
              <th>Geometry</th>
              {fields.map((field) => (
                <th key={field.name}>{field.label ?? field.name.replaceAll("_", " ")}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {first > 0 && <tr aria-hidden="true" style={{ height: first * rowHeight }} />}
            {displayRows.slice(first, last).map((item) => {
              const { row, parent, open: unitOpen } = item;
              const selected = selectedIds.has(row.id);
              return (
                <tr
                  key={row.id}
                  data-row
                  style={{ height: rowHeight }}
                  className={[
                    selected && "selected",
                    row.id === focusedId && "focused",
                    parent && "nucleus-row",
                    item.context && "context"
                  ].filter(Boolean).join(" ")}
                  aria-selected={selected}
                  onClick={(event) => clickRow(event, item)}
                >
                  <td>
                    {parent && onDeleteNucleus && (
                      <button
                        type="button"
                        className="annotation-table-row-delete"
                        aria-label={`Delete nucleus ${row.displayId} of ${parent.displayId}`}
                        title="Delete this nucleus, keeping its cell"
                        onClick={(event) => {
                          event.stopPropagation();
                          onDeleteNucleus(row.id);
                        }}
                      >
                        ×
                      </button>
                    )}
                    {!parent && (
                      <input
                        type="checkbox"
                        checked={selected}
                        aria-label={`Select ${row.displayId}`}
                        onClick={(event) => event.stopPropagation()}
                        onChange={() => onSelect([row.id], "toggle")}
                      />
                    )}
                  </td>
                  <td>
                    {row.nuclei.length > 0 && (
                      <button
                        type="button"
                        className="annotation-table-expander"
                        aria-expanded={unitOpen}
                        aria-label={`${unitOpen ? "Hide" : "Show"} ${row.nuclei.length} nuclei of ${row.displayId}`}
                        title={`${unitOpen ? "Hide" : "Show"} nuclei`}
                        onClick={(event) => {
                          event.stopPropagation();
                          toggleExpanded(row.id);
                        }}
                      >
                        {unitOpen ? "▾" : "▸"} {row.nuclei.length}
                      </button>
                    )}
                    <code title={row.displayId}>{row.displayId}</code>
                  </td>
                  <td>{row.geometryType}</td>
                  {fields.map((field) => (
                    <td key={field.name}>{String(row.properties[field.name] ?? "-")}</td>
                  ))}
                </tr>
              );
            })}
            {last < displayRows.length && (
              <tr aria-hidden="true" style={{ height: (displayRows.length - last) * rowHeight }} />
            )}
            {displayRows.length === 0 && (
              <tr><td className="annotation-table-empty" colSpan={fields.length + 3}>No matching annotations</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
