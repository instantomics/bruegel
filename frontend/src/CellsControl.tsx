// A segmentation in the layers panel: its cells' colour, or the table of types colouring them
// with a legend (a colour each, shown or hidden, how many cells), and how filled typed cells
// are.
import { useEffect, useState } from "react";

import { rampColor } from "./cellLinks";
import { LayerControl } from "./layerControls";
import type { CellGeneData, CellLayerSpec, CellTypesData, CellViewState } from "./types";

/** Colours of types in turn: distinct on a dark slide. */
export const CELL_PALETTE = [
  "#4e79ff", "#ff7f0e", "#2ca02c", "#e5484d", "#a970ff", "#8c564b", "#ff6ad5", "#9ca3af", "#d8d824", "#17becf",
  "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#dbdb8d", "#9edae5", "#1f9e89", "#b5651d"
];
export const NO_TYPE_COLOR = "#6b7280";

/** Each type's colour: as this viewer set it, else as the project names it, else the
 * palette's. */
export function typeColors(spec: CellLayerSpec, typesId: string, data: CellTypesData, state: CellViewState): string[] {
  const named = spec.types.find((t) => t.types_id === typesId)?.colors ?? {};
  const mine = state.colors[typesId] ?? {};
  return data.categories.map((c, i) => mine[c] ?? named[c] ?? CELL_PALETTE[i % CELL_PALETTE.length]);
}

export function startCellViewState(spec: CellLayerSpec): CellViewState {
  return { color: spec.color, color_by: spec.color_by, gene: null, fill: spec.fill_opacity, hidden: {}, colors: {} };
}

function count(n: number): string {
  return n.toLocaleString("en-US");
}

export function CellsControl({
  spec,
  setting,
  viewState,
  types,
  onLayerChange,
  onViewStateChange,
  embeddingOpen = false,
  onEmbedding,
  gene = null,
  chosen = 0,
  onClearChosen
}: {
  spec: CellLayerSpec;
  setting?: { visible: boolean; opacity: number };
  viewState: CellViewState;
  /** the table of types colouring the cells, once read (null: none or not yet) */
  types: CellTypesData | null;
  onLayerChange: (change: Partial<{ visible: boolean; opacity: number }>) => void;
  onViewStateChange: (state: CellViewState) => void;
  /** whether its embedding is open beside the map; opens or closes it (none: it has none) */
  embeddingOpen?: boolean;
  onEmbedding?: () => void;
  /** the gene colouring the cells, once read */
  gene?: CellGeneData | null;
  /** how many of its cells are chosen (on the map or in the embedding); chooses none */
  chosen?: number;
  onClearChosen?: () => void;
}) {
  const byGene = typeof viewState.gene === "string";
  const by = byGene ? null : viewState.color_by;
  const hidden = new Set(by ? viewState.hidden[by] ?? [] : []);
  const colors = by && types ? typeColors(spec, by, types, viewState) : [];
  const toggle = (name: string) => {
    if (!by) return;
    const next = new Set(hidden);
    if (next.has(name)) next.delete(name);
    else next.add(name);
    onViewStateChange({ ...viewState, hidden: { ...viewState.hidden, [by]: [...next] } });
  };
  const recolor = (name: string, color: string) => {
    if (!by) return;
    onViewStateChange({ ...viewState, colors: { ...viewState.colors, [by]: { ...(viewState.colors[by] ?? {}), [name]: color } } });
  };
  const none = types ? types.codes.length - types.counts.reduce((a, b) => a + b, 0) : 0;
  const detail = spec.available
    ? [`${count(spec.cells)} cells`, spec.plane !== null ? `plane ${spec.plane}` : "", spec.repaired ? `${count(spec.repaired)} outlines repaired` : ""].filter(Boolean).join(" · ")
    : "Unavailable";
  return (
    <div className="cells-control">
      <LayerControl label={spec.label} detail={detail} color={by ? "#9fd3ff" : viewState.color} disabled={!spec.available} setting={setting} onChange={onLayerChange} />
      {spec.available && (
        <div className="cells-body">
          {onEmbedding && (
            <button type="button" className="cells-embedding" aria-pressed={embeddingOpen} title={embeddingOpen ? "Close the embedding" : "Show the cells in their embedding, beside the map"} onClick={onEmbedding}>
              <i className="bi bi-diagram-3" aria-hidden="true" />
              {spec.embeddings.map((e) => e.label).join(", ")}
            </button>
          )}
          {chosen > 0 && (
            <div className="cells-chosen">
              <span>{count(chosen)} chosen</span>
              {onClearChosen && (
                <button type="button" title="Choose none (Esc)" onClick={onClearChosen}>
                  Clear
                </button>
              )}
            </div>
          )}
          {spec.types.length > 0 && (
            <div className="cells-by" role="group" aria-label={`Colour ${spec.label} by`}>
              <span>Colour by</span>
              <button type="button" aria-pressed={!by && !byGene} onClick={() => onViewStateChange({ ...viewState, color_by: null, gene: null })}>
                None
              </button>
              {spec.types.map((t) => (
                <button key={t.types_id} type="button" aria-pressed={by === t.types_id} onClick={() => onViewStateChange({ ...viewState, color_by: t.types_id, gene: null })}>
                  {t.label}
                </button>
              ))}
              {spec.gene_url && (
                <button type="button" aria-pressed={byGene} onClick={() => onViewStateChange({ ...viewState, gene: viewState.gene ?? "" })}>
                  Gene
                </button>
              )}
            </div>
          )}
          {byGene && spec.gene_search_url && (
            <CellGenePicker
              searchUrl={spec.gene_search_url}
              value={viewState.gene ?? ""}
              data={gene}
              onPick={(name) => onViewStateChange({ ...viewState, gene: name })}
            />
          )}
          {!by && !byGene && (
            <label className="cells-row">
              <input type="color" value={viewState.color} aria-label={`Colour of ${spec.label}`} onChange={(event) => onViewStateChange({ ...viewState, color: event.target.value })} />
              <span>Outlines</span>
            </label>
          )}
          {by && !types && <p className="puncta-note">Loading types…</p>}
          {by && types && (
            <>
              <label className="cells-row cells-fill" title="How filled a typed cell is (0: its outline only)">
                <span>Fill</span>
                <input type="range" min={0} max={1} step={0.05} value={viewState.fill} onChange={(event) => onViewStateChange({ ...viewState, fill: Number(event.target.value) })} />
              </label>
              <ul className="cells-legend">
                {types.categories.map((name, i) => (
                  <li key={name}>
                    <input type="checkbox" checked={!hidden.has(name)} aria-label={`Show ${name}`} onChange={() => toggle(name)} />
                    <input type="color" value={colors[i]} aria-label={`Colour of ${name}`} onChange={(event) => recolor(name, event.target.value)} />
                    <span className="cells-type">{name}</span>
                    <small>{count(types.counts[i])}</small>
                  </li>
                ))}
                {none > 0 && (
                  <li>
                    <input type="checkbox" checked={!hidden.has("")} aria-label="Show cells without a type" onChange={() => toggle("")} />
                    <span className="cells-swatch" style={{ background: NO_TYPE_COLOR }} />
                    <span className="cells-type">No type</span>
                    <small>{count(none)}</small>
                  </li>
                )}
              </ul>
              {types.unmatched > 0 && <p className="puncta-note">{count(types.unmatched)} rows of the table name no cell of this segmentation.</p>}
            </>
          )}
          {spec.diagnostics.map((d) => (
            <p key={d} className="puncta-note">
              {d}
            </p>
          ))}
        </div>
      )}
    </div>
  );
}

/** The gene colouring the cells: its name (with the genes of the counts as suggestions), and
 * its colours from none to its 99th percentile of the cells holding it. */
function CellGenePicker({ searchUrl, value, data, onPick }: {
  searchUrl: string;
  value: string;
  data: CellGeneData | null;
  onPick: (name: string) => void;
}) {
  const [text, setText] = useState(value);
  const [found, setFound] = useState<string[]>([]);
  useEffect(() => setText(value), [value]);
  useEffect(() => {
    const t = window.setTimeout(() => {
      const url = new URL(searchUrl, window.location.href);
      url.searchParams.set("q", text);
      void fetch(url)
        .then((r) => (r.ok ? r.json() : { genes: [] }))
        .then((got: { genes: string[] }) => setFound(got.genes))
        .catch(() => undefined);
    }, 150);
    return () => window.clearTimeout(t);
  }, [searchUrl, text]);
  const id = `cell-genes-${searchUrl.length}`;
  const high = data ? data.p99 || data.max : 0;
  return (
    <div className="cells-gene">
      <input
        className="pt-input"
        list={id}
        value={text}
        placeholder="A gene…"
        aria-label="Gene colouring the cells"
        onChange={(event) => {
          setText(event.target.value);
          if (found.some((g) => g === event.target.value)) onPick(event.target.value);
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter" && text.trim()) onPick(found.find((g) => g.toLowerCase() === text.trim().toLowerCase()) ?? text.trim());
        }}
      />
      <datalist id={id}>
        {found.map((g) => (
          <option key={g} value={g} />
        ))}
      </datalist>
      {data && (
        <div className="cells-ramp" title={`${data.nonzero.toLocaleString("en-US")} cells hold ${data.gene}; up to ${data.max}`}>
          <span>0</span>
          <i style={{ background: `linear-gradient(90deg, ${[0.01, 0.25, 0.5, 0.75, 1].map((f) => `rgb(${rampColor(Math.expm1(f * Math.log1p(high)), high).join(",")})`).join(", ")})` }} />
          <span>{high.toLocaleString("en-US", { maximumFractionDigits: 1 })}+</span>
        </div>
      )}
      {data && <small>{data.nonzero.toLocaleString("en-US")} cells</small>}
      {value && !data && <small>Reading {value}…</small>}
    </div>
  );
}
