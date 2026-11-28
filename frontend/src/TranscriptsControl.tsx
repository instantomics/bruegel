// A puncta layer in the layers panel: the genes shown (each its colour and dot size, on or
// off), all transcripts at once in one colour, the planes, and, zoomed out, how many of each
// gene the view shows of how many it holds.
import { useState } from "react";
import { GeneCombobox } from "./geneInput";
import { LayerControl } from "./layerControls";
import type { PunctaStatus } from "./PunctaLayer";
import type { TranscriptCertainty, TranscriptLayerSpec, TranscriptViewState } from "./types";

/** Colours of genes added, in turn: distinct on a dark slide. */
export const PUNCTA_COLORS = ["#ffd23d", "#00e5ff", "#ff4b3d", "#3ddc5f", "#e040fb", "#ff8a3d", "#ffffff", "#7c9cff", "#b4ff3d", "#ff7fbf", "#3dffd2", "#c8a2ff"];
export const MAX_PUNCTA_GENES = 24;

function count(n: number): string {
  return n.toLocaleString("en-US");
}

function percent(share: number): string {
  const p = share * 100;
  return `${p < 1 ? Number(p.toPrecision(2)) : p < 10 ? p.toFixed(1).replace(/\.0$/, "") : Math.round(p)}%`;
}

/** A certainty as chosen: how many are likely misidentified and how many it keeps. */
function certaintyLabel(c: TranscriptCertainty): string {
  if (c.score === null) return c.misidentified !== null ? `All · ≈ ${percent(c.misidentified)} misidentified` : "All";
  const kept = `${percent(c.kept)} kept`;
  return c.misidentified !== null ? `≈ ${percent(c.misidentified)} misidentified · ${kept}` : `Score ≥ ${c.score} · ${kept}`;
}

export function TranscriptsControl({
  spec,
  setting,
  viewState,
  status,
  onLayerChange,
  onViewStateChange
}: {
  spec: TranscriptLayerSpec;
  setting?: { visible: boolean; opacity: number };
  viewState: TranscriptViewState;
  status?: PunctaStatus;
  onLayerChange: (change: Partial<{ visible: boolean; opacity: number }>) => void;
  onViewStateChange: (state: TranscriptViewState) => void;
}) {
  const [open, setOpen] = useState<number | null>(null);
  const genes = viewState.genes;
  const sampled = (status?.level ?? 0) > 0;
  const update = (index: number, change: Partial<TranscriptViewState["genes"][number]>) =>
    onViewStateChange({ ...viewState, genes: genes.map((g) => (g.gene.index === index ? { ...g, ...change } : g)) });
  const planes = spec.planes ?? [];
  const certainty = spec.certainty ?? [];
  const chosen = Math.max(0, certainty.findIndex((c) => c.score === (viewState.score_min ?? null)));
  return (
    <div className="transcripts-control">
      <LayerControl
        label={spec.label}
        detail={spec.available ? `${count(spec.transcripts)} transcripts · ${count(spec.genes_count)} genes` : "Unavailable"}
        color="#9fd3ff"
        disabled={!spec.available}
        setting={setting}
        onChange={onLayerChange}
      />
      {spec.available && (
        <div className="transcripts-body">
          <GeneCombobox
            searchUrl={spec.search_url}
            label={`Add a gene to ${spec.label}`}
            placeholder="Add a gene…"
            taken={genes.map((g) => g.gene.index)}
            disabled={genes.length >= MAX_PUNCTA_GENES}
            onPick={(feature) => {
              if (genes.some((g) => g.gene.index === feature.feature_index)) return;
              const used = new Set(genes.map((g) => g.color));
              const color = PUNCTA_COLORS.find((c) => !used.has(c)) ?? PUNCTA_COLORS[genes.length % PUNCTA_COLORS.length];
              onViewStateChange({
                ...viewState,
                genes: [{ gene: { index: feature.feature_index, name: feature.feature_symbol ?? feature.feature_id, total: feature.nonzero_count }, color, size: 3 }, ...genes]
              });
            }}
          />
          {genes.map((g) => {
            const shown = status?.genes[g.gene.index];
            return (
              <div key={g.gene.index} className={open === g.gene.index ? "expression-gene-item puncta-gene open" : "expression-gene-item puncta-gene"}>
                <div className="expression-gene">
                  <input type="checkbox" checked={!g.hidden} aria-label={`Show ${g.gene.name}`} onChange={(event) => update(g.gene.index, { hidden: !event.target.checked })} />
                  <input type="color" value={g.color} aria-label={`Colour of ${g.gene.name}`} onChange={(event) => update(g.gene.index, { color: event.target.value })} />
                  <strong title={`${count(g.gene.total)} transcripts in the section`}>{g.gene.name}</strong>
                  <button type="button" className="expression-gene-range" aria-expanded={open === g.gene.index} title="The dots' size" onClick={() => setOpen(open === g.gene.index ? null : g.gene.index)}>
                    <span>{shown && shown[0] < shown[1] ? `${count(shown[0])} of ${count(shown[1])}` : count(shown ? shown[1] : g.gene.total)}</span>
                  </button>
                  <button type="button" className="expression-gene-remove" aria-label={`Remove ${g.gene.name}`} title={`Remove ${g.gene.name}`} onClick={() => onViewStateChange({ ...viewState, genes: genes.filter((x) => x.gene.index !== g.gene.index) })}>
                    ×
                  </button>
                </div>
                {open === g.gene.index && (
                  <label className="expression-gene-size-control" title="The dots' size, in screen pixels">
                    <span>Size</span>
                    <input type="range" min={1} max={12} step={0.5} value={g.size} aria-label={`Size of ${g.gene.name}`} onChange={(event) => update(g.gene.index, { size: Number(event.target.value) })} />
                    <output>{g.size} px</output>
                  </label>
                )}
              </div>
            );
          })}
          <label className="puncta-all">
            <input type="checkbox" checked={viewState.all.enabled} onChange={(event) => onViewStateChange({ ...viewState, all: { ...viewState.all, enabled: event.target.checked } })} />
            <input type="color" value={viewState.all.color} aria-label="Colour of all transcripts" onChange={(event) => onViewStateChange({ ...viewState, all: { ...viewState.all, color: event.target.value } })} />
            <span>All transcripts</span>
            {viewState.all.enabled && status && status.all[1] > 0 && (
              <small>{status.all[0] < status.all[1] ? `${count(status.all[0])} of ${count(status.all[1])}` : count(status.all[1])}</small>
            )}
          </label>
          {planes.length > 1 && (
            <label className="puncta-planes">
              <span>Planes</span>
              <select
                value={viewState.planes ? `${viewState.planes[0]}` : "all"}
                onChange={(event) => {
                  const value = event.target.value;
                  onViewStateChange({ ...viewState, planes: value === "all" ? null : [Number(value), viewState.planes ? Math.max(Number(value), viewState.planes[1]) : Number(value)] });
                }}
              >
                <option value="all">all</option>
                {planes.map((p) => (
                  <option key={p} value={p}>
                    from {p}
                  </option>
                ))}
              </select>
              {viewState.planes && (
                <select value={viewState.planes[1]} onChange={(event) => onViewStateChange({ ...viewState, planes: [viewState.planes![0], Number(event.target.value)] })}>
                  {planes
                    .filter((p) => p >= viewState.planes![0])
                    .map((p) => (
                      <option key={p} value={p}>
                        to {p}
                      </option>
                    ))}
                </select>
              )}
            </label>
          )}
          {certainty.length > 1 && (
            <div className="puncta-certainty" title="Only transcripts the decoder is surer of; misidentified as estimated from the blank barcodes">
              <label>
                <span>Certainty</span>
                <input
                  type="range"
                  min={0}
                  max={certainty.length - 1}
                  step={1}
                  list={`certainty-${spec.layer_id}`}
                  value={chosen}
                  aria-valuetext={certaintyLabel(certainty[chosen])}
                  onChange={(event) => onViewStateChange({ ...viewState, score_min: certainty[Number(event.target.value)]?.score ?? null })}
                />
              </label>
              <datalist id={`certainty-${spec.layer_id}`}>
                {certainty.map((c, i) => (
                  <option key={c.score ?? "all"} value={i} />
                ))}
              </datalist>
              <small title={certainty[chosen].score !== null ? `score ≥ ${certainty[chosen].score}` : undefined}>{certaintyLabel(certainty[chosen])}</small>
            </div>
          )}
          {sampled && (genes.length > 0 || viewState.all.enabled) && (
            <p className="puncta-note">Zoomed out: a sample, the same share of a gene everywhere. Zoom in for every transcript.</p>
          )}
          {status?.loading && <p className="puncta-note">Loading transcripts…</p>}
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
