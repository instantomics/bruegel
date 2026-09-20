import { useState } from "react";
import type { ComparisonStatus, SelectedAnnotation, TypingComparisonResult, TypingComparisonRow, VectorGroupSpec } from "./types";

export const comparisonColors: Record<ComparisonStatus, string> = {
  agreement: "#39b88a", disagreement: "#ef715e", untyped: "#c5a0e6",
  unmatched_reference: "#f6c85f", unmatched_prediction: "#73a9e8"
};
export const comparisonLabels: Record<ComparisonStatus, string> = {
  agreement: "Type agrees", disagreement: "Type differs", untyped: "No comparable type",
  unmatched_reference: "Manual cell unmatched", unmatched_prediction: "Prediction unmatched"
};

export function TypingComparison({ result, group, selection, filter, onFilter, onSelect, pending, error }: {
  result: TypingComparisonResult | null;
  group: VectorGroupSpec | undefined;
  selection: SelectedAnnotation | null;
  filter: ComparisonStatus | "all";
  onFilter: (value: ComparisonStatus | "all") => void;
  onSelect: (row: TypingComparisonRow) => void;
  pending: boolean;
  error: string | null;
}) {
  const [search, setSearch] = useState("");
  const selected = result?.rows.find((row) => selection && (
    selection.groupId === result.reference_group_id && row.reference_id === selection.id ||
    selection.groupId === result.prediction_group_id && row.prediction_id === selection.id
  ));
  const rows = result?.rows.filter((row) => (filter === "all" || row.status === filter) &&
    [row.reference_id, row.prediction_id, row.predicted_type, ...row.reference_types].join(" ").toLowerCase().includes(search.toLowerCase())) ?? [];
  return <section className="typing-comparison" aria-label="Typing comparison">
    <h3>Candidate vs manual</h3>
    <p>One-to-one maximum-IoU matching, retained at IoU ≥ 0.5. Manual outlines are solid; predictions are dashed.</p>
    <details className="comparison-meaning"><summary>What is compared?</summary><p>All current saved manual cells, including ambiguous types, rather than only the benchmark-eligible subset. This is a visual comparison, not the benchmark score. Unmatched predictions are not false positives in partially annotated fields.</p></details>
    {!group && <p>No imported typed candidate layers yet.</p>}
    {pending && <p role="status">Computing cell matches…</p>}
    {error && <p role="alert">{error}</p>}
    {result && <>
      <strong>{result.matched_count} matched · {result.reference_count} manual · {result.prediction_count} predicted</strong>
      <div className="comparison-legend">
        <button aria-pressed={filter === "all"} onClick={() => onFilter("all")}>All cells</button>
        {Object.entries(comparisonLabels).map(([key, label]) => <button key={key} aria-pressed={filter === key} onClick={() => onFilter(key as ComparisonStatus)}>
          <span style={{ background: comparisonColors[key as ComparisonStatus] }} />{label} · {result.counts[key as ComparisonStatus] ?? 0}
        </button>)}
      </div>
      {selected ? <div className="comparison-detail">
        <h4>{comparisonLabels[selected.status]}</h4>
        <dl>
          <dt>Manual cell</dt><dd>{selected.reference_id ?? "—"}</dd>
          <dt>Manual typing</dt><dd>{selected.reference_types.join(" / ") || "Unspecified"}</dd>
          <dt>Accepted reference labels</dt><dd>{selected.accepted_types.join(" / ") || "—"}</dd>
          <dt>Predicted cell</dt><dd>{selected.prediction_id ?? "—"}</dd>
          <dt>Predicted top type</dt><dd>{selected.predicted_type ?? "—"}</dd>
          <dt>IoU</dt><dd>{selected.iou?.toFixed(3) ?? "Unmatched"}</dd>
          <dt>Probability of accepted types</dt><dd>{selected.accepted_probability === null ? "—" : `${(100 * selected.accepted_probability).toFixed(1)}%`}</dd>
        </dl>
        <h4>Submitted type probabilities</h4>
        {Object.entries(selected.probabilities).sort((a, b) => b[1] - a[1]).map(([label, probability]) => <div className="probability-row" key={label}>
          <span>{label}</span><meter min={0} max={1} value={probability} aria-label={`${label} probability`} /><span>{(100 * probability).toFixed(1)}%</span>
        </div>)}
      </div> : <p>Click a polygon or a row to inspect its match and full type distribution.</p>}
      <input aria-label="Search comparison cells" placeholder="Search cell or type…" value={search} onChange={(event) => setSearch(event.target.value)} />
      <div className="comparison-cells">
        {rows.map((row) => <button key={`${row.reference_id}:${row.prediction_id}`} onClick={() => onSelect(row)} className={row === selected ? "selected" : ""}>
          <span style={{ color: comparisonColors[row.status] }}>{comparisonLabels[row.status]}</span>
          <strong>{row.reference_types.join(" / ") || "—"} → {row.predicted_type ?? "—"}</strong>
          <small>{row.prediction_id ?? row.reference_id}{row.iou === null ? "" : ` · IoU ${row.iou.toFixed(3)}`}</small>
        </button>)}
      </div>
    </>}
    {group?.comparison && <details><summary>Candidate provenance</summary><dl>
      {Object.entries(group.comparison.provenance).filter(([, value]) => value !== null).map(([key, value]) => <div key={key}><dt>{key.replaceAll("_", " ")}</dt><dd>{String(value)}</dd></div>)}
    </dl></details>}
  </section>;
}
