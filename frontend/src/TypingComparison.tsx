import { useEffect, useRef, useState } from "react";
import type { FeatureCollection } from "geojson";
import { comparisonFill, comparisonPatterns } from "./comparisonAppearance";
import type { ComparisonFeatureStyle, ComparisonStatus, ComparisonView, TypeAreaComparisonResult, SelectedAnnotation, TypingComparisonResult, TypingComparisonRow, VectorGroupSpec } from "./types";

export const comparisonLabels: Record<ComparisonStatus, string> = {
  agreement: "Type agrees", disagreement: "Type differs", untyped: "No comparable type",
  unmatched_reference: "Manual cell unmatched", unmatched_prediction: "Prediction unmatched"
};

function PatternSwatch({ status, color = "#64748b", referenceColor = color }: { status: ComparisonStatus; color?: string; referenceColor?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const context = ref.current?.getContext("2d");
    if (!context) return;
    context.clearRect(0, 0, 32, 22);
    context.fillStyle = comparisonFill(status, color, referenceColor);
    context.fillRect(0, 0, 32, 22);
  }, [status, color, referenceColor]);
  return <canvas ref={ref} width={32} height={22} aria-label={comparisonPatterns[status].label} style={{borderStyle:status === "unmatched_prediction" ? "dashed" : "solid"}} />;
}

export function TypingComparison({ result, group, referenceGroup, styles, selection, filter, view, areaResult, areaOverlay, onFilter, onSelect, pending, error }: {
  result: TypingComparisonResult | null;
  group: VectorGroupSpec | undefined;
  referenceGroup: VectorGroupSpec | undefined;
  styles: Record<string, Record<string, ComparisonFeatureStyle>> | undefined;
  selection: SelectedAnnotation | null;
  filter: ComparisonStatus | "all";
  view: ComparisonView;
  areaResult: TypeAreaComparisonResult | null;
  areaOverlay: FeatureCollection | undefined;
  onFilter: (value: ComparisonStatus | "all") => void;
  onSelect: (row: TypingComparisonRow) => void;
  pending: boolean;
  error: string | null;
}) {
  const [search, setSearch] = useState("");
  if (view === "type_agreement") return <TypeAreaComparison result={areaResult} overlay={areaOverlay} pending={pending} error={error} />;
  const matches = view === "cell_matches";
  const predictions = view === "predicted_types";
  const selected = result?.rows.find((row) => selection && (
    selection.groupId === result.reference_group_id && row.reference_id === selection.id ||
    selection.groupId === result.prediction_group_id && row.prediction_id === selection.id
  ));
  const rows = result?.rows.filter((row) => (matches ? filter === "all" || row.status === filter : predictions ? Boolean(row.prediction_id) : Boolean(row.reference_id)) &&
    [row.reference_id, row.prediction_id, row.predicted_type, ...row.reference_types].join(" ").toLowerCase().includes(search.toLowerCase())) ?? [];
  const types = new Map<string, string>();
  for (const row of result?.rows ?? []) {
    const manualColor = styles?.[result!.reference_group_id]?.[row.reference_id ?? ""]?.color;
    const predictedColor = styles?.[result!.prediction_group_id]?.[row.prediction_id ?? ""]?.color;
    if (manualColor) types.set(row.reference_types.length === 1 ? row.reference_types[0] : "Ambiguous / unspecified manual type", manualColor);
    const alias = Object.entries(group?.comparison?.type_mapping ?? {}).find(([, labels]) => labels.length === 1 && labels[0] === row.predicted_type)?.[0] ?? row.predicted_type;
    if (predictedColor && alias) types.set(alias, predictedColor);
  }
  return <section className="typing-comparison" aria-label="Typing comparison">
    <h3>{matches ? "Candidate vs manual" : predictions ? "Predicted cell types" : "Manual cell types"}</h3>
    {matches ? <>
      <p><strong>Color means cell type; fill pattern means match status.</strong> Manual outlines are solid; predictions are dashed. Each layer keeps its own typing color.</p>
      <p>Matched = one-to-one geometric IoU ≥ 0.5. Solid fill means the top type agrees, not perfect boundaries or 100% confidence.</p>
    </> : <>
      <p>{predictions ? "Every predicted polygon is filled by its highest-probability cell type, including unmatched predictions. Color opacity is not confidence." : "Manual cells are filled by their annotated type. Ambiguous or unspecified manual types are gray."}</p>
      <p>Switch <strong>Show</strong> between predicted and manual types to compare the same spatial regions. Neither type view requires a matching cell boundary.</p>
    </>}
    <details className="comparison-meaning"><summary>What is compared?</summary><p>All current saved manual cells, including ambiguous types, rather than only the benchmark-eligible subset. This is a visual comparison, not the benchmark score. Unmatched predictions are not false positives in partially annotated fields.</p></details>
    {!group && <p>No imported typed candidate layers yet.</p>}
    {pending && <p role="status">Computing cell matches…</p>}
    {error && <p role="alert">{error}</p>}
    {result && <>
      <strong>{matches ? `${result.matched_count} matched · ${result.reference_count} manual · ${result.prediction_count} predicted`
        : predictions ? `${result.prediction_count} predicted polygons` : `${result.reference_count} manual cells`}</strong>
      {matches && <div className="comparison-legend">
        <button aria-pressed={filter === "all"} onClick={() => onFilter("all")}>All cells</button>
        {Object.entries(comparisonLabels).map(([key, label]) => <button key={key} title={comparisonPatterns[key as ComparisonStatus].meaning} aria-pressed={filter === key} onClick={() => onFilter(key as ComparisonStatus)}>
          <PatternSwatch status={key as ComparisonStatus} /><span><strong>{label} · {result.counts[key as ComparisonStatus] ?? 0}</strong><small>{comparisonPatterns[key as ComparisonStatus].label}</small></span>
        </button>)}
      </div>}
      {referenceGroup && <details className="comparison-type-legend" open><summary>Cell-type colors</summary><div>
        {[...types].sort(([a], [b]) => a.localeCompare(b)).map(([label, color]) => <span key={label}><i style={{backgroundColor:color}} />{label}</span>)}
      </div></details>}
      {selected ? <div className="comparison-detail">
        <h4>{matches ? comparisonLabels[selected.status] : predictions ? selected.predicted_type ?? "Unspecified type" : selected.reference_types.join(" / ") || "Unspecified type"}</h4>
        <dl>
          {view !== "predicted_types" && <><dt>Manual cell</dt><dd>{selected.reference_id ?? "—"}</dd>
            <dt>Manual typing</dt><dd>{selected.reference_types.join(" / ") || "Unspecified"}</dd>
            <dt>Accepted reference labels</dt><dd>{selected.accepted_types.join(" / ") || "—"}</dd></>}
          {view !== "manual_types" && <><dt>Predicted cell</dt><dd>{selected.prediction_id ?? "—"}</dd>
            <dt>Predicted top type</dt><dd>{selected.predicted_type ?? "—"}</dd></>}
          {matches && <><dt>IoU</dt><dd>{selected.iou?.toFixed(3) ?? "Unmatched"}</dd>
            <dt>Probability of accepted types</dt><dd>{selected.accepted_probability === null ? "—" : `${(100 * selected.accepted_probability).toFixed(1)}%`}</dd></>}
        </dl>
        {view !== "manual_types" && <><h4>Submitted type probabilities</h4>
        {Object.entries(selected.probabilities).sort((a, b) => b[1] - a[1]).map(([label, probability]) => <div className="probability-row" key={label}>
          <span>{label}</span><meter min={0} max={1} value={probability} aria-label={`${label} probability`} /><span>{(100 * probability).toFixed(1)}%</span>
        </div>)}</>}
      </div> : <p>{matches ? "Click a polygon or a row to inspect its match and full type distribution." : predictions ? "Click any predicted polygon or row to inspect its full submitted type distribution." : "Click a manual polygon or row to inspect its annotated types."}</p>}
      <input aria-label="Search comparison cells" placeholder="Search cell or type…" value={search} onChange={(event) => setSearch(event.target.value)} />
      <div className="comparison-cells">
        {rows.map((row) => <button key={`${row.reference_id}:${row.prediction_id}`} onClick={() => onSelect(row)} className={row === selected ? "selected" : ""}>
          {matches ? <><span>{comparisonLabels[row.status]} · {comparisonPatterns[row.status].label}</span>
            <strong>{row.reference_types.join(" / ") || "—"} → {row.predicted_type ?? "—"}</strong></>
            : <strong>{predictions ? row.predicted_type ?? "Unspecified" : row.reference_types.join(" / ") || "Unspecified"}</strong>}
          <small>{predictions ? row.prediction_id : view === "manual_types" ? row.reference_id : row.prediction_id ?? row.reference_id}{!matches || row.iou === null ? "" : ` · IoU ${row.iou.toFixed(3)}`}</small>
        </button>)}
      </div>
    </>}
    {group?.comparison && <details><summary>Candidate provenance</summary><dl>
      {Object.entries(group.comparison.provenance).filter(([, value]) => value !== null).map(([key, value]) => <div key={key}><dt>{key.replaceAll("_", " ")}</dt><dd>{String(value)}</dd></div>)}
    </dl></details>}
  </section>;
}

const areaLabels: Record<ComparisonStatus, string> = {
  agreement:"Types agree", disagreement:"Types disagree", untyped:"Unspecified or conflicting typing",
  unmatched_reference:"Manual area without prediction", unmatched_prediction:"Prediction outside manual annotations"
};

function TypeAreaComparison({result, overlay, pending, error}: {
  result:TypeAreaComparisonResult | null; overlay:FeatureCollection | undefined; pending:boolean; error:string | null;
}) {
  const colors=new Map<string,string>();
  for(const feature of overlay?.features ?? []) {
    const props=feature.properties;
    if(props?.cell_type) colors.set(String(props.type_label),String(props.color));
    if(props?.status === "disagreement") colors.set(String(props.reference_type_label),String(props.reference_color));
  }
  const example = overlay?.features.find(feature=>feature.properties?.status === "disagreement")?.properties;
  return <section className="typing-comparison" aria-label="Area-wise type agreement">
    <h3>Type agreement by area</h3>
    <p><strong>Solid regions have agreeing types. Shaded regions disagree or cannot be compared.</strong> Internal cell boundaries are ignored.</p>
    <p><strong>↗ / stripes = predicted type. ↘ \ stripes = manual type.</strong> On disagreements, both stripe colors use the cell-type legend. Gray manual stripes mean multiple accepted types, not a single known type.</p>
    <p>Uses each prediction's top type and the manual annotation's accepted types. No cell matching or IoU threshold is required.</p>
    {pending && <p role="status">Comparing typed regions…</p>}
    {error && <p role="alert">{error}</p>}
    {result && <>
      <div className="comparison-legend">
        {(Object.keys(areaLabels) as ComparisonStatus[]).map(status=><div key={status} style={{display:"flex",gap:8,padding:8}}>
          <PatternSwatch status={status} color={status === "disagreement" ? String(example?.color ?? "#64748b") : undefined}
            referenceColor={status === "disagreement" ? String(example?.reference_color ?? "#858b92") : undefined}/><span><strong>{areaLabels[status]}</strong><br/>
            {result.total_area ? (100*result.areas[status]/result.total_area).toFixed(1) : "0.0"}% of displayed area</span>
        </div>)}
      </div>
      {example && <p>Hatch example above: <span style={{color:String(example.color)}}>↗ {String(example.type_label)} predicted</span>; <span style={{color:String(example.reference_color)}}>↘ {String(example.reference_type_label)} manual</span>.</p>}
      <details className="comparison-type-legend" open><summary>Cell-type colors</summary><div>
        {[...colors].sort(([a],[b])=>a.localeCompare(b)).map(([label,color])=><span key={label}><i style={{backgroundColor:color}}/>{label}</span>)}
      </div></details>
      <p>Displayed area is the union of manual and predicted regions. Outside manual annotations means unannotated, not necessarily incorrect. Conflicting overlapping annotations are shaded as uncertain.</p>
      <p>This top-type area comparison is not the benchmark's probability-weighted score. Switch to Predicted types to inspect individual probabilities.</p>
    </>}
  </section>;
}
