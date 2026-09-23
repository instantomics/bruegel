import { useEffect, useId, useRef, useState } from "react";
import { depthLabel, shiftDepth, type DepthAxis, type DepthRange } from "./depth";
import "./depth.css";

export function DepthControl({ axis, value, onChange, label = "Depth", onHide, loading = false }: {
  axis: DepthAxis; value: DepthRange; onChange: (range: DepthRange) => void; label?: string;
  onHide?: () => void;
  loading?: boolean;
}) {
  const [rangeMode, setRangeMode] = useState(value.start !== value.end);
  useEffect(() => { if (value.start !== value.end) setRangeMode(true); }, [value.start, value.end]);
  const track = useRef<HTMLDivElement>(null);
  const drag = useRef<{ kind: "start" | "end" | "move" | "select"; anchor: number; anchorX: number; original: DepthRange } | null>(null);
  const maximum = axis.positions.length - 1;
  const percent = (index: number) => 100 * index / maximum;
  function indexAt(clientX: number) {
    const rect = track.current!.getBoundingClientRect();
    return Math.max(0, Math.min(maximum, Math.round((clientX - rect.left) / rect.width * maximum)));
  }
  function begin(event: React.PointerEvent, kind: "start" | "end" | "move" | "select") {
    if (event.button !== 0) return;
    event.preventDefault(); event.stopPropagation();
    const anchor = indexAt(event.clientX);
    drag.current = { kind, anchor, anchorX: event.clientX, original: value };
    track.current!.setPointerCapture(event.pointerId);
    if (kind === "select") onChange({ start: anchor, end: anchor });
  }
  function move(event: React.PointerEvent) {
    const action = drag.current;
    if (!action) return;
    const index = indexAt(event.clientX);
    if (action.kind === "move") onChange(shiftDepth(action.original, Math.round((event.clientX - action.anchorX) / track.current!.getBoundingClientRect().width * maximum), maximum + 1));
    else if (!rangeMode) onChange({ start: index, end: index });
    else if (action.kind === "select") onChange({ start: Math.min(action.anchor, index), end: Math.max(action.anchor, index) });
    else if (action.kind === "start") onChange({ start: Math.min(index, action.original.end), end: action.original.end });
    else onChange({ start: action.original.start, end: Math.max(index, action.original.start) });
  }
  function changeStart(text: string) {
    if (!text) return;
    const start = Math.max(0, Math.min(rangeMode ? value.end : maximum, Math.round(Number(text))));
    if (Number.isFinite(start)) onChange({ start, end: rangeMode ? value.end : start });
  }
  function changeEnd(text: string) {
    if (!text) return;
    const end = Math.max(value.start, Math.min(maximum, Math.round(Number(text))));
    if (Number.isFinite(end)) onChange({ start: value.start, end });
  }
  return <div className="depth-control" aria-label={label} onKeyDown={event => event.stopPropagation()}>
    <div className="depth-heading"><strong>{label}{loading && <DepthLoading />}</strong>
      <button type="button" aria-label={`Previous ${label.toLowerCase()}`} disabled={value.start === 0} onClick={() => onChange(shiftDepth(value, -1, maximum + 1))}>‹</button>
      <span className="depth-values">z<input aria-label={`${label} start slice`} type="number" min={0} max={rangeMode ? value.end : maximum} value={value.start} onChange={event => changeStart(event.target.value)} />
        {(rangeMode || value.start !== value.end) && <>–<input aria-label={`${label} end slice`} type="number" min={value.start} max={maximum} value={value.end} onChange={event => changeEnd(event.target.value)} /></>}
      </span>
      <button type="button" aria-label={`Next ${label.toLowerCase()}`} disabled={value.end === maximum} onClick={() => onChange(shiftDepth(value, 1, maximum + 1))}>›</button>
      <button type="button" className="depth-mode" title="Select a range; drag its band to move through the stack" aria-pressed={rangeMode} onClick={() => { setRangeMode(!rangeMode); if (rangeMode) onChange({ start: value.start, end: value.start }); }}>Range</button>
      <button type="button" onClick={() => { setRangeMode(true); onChange({ start: 0, end: maximum }); }}>All</button>
      {onHide && <button type="button" className="depth-hide" aria-label="Hide depth controls" title="Hide depth controls" onClick={onHide}>×</button>}
    </div>
    <div ref={track} className="depth-track" onPointerDown={event => begin(event, "select")} onPointerMove={move} onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }}>
      <div className="depth-rail" />
      {value.start !== value.end && <div className="depth-band" style={{ left: `${percent(value.start)}%`, width: `${percent(value.end - value.start)}%` }} onPointerDown={event => begin(event, "move")} />}
      {(maximum <= 15 ? axis.positions : [axis.positions[0], axis.positions[maximum]]).map((_, i) => {
        const index = maximum <= 15 ? i : i * maximum;
        return <span className="depth-tick" key={index} style={{ left: `${percent(index)}%` }}>{index}</span>;
      })}
      {(["start", ...(rangeMode || value.start !== value.end ? ["end"] : [])] as const).map(which => {
        const edge = which as "start" | "end";
        return <div key={edge} role="slider" tabIndex={0} aria-label={`${label} ${edge}`} aria-valuemin={edge === "start" ? 0 : value.start} aria-valuemax={edge === "end" ? maximum : rangeMode ? value.end : maximum} aria-valuenow={value[edge]} className={`depth-handle depth-handle-${edge}`} style={{ left: `${percent(value[edge])}%`, marginLeft: rangeMode && value.start === value.end ? edge === "start" ? -8 : 8 : 0 }} onPointerDown={event => begin(event, edge)} onKeyDown={event => {
          if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
          event.preventDefault(); event.stopPropagation();
          const index = event.key === "Home" ? 0 : event.key === "End" ? maximum : value[edge] + (event.key === "ArrowLeft" ? -1 : 1);
          const bounded = Math.max(0, Math.min(maximum, index));
          if (!rangeMode) onChange({ start: bounded, end: bounded });
          else onChange(edge === "start" ? { start: Math.min(bounded, value.end), end: value.end } : { start: value.start, end: Math.max(bounded, value.start) });
        }} />;
      })}
    </div>
    {axis.unit === "µm" && <small className="depth-physical">{axis.positions[value.start]}{value.start !== value.end ? `–${axis.positions[value.end]}` : ""} µm</small>}
  </div>;
}

function DepthLoading() {
  return <span className="depth-loading-dot" role="status" aria-label="Loading depth" title="Loading depth…" />;
}

export function FloatingDepthControl({ axis, value, onChange, loading }: {
  axis: DepthAxis;
  value: DepthRange;
  onChange: (range: DepthRange) => void;
  loading: boolean;
}) {
  const [open, setOpen] = useState(() => {
    try { return localStorage.getItem("bruegel.ui.depth-visible.v1") === "true"; }
    catch { return false; }
  });
  const panelId = useId();
  const panelRef = useRef<HTMLDivElement>(null);
  const toggleRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    try { localStorage.setItem("bruegel.ui.depth-visible.v1", String(open)); } catch { /* Optional preference. */ }
    if (open) panelRef.current?.querySelector<HTMLElement>('[role="slider"]')?.focus({ preventScroll: true });
  }, [open]);

  function hide() {
    setOpen(false);
    requestAnimationFrame(() => toggleRef.current?.focus({ preventScroll: true }));
  }

  return <div className="floating-depth" onPointerDown={event => event.stopPropagation()} onDoubleClick={event => event.stopPropagation()} onKeyDownCapture={event => {
    if (open && event.key === "Escape") { event.preventDefault(); event.stopPropagation(); hide(); }
  }}>
    <button ref={toggleRef} hidden={open} type="button" className="depth-toggle" aria-label="Show depth controls" aria-expanded={open} aria-controls={panelId} onClick={() => setOpen(true)}>
      <svg viewBox="0 0 20 20" aria-hidden="true"><path d="m3 6 7-3 7 3-7 3zM3 10l7 3 7-3M3 14l7 3 7-3" /></svg>
      <strong>Depth</strong><span>{depthLabel(value)}</span>{loading && <DepthLoading />}
    </button>
    <div ref={panelRef} id={panelId} hidden={!open} className="floating-depth-panel" role="region" aria-label="Depth controls">
      <DepthControl axis={axis} value={value} onChange={onChange} onHide={hide} loading={loading} />
    </div>
  </div>;
}

export function LayerDepthControl({ axis, shared, override, onChange, label }: {
  axis: DepthAxis; shared: DepthRange; override?: DepthRange; onChange: (range: DepthRange | undefined) => void; label: string;
}) {
  return <details className="layer-depth">
    <summary title={`Depth for ${label}`}>{depthLabel(override ?? shared)} · {override ? "Pinned" : "Linked"}</summary>
    <div className="layer-depth-popover"><DepthControl axis={axis} value={override ?? shared} onChange={onChange} label={`${label} depth`} />
      {override && <button type="button" onClick={() => onChange(undefined)}>Use shared depth</button>}
    </div>
  </details>;
}
