// A gene's display range: two handles on one track with the gene's histogram behind it
// (square-root heights, so the few high bins show next to the many low ones), the band
// between the handles dragged as a whole, and both ends typed. As the microscope viewer of
// ALN shows a channel's range.
import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";

export interface Histogram {
  max: number;
  counts: number[];
  nonzero: number;
}

const H = 34;

/** Fetched once per gene and kept: the values do not change while the page is open. */
const histograms = new Map<string, Promise<Histogram>>();

export function useHistogram(url: string | null): Histogram | null {
  const [histogram, setHistogram] = useState<Histogram | null>(null);
  useEffect(() => {
    if (!url) return;
    let active = true;
    let request = histograms.get(url);
    if (!request) {
      request = fetch(url, { headers: { Accept: "application/json" } }).then((response) => {
        if (!response.ok) throw new Error(`histogram ${response.status}`);
        return response.json() as Promise<Histogram>;
      });
      histograms.set(url, request);
      request.catch(() => histograms.delete(url));
    }
    request.then((value) => active && setHistogram(value)).catch(() => undefined);
    return () => {
      active = false;
    };
  }, [url]);
  return histogram;
}

function decimals(end: number): number {
  return end >= 100 ? 0 : end >= 10 ? 1 : 2;
}

export function ExpressionRange({
  value,
  histogram,
  color,
  onChange
}: {
  value: [number, number];
  histogram: Histogram | null;
  color: string;
  onChange: (value: [number, number]) => void;
}) {
  const track = useRef<HTMLDivElement>(null);
  const drag = useRef<{ what: "lo" | "hi" | "band"; x0: number; v0: [number, number] } | null>(null);
  const [lo, hi] = value;
  const end = Math.max(histogram?.max ?? hi, hi, 1e-6); // a typed value past the end widens the track
  const digits = decimals(end);
  const round = (v: number) => Number(v.toFixed(digits));
  const minGap = end / 200;
  const pos = (v: number) => `${(100 * Math.min(Math.max(v, 0), end)) / end}%`;
  const counts = histogram?.counts ?? [];
  const peak = Math.sqrt(Math.max(1, ...counts));

  const valueAt = (clientX: number) => {
    const r = track.current!.getBoundingClientRect();
    return round((Math.min(Math.max(clientX - r.left, 0), r.width) / r.width) * end);
  };
  const down = (event: ReactPointerEvent) => {
    const v = valueAt(event.clientX);
    const r = track.current!.getBoundingClientRect();
    const px = (x: number) => (x / end) * r.width;
    const dLo = Math.abs(px(v) - px(lo));
    const dHi = Math.abs(px(v) - px(hi));
    const what = Math.min(dLo, dHi) <= 8 ? (dLo <= dHi ? "lo" : "hi") : v > lo && v < hi ? "band" : dLo < dHi ? "lo" : "hi";
    drag.current = { what, x0: event.clientX, v0: value };
    (event.target as Element).setPointerCapture(event.pointerId);
    if (what !== "band") move(event);
  };
  const move = (event: ReactPointerEvent) => {
    const d = drag.current;
    if (!d) return;
    if (d.what === "band") {
      const r = track.current!.getBoundingClientRect();
      let shift = ((event.clientX - d.x0) / r.width) * end;
      shift = Math.max(-d.v0[0], Math.min(end - d.v0[1], shift));
      onChange([round(d.v0[0] + shift), round(d.v0[1] + shift)]);
    } else {
      const v = valueAt(event.clientX);
      if (d.what === "lo") onChange([Math.min(v, round(hi - minGap)), hi]);
      else onChange([lo, Math.max(v, round(lo + minGap))]);
    }
  };
  const up = () => {
    drag.current = null;
  };

  return (
    <div className="expression-range-slider">
      <div
        ref={track}
        className="expression-range-track"
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={up}
        style={{ height: H }}
        title={histogram ? `${histogram.nonzero.toLocaleString()} bins where it was counted` : undefined}
      >
        <svg width="100%" height={H} viewBox={`0 0 ${Math.max(1, counts.length)} ${H}`} preserveAspectRatio="none">
          {counts.map((n, i) => {
            const h = (Math.sqrt(n) / peak) * (H - 2);
            return <rect key={i} x={i} y={H - h} width={1} height={h} />;
          })}
        </svg>
        {/* the band shown, the gene's colour ramping up across it, as on the map */}
        <div
          className="expression-range-band"
          style={{
            left: pos(lo),
            width: `calc(${pos(hi)} - ${pos(lo)})`,
            background: `linear-gradient(to right, transparent, ${color})`
          }}
        />
        {([lo, hi] as const).map((v, i) => (
          <div key={i} className="expression-range-handle" style={{ left: pos(v) }} />
        ))}
      </div>
      <div className="expression-range-numbers">
        <NumberBox value={lo} label="faint from" onCommit={(v) => onChange([Math.min(v, round(hi - minGap)), hi])} />
        <NumberBox value={hi} label="full at" onCommit={(v) => onChange([lo, Math.max(v, round(lo + minGap))])} />
      </div>
    </div>
  );
}

function NumberBox({ value, label, onCommit }: { value: number; label: string; onCommit: (v: number) => void }) {
  const [text, setText] = useState<string | null>(null);
  const commit = () => {
    if (text !== null && text.trim() !== "" && Number.isFinite(Number(text))) onCommit(Math.max(0, Number(text)));
    setText(null);
  };
  return (
    <label>
      <span>{label}</span>
      <input
        className="pt-input"
        value={text ?? String(value)}
        onChange={(event) => setText(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => event.key === "Enter" && commit()}
        inputMode="decimal"
      />
    </label>
  );
}
