// A fluorescence image's channels under its layer: each switched on and off, in its colour, its
// range set on the histogram of the whole slide, as ALN's microscope viewer shows a channel.
// The shown channels are added up on black (the server draws them).
import { useState } from "react";
import { ExpressionRange, useHistogram } from "./ExpressionRange";
import type { RasterChannelState, RasterChannelsState, RasterLayerSpec } from "./types";

function shortNumber(value: number): string {
  if (!Number.isFinite(value)) return "?";
  const a = Math.abs(value);
  return a >= 1000 ? `${Math.round(value / 100) / 10}k` : a >= 10 ? String(Math.round(value)) : String(Math.round(value * 100) / 100);
}

function ChannelRow({
  channel,
  histogramUrl,
  onChange,
  onReset
}: {
  channel: RasterChannelState;
  histogramUrl: string | null;
  onChange: (change: Partial<RasterChannelState>) => void;
  onReset: () => void;
}) {
  const [open, setOpen] = useState(false);
  const histogram = useHistogram(open ? histogramUrl : null);
  const lo = Number(channel.vmin);
  const hi = Number(channel.vmax);
  const valid = Number.isFinite(lo) && Number.isFinite(hi) && hi > lo;
  return (
    <div className={open ? "expression-gene-item raster-channel open" : "expression-gene-item raster-channel"}>
      <div className="expression-gene">
        <input
          type="checkbox"
          checked={channel.visible}
          aria-label={`Show ${channel.name}`}
          title={channel.visible ? `Hide ${channel.name}` : `Show ${channel.name}`}
          onChange={(event) => onChange({ visible: event.target.checked })}
        />
        <input
          type="color"
          value={channel.color}
          aria-label={`Colour of ${channel.name}`}
          onChange={(event) => onChange({ color: event.target.value })}
        />
        <strong title={`Channel ${channel.index + 1}`}>{channel.name}</strong>
        <button
          type="button"
          className="expression-gene-range"
          aria-expanded={open}
          title={open ? "Hide the range" : "Set the range (black from, full colour at)"}
          onClick={() => setOpen((value) => !value)}
        >
          <span className={valid ? undefined : "invalid"}>{valid ? `${shortNumber(lo)} – ${shortNumber(hi)}` : "range?"}</span>
        </button>
      </div>
      {open && (
        <>
          <ExpressionRange
            value={valid ? [lo, hi] : [0, 1]}
            histogram={histogram}
            color={channel.color}
            onChange={([low, high]) => onChange({ vmin: String(low), vmax: String(high) })}
          />
          <button type="button" className="raster-channel-reset" onClick={onReset}>
            Range of the whole slide
          </button>
        </>
      )}
    </div>
  );
}

export function RasterChannels({
  raster,
  state,
  onChange
}: {
  raster: RasterLayerSpec;
  state: RasterChannelsState | undefined;
  onChange: (state: RasterChannelsState) => void;
}) {
  if (!state || state.channels.length === 0) return null;
  const update = (index: number, change: Partial<RasterChannelState>) =>
    onChange({ ...state, channels: state.channels.map((c) => (c.index === index ? { ...c, ...change } : c)) });
  return (
    <div className="raster-channels" aria-label={`Channels of ${raster.label}`}>
      {state.channels.map((channel) => {
        const configured = raster.channel_display?.find((c) => c.index === channel.index);
        return (
          <ChannelRow
            key={channel.index}
            channel={channel}
            histogramUrl={raster.channel_histogram_url ? raster.channel_histogram_url.replace("{channel}", String(channel.index)) : null}
            onChange={(change) => update(channel.index, change)}
            onReset={() => configured && update(channel.index, { vmin: String(configured.vmin), vmax: String(configured.vmax) })}
          />
        );
      })}
    </div>
  );
}

/** The tile's address with the channels shown, each <index>:<rrggbb>:<low>:<high>; undefined
 * when none can be drawn. */
export function rasterChannelQuery(state: RasterChannelsState | undefined): string | undefined {
  const shown = (state?.channels ?? []).filter((c) => {
    const lo = Number(c.vmin);
    const hi = Number(c.vmax);
    return c.visible && c.vmin.trim() !== "" && c.vmax.trim() !== "" && Number.isFinite(lo) && Number.isFinite(hi) && hi > lo;
  });
  if (shown.length === 0) return undefined;
  return shown.map((c) => `channel=${encodeURIComponent(`${c.index}:${c.color.replace("#", "")}:${c.vmin}:${c.vmax}`)}`).join("&");
}
