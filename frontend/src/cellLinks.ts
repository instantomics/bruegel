// What links a segmentation's cells on the map and in an embedding (a UMAP) beside it: the
// cells' centres and an embedding's positions, by the cell's number; a grid to find the cell
// nearest a point and the cells inside a drawn outline; and one colouring of the cells, so the
// map and the embedding show a cell alike.
import type { CellGeneData, CellPoints, CellTypesData } from "./types";

function header(buffer: ArrayBuffer): { head: Record<string, unknown>; at: number } {
  const length = new DataView(buffer).getUint32(0, true);
  return { head: JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length))), at: 4 + length };
}

/** An embedding's or the centres' response (cell_index.CellEmbedding / centres_bytes). */
export function readCellPoints(buffer: ArrayBuffer): CellPoints {
  const { head, at } = header(buffer);
  const n = Number(head.cells);
  const x = new Float32Array(buffer.slice(at, at + n * 4));
  const y = new Float32Array(buffer.slice(at + n * 4, at + n * 8));
  let extent = (head.extent as [number, number, number, number] | null | undefined) ?? null;
  let placed = typeof head.placed === "number" ? head.placed : n;
  if (head.extent === undefined) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    placed = 0;
    for (let i = 0; i < n; i++) {
      if (Number.isNaN(x[i])) continue;
      placed++;
      if (x[i] < x0) x0 = x[i];
      if (x[i] > x1) x1 = x[i];
      if (y[i] < y0) y0 = y[i];
      if (y[i] > y1) y1 = y[i];
    }
    extent = placed ? [x0, y0, x1, y1] : null;
  }
  return { x, y, extent, placed };
}

export async function fetchCellPoints(url: string): Promise<CellPoints> {
  const response = await fetch(new URL(url, window.location.href), { headers: { Accept: "application/octet-stream" } });
  if (!response.ok) throw new Error(`cells ${response.status}`);
  return readCellPoints(await response.arrayBuffer());
}

/** Points in square buckets: the one nearest a place, those inside an outline. */
export class PointGrid {
  private readonly size: number;
  private readonly cols: number;
  private readonly rows: number;
  private readonly x0: number;
  private readonly y0: number;
  private readonly start: Uint32Array;
  private readonly items: Uint32Array;

  constructor(private readonly points: CellPoints, buckets = 256) {
    const [x0, y0, x1, y1] = points.extent ?? [0, 0, 1, 1];
    this.x0 = x0;
    this.y0 = y0;
    this.size = Math.max(x1 - x0, y1 - y0, 1e-9) / buckets;
    this.cols = Math.max(1, Math.ceil((x1 - x0) / this.size) + 1);
    this.rows = Math.max(1, Math.ceil((y1 - y0) / this.size) + 1);
    const n = points.x.length;
    const bucket = new Int32Array(n);
    const count = new Uint32Array(this.cols * this.rows + 1);
    for (let i = 0; i < n; i++) {
      const b = this.bucketOf(points.x[i], points.y[i]);
      bucket[i] = b;
      if (b >= 0) count[b + 1]++;
    }
    for (let b = 0; b < this.cols * this.rows; b++) count[b + 1] += count[b];
    this.start = count.slice();
    const fill = count.slice();
    this.items = new Uint32Array(count[this.cols * this.rows]);
    for (let i = 0; i < n; i++) if (bucket[i] >= 0) this.items[fill[bucket[i]]++] = i;
  }

  private bucketOf(x: number, y: number): number {
    if (Number.isNaN(x) || Number.isNaN(y)) return -1;
    const c = Math.min(this.cols - 1, Math.max(0, Math.floor((x - this.x0) / this.size)));
    const r = Math.min(this.rows - 1, Math.max(0, Math.floor((y - this.y0) / this.size)));
    return r * this.cols + c;
  }

  /** The point nearest (x, y) within ``radius``, or null; ``keep`` may leave some out. */
  nearest(x: number, y: number, radius: number, keep?: (i: number) => boolean): number | null {
    const reach = Math.ceil(radius / this.size);
    const c = Math.floor((x - this.x0) / this.size);
    const r = Math.floor((y - this.y0) / this.size);
    let best: number | null = null;
    let bestD = radius * radius;
    for (let rr = Math.max(0, r - reach); rr <= Math.min(this.rows - 1, r + reach); rr++) {
      for (let cc = Math.max(0, c - reach); cc <= Math.min(this.cols - 1, c + reach); cc++) {
        const b = rr * this.cols + cc;
        for (let k = this.start[b]; k < this.start[b + 1]; k++) {
          const i = this.items[k];
          if (keep && !keep(i)) continue;
          const dx = this.points.x[i] - x;
          const dy = this.points.y[i] - y;
          const d = dx * dx + dy * dy;
          if (d <= bestD) {
            bestD = d;
            best = i;
          }
        }
      }
    }
    return best;
  }

  /** The points inside an outline (x, y pairs). */
  inside(outline: Array<[number, number]>): number[] {
    if (outline.length < 3) return [];
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const [x, y] of outline) {
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
    const out: number[] = [];
    const cMin = Math.max(0, Math.floor((x0 - this.x0) / this.size));
    const cMax = Math.min(this.cols - 1, Math.floor((x1 - this.x0) / this.size));
    const rMin = Math.max(0, Math.floor((y0 - this.y0) / this.size));
    const rMax = Math.min(this.rows - 1, Math.floor((y1 - this.y0) / this.size));
    for (let r = rMin; r <= rMax; r++) {
      for (let c = cMin; c <= cMax; c++) {
        const b = r * this.cols + c;
        for (let k = this.start[b]; k < this.start[b + 1]; k++) {
          const i = this.items[k];
          if (pointInOutline(this.points.x[i], this.points.y[i], outline)) out.push(i);
        }
      }
    }
    return out;
  }
}

export function pointInOutline(x: number, y: number, outline: Array<[number, number]>): boolean {
  let inside = false;
  for (let i = 0, j = outline.length - 1; i < outline.length; j = i++) {
    const [xi, yi] = outline[i];
    const [xj, yj] = outline[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

export interface CellPaint {
  /** the cells' colour when no types colour them */
  color: string;
  /** the types colouring the cells, with a colour each and those hidden; null: none */
  types: { data: CellTypesData; colors: string[]; hidden: boolean[]; noneColor: string; noneHidden: boolean } | null;
  /** cells chosen: they keep their colour, the others fade; null: none chosen */
  selected: Uint8Array | null;
  /** a gene colouring the cells by its count (before types); null: none */
  gene?: CellGeneData | null;
}

/** A gene's count as a colour: from a dark blue (few) to yellow (its 99th percentile and
 * above); cells without it a faint grey. */
const RAMP: Array<[number, number, number]> = [[49, 54, 149], [69, 117, 180], [116, 173, 209], [171, 217, 233], [254, 224, 144], [253, 174, 97], [244, 109, 67], [255, 232, 58]];
export const NO_COUNT: [number, number, number] = [90, 96, 105];

export function rampColor(value: number, high: number): [number, number, number] {
  if (!(value > 0)) return NO_COUNT;
  const t = Math.min(1, Math.log1p(value) / Math.log1p(Math.max(high, 1)));
  const at = t * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(at));
  const f = at - i;
  return [0, 1, 2].map((k) => Math.round(RAMP[i][k] + (RAMP[i + 1][k] - RAMP[i][k]) * f)) as [number, number, number];
}

export async function fetchCellGene(url: string, name: string): Promise<CellGeneData> {
  const u = new URL(url, window.location.href);
  u.searchParams.set("name", name);
  const response = await fetch(u, { headers: { Accept: "application/octet-stream" } });
  if (!response.ok) throw new Error(`gene ${response.status}`);
  const buffer = await response.arrayBuffer();
  const { head, at } = header(buffer);
  const n = Number(head.cells);
  return { gene: String(head.gene), values: new Float32Array(buffer.slice(at, at + n * 4)), max: Number(head.max), p99: Number(head.p99), nonzero: Number(head.nonzero) };
}

export function rgb(color: string): [number, number, number] {
  const v = color.replace("#", "");
  return [parseInt(v.slice(0, 2), 16), parseInt(v.slice(2, 4), 16), parseInt(v.slice(4, 6), 16)];
}

/** A cell not chosen, while some are: grey and faint (faint alone adds up to full colour
 * where hundreds of thousands of dots lie on each other). */
export const UNCHOSEN_ALPHA = 0.18;
const UNCHOSEN: [number, number, number] = [96, 102, 112];

/** A colour a cell (RGBA, ``n`` cells): its type's (a hidden type's alpha 0) or the layer's,
 * faded when others are chosen. ``alpha`` scales them all (a fill's opacity). */
export function paintCells(n: number, paint: CellPaint, alpha = 1): Uint8Array {
  const out = new Uint8Array(n * 4);
  const t = paint.types;
  const full = Math.round(255 * alpha);
  const faded = Math.round(255 * alpha * UNCHOSEN_ALPHA);
  const chosen = paint.selected;
  const gene = paint.gene;
  if (gene) {
    const high = gene.p99 || gene.max;
    for (let i = 0; i < n; i++) {
      const v = gene.values[i];
      const c = rampColor(v, high);
      const away = chosen && !chosen[i];
      const k = away ? UNCHOSEN : c;
      out[4 * i] = k[0];
      out[4 * i + 1] = k[1];
      out[4 * i + 2] = k[2];
      // cells without it stay faint, so those with it stand out
      const a = v > 0 ? full : Math.round(full * 0.35);
      out[4 * i + 3] = away ? Math.min(a, faded) : a;
    }
    return out;
  }
  const table = t ? t.colors.map(rgb) : [];
  const none: [number, number, number] = t ? rgb(t.noneColor) : [0, 0, 0];
  const own = rgb(paint.color);
  for (let i = 0; i < n; i++) {
    let c = own;
    if (t) {
      const code = t.data.codes[i];
      const isNone = code === t.data.none || code >= table.length;
      if (isNone ? t.noneHidden : t.hidden[code]) continue;
      c = isNone ? none : table[code];
    }
    const away = chosen && !chosen[i];
    const k = away ? UNCHOSEN : c;
    out[4 * i] = k[0];
    out[4 * i + 1] = k[1];
    out[4 * i + 2] = k[2];
    out[4 * i + 3] = away ? faded : full;
  }
  return out;
}
