// Transcripts as puncta: each transcript of the genes shown a dot in its gene's colour, drawn
// with WebGL from the transcripts themselves (a tile's x, y, plane and gene as typed arrays),
// so colours, sizes and genes change at once and a dot can be pointed at. Zoomed out, the
// server sends a share of each gene, the same in every tile of a level (about gene_cap in its
// densest tile), and says how many of how many; at full resolution every transcript. See
// transcript_index.py.
import Layer from "ol/layer/Layer";
import type { FrameState } from "ol/Map";

import type { TranscriptLayerSpec } from "./types";

export interface PunctaGene {
  index: number;
  color: string;
  /** the dots' size in screen pixels */
  size: number;
}

export interface PunctaStyle {
  /** the genes shown, the first drawn on top */
  genes: PunctaGene[];
  /** all transcripts at once, in one colour (under the genes) */
  all: { enabled: boolean; color: string; size: number };
  /** the planes shown, inclusive; null: all */
  planes: [number, number] | null;
  /** only transcripts at or above this score (certainty); null: all */
  scoreMin: number | null;
}

/** What the view shows now: of each gene, and of all, how many of how many in the tiles drawn. */
export interface PunctaStatus {
  level: number;
  genes: Record<number, [number, number]>;
  all: [number, number];
  loading: boolean;
}

export interface PunctaPick {
  gene: number;
  x: number;
  y: number;
  z: number;
}

interface TilePart {
  x: Float32Array;
  y: Float32Array;
  z: Float32Array;
  gene: Uint16Array;
  buffer: WebGLBuffer | null;
  shown: number;
  total: number;
}

const VERTEX = `
attribute vec2 a_position;
uniform mat3 u_transform;
uniform float u_size;
void main() {
  vec3 p = u_transform * vec3(a_position.x, -a_position.y, 1.0);
  gl_Position = vec4(p.xy, 0.0, 1.0);
  gl_PointSize = u_size;
}`;

const FRAGMENT = `
precision mediump float;
uniform vec4 u_color;
void main() {
  vec2 d = gl_PointCoord - vec2(0.5);
  float r = length(d) * 2.0;
  float edge = smoothstep(1.0, 0.75, r);
  if (edge <= 0.0) discard;
  gl_FragColor = vec4(u_color.rgb * u_color.a * edge, u_color.a * edge);
}`;

function rgb(color: string): [number, number, number] {
  const v = color.replace("#", "");
  return [parseInt(v.slice(0, 2), 16) / 255, parseInt(v.slice(2, 4), 16) / 255, parseInt(v.slice(4, 6), 16) / 255];
}

/** A tile's response: a JSON header's length (4 bytes, little endian), the header, then x, y,
 * z (float32) and gene (uint16) of each transcript. */
export function readTile(buffer: ArrayBuffer): { header: { n: number; counts: Record<string, [number, number]>; shown_of: [number, number] }; x: Float32Array; y: Float32Array; z: Float32Array; gene: Uint16Array } {
  const view = new DataView(buffer);
  const length = view.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  const n = header.n as number;
  let at = 4 + length;
  const x = new Float32Array(buffer, at, n);
  at += n * 4;
  const y = new Float32Array(buffer, at, n);
  at += n * 4;
  const z = new Float32Array(buffer, at, n);
  at += n * 4;
  const gene = new Uint16Array(buffer, at, n);
  return { header, x, y, z, gene };
}

export class PunctaLayer extends Layer {
  private spec: TranscriptLayerSpec;
  private style: PunctaStyle = { genes: [], all: { enabled: false, color: "#ffffff", size: 2 }, planes: null, scoreMin: null };
  private canvas = document.createElement("canvas");
  private gl: WebGLRenderingContext | null;
  private program: WebGLProgram | null = null;
  private parts = new Map<string, TilePart>();
  private loading = new Set<string>();
  private failed = new Set<string>();
  private drawn: Array<{ key: string; gene: number | "all" }> = [];
  private generation = 0;
  private lastLevel = 0;
  private onStatus: (status: PunctaStatus) => void;
  private statusKey = "";

  constructor(options: { spec: TranscriptLayerSpec; zIndex?: number; visible?: boolean; opacity?: number; onStatus?: (status: PunctaStatus) => void }) {
    super({ zIndex: options.zIndex, visible: options.visible, opacity: options.opacity });
    this.spec = options.spec;
    this.onStatus = options.onStatus ?? (() => undefined);
    this.canvas.style.position = "absolute";
    this.canvas.style.left = "0";
    this.canvas.style.top = "0";
    this.canvas.style.width = "100%";
    this.canvas.style.height = "100%";
    this.canvas.style.pointerEvents = "none";
    this.gl = this.canvas.getContext("webgl", { premultipliedAlpha: true, alpha: true, antialias: true });
    if (this.gl) this.program = this.makeProgram(this.gl);
  }

  setStyle(style: PunctaStyle): void {
    const tilesChanged = JSON.stringify(style.planes) !== JSON.stringify(this.style.planes) || style.scoreMin !== this.style.scoreMin;
    this.style = style;
    if (tilesChanged) this.forget();
    this.changed();
  }

  disposeInternal(): void {
    this.forget();
    super.disposeInternal();
  }

  private forget(): void {
    this.generation += 1; // tiles asked for before: dropped when they come
    for (const part of this.parts.values()) if (part.buffer && this.gl) this.gl.deleteBuffer(part.buffer);
    this.parts.clear();
    this.loading.clear();
    this.failed.clear();
  }

  private makeProgram(gl: WebGLRenderingContext): WebGLProgram | null {
    const shader = (type: number, source: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, source);
      gl.compileShader(s);
      return s;
    };
    const program = gl.createProgram();
    if (!program) return null;
    gl.attachShader(program, shader(gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, FRAGMENT));
    gl.linkProgram(program);
    return gl.getProgramParameter(program, gl.LINK_STATUS) ? program : null;
  }

  /** The level whose tiles are about a screen tile: 2**level map units a screen pixel, or
   * finer. */
  private levelFor(resolution: number): number {
    const level = Math.floor(Math.log2(Math.max(resolution, 1)));
    return Math.max(0, Math.min(this.spec.levels - 1, level));
  }

  private tilesFor(frameState: FrameState, level: number): Array<[number, number]> {
    const extent = frameState.extent;
    if (!extent) return [];
    const size = this.spec.tile_size * 2 ** level;
    // map y is the project's y negated
    const x0 = Math.max(0, Math.floor(extent[0] / size));
    const x1 = Math.floor(extent[2] / size);
    const y0 = Math.max(0, Math.floor(-extent[3] / size));
    const y1 = Math.floor(-extent[1] / size);
    const tiles: Array<[number, number]> = [];
    for (let ty = y0; ty <= y1; ty++) for (let tx = x0; tx <= x1; tx++) tiles.push([tx, ty]);
    return tiles.length > 400 ? tiles.slice(0, 400) : tiles;
  }

  private partKey(level: number, tx: number, ty: number, gene: number | "all"): string {
    return `${level}/${tx}/${ty}/${gene}`;
  }

  private fetchTile(level: number, tx: number, ty: number, genes: Array<number | "all">): void {
    const keys = genes.map((g) => this.partKey(level, tx, ty, g));
    const generation = this.generation;
    for (const key of keys) this.loading.add(key);
    const url = new URL(this.spec.tile_url.replace("{level}", String(level)).replace("{x}", String(tx)).replace("{y}", String(ty)), window.location.href);
    const wantAll = genes.includes("all");
    if (wantAll) url.searchParams.set("all", "1");
    else url.searchParams.set("genes", genes.join(","));
    if (this.style.planes) {
      url.searchParams.set("zmin", String(this.style.planes[0]));
      url.searchParams.set("zmax", String(this.style.planes[1]));
    }
    if (this.style.scoreMin !== null) url.searchParams.set("smin", String(this.style.scoreMin));
    fetch(url, { headers: { Accept: "application/octet-stream" } })
      .then((response) => {
        if (!response.ok) throw new Error(`transcripts ${response.status}`);
        return response.arrayBuffer();
      })
      .then((buffer) => {
        if (generation !== this.generation) return;
        const tile = readTile(buffer);
        if (wantAll) {
          this.parts.set(this.partKey(level, tx, ty, "all"), { x: tile.x, y: tile.y, z: tile.z, gene: tile.gene, buffer: null, shown: tile.header.shown_of[0], total: tile.header.shown_of[1] });
        } else {
          // split by gene: each kept on its own, so adding a gene fetches only that one
          for (const g of genes as number[]) {
            const mine: number[] = [];
            for (let i = 0; i < tile.gene.length; i++) if (tile.gene[i] === g) mine.push(i);
            const take = (a: Float32Array) => Float32Array.from(mine, (i) => a[i]);
            const counts = tile.header.counts[String(g)] ?? [0, 0];
            this.parts.set(this.partKey(level, tx, ty, g), { x: take(tile.x), y: take(tile.y), z: take(tile.z), gene: Uint16Array.from(mine, () => g), buffer: null, shown: counts[0], total: counts[1] });
          }
        }
      })
      .catch(() => {
        if (generation === this.generation) for (const key of keys) this.failed.add(key);
      })
      .finally(() => {
        if (generation !== this.generation) return;
        for (const key of keys) this.loading.delete(key);
        this.changed();
      });
  }

  private bufferOf(part: TilePart): WebGLBuffer | null {
    const gl = this.gl;
    if (!gl) return null;
    if (!part.buffer) {
      const data = new Float32Array(part.x.length * 2);
      for (let i = 0; i < part.x.length; i++) {
        data[2 * i] = part.x[i];
        data[2 * i + 1] = part.y[i];
      }
      part.buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, part.buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    }
    return part.buffer;
  }

  /** The part to draw for a tile and gene: this level's, else a coarser level's covering it
   * (shown while this one loads). */
  private partFor(level: number, tx: number, ty: number, gene: number | "all"): { key: string; part: TilePart } | null {
    for (let l = level; l < this.spec.levels; l++) {
      const f = 2 ** (l - level);
      const key = this.partKey(l, Math.floor(tx / f), Math.floor(ty / f), gene);
      const part = this.parts.get(key);
      if (part) return { key, part };
    }
    return null;
  }

  render(frameState: FrameState): HTMLElement {
    const gl = this.gl;
    const canvas = this.canvas;
    const ratio = frameState.pixelRatio;
    const [width, height] = frameState.size;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    canvas.style.opacity = String(this.getOpacity());
    if (!gl || !this.program) return canvas;
    const level = this.levelFor(frameState.viewState.resolution);
    this.lastLevel = level;
    const tiles = this.tilesFor(frameState, level);
    // ask for what is missing: one request a tile for its missing genes, one for all
    for (const [tx, ty] of tiles) {
      const missingGenes = this.style.genes
        .map((g) => g.index)
        .filter((g) => {
          const key = this.partKey(level, tx, ty, g);
          return !this.parts.has(key) && !this.loading.has(key) && !this.failed.has(key);
        });
      if (missingGenes.length) this.fetchTile(level, tx, ty, missingGenes);
      if (this.style.all.enabled) {
        const key = this.partKey(level, tx, ty, "all");
        if (!this.parts.has(key) && !this.loading.has(key) && !this.failed.has(key)) this.fetchTile(level, tx, ty, ["all"]);
      }
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.program);
    // map coordinates to clip space, through the frame's coordinate-to-pixel transform
    const t = frameState.coordinateToPixelTransform;
    const sx = 2 / width;
    const sy = -2 / height;
    const matrix = new Float32Array([t[0] * sx, t[1] * sy, 0, t[2] * sx, t[3] * sy, 0, t[4] * sx - 1, t[5] * sy + 1, 1]);
    gl.uniformMatrix3fv(gl.getUniformLocation(this.program, "u_transform"), false, matrix);
    const position = gl.getAttribLocation(this.program, "a_position");
    const uColor = gl.getUniformLocation(this.program, "u_color");
    const uSize = gl.getUniformLocation(this.program, "u_size");
    gl.enableVertexAttribArray(position);
    const drawn: Array<{ key: string; gene: number | "all" }> = [];
    const status: PunctaStatus = { level, genes: {}, all: [0, 0], loading: false };
    // all transcripts first (under), then the genes from the last to the first (on top)
    const order: Array<{ gene: number | "all"; color: string; size: number }> = [
      ...(this.style.all.enabled ? [{ gene: "all" as const, color: this.style.all.color, size: this.style.all.size }] : []),
      ...[...this.style.genes].reverse().map((g) => ({ gene: g.index, color: g.color, size: g.size }))
    ];
    for (const item of order) {
      const [r, g, b] = rgb(item.color);
      gl.uniform4f(uColor, r, g, b, 1);
      gl.uniform1f(uSize, Math.max(1, item.size * ratio));
      const seen = new Set<string>();
      for (const [tx, ty] of tiles) {
        const found = this.partFor(level, tx, ty, item.gene);
        if (!this.parts.has(this.partKey(level, tx, ty, item.gene))) status.loading = status.loading || this.loading.has(this.partKey(level, tx, ty, item.gene));
        if (!found || seen.has(found.key)) continue;
        seen.add(found.key);
        drawn.push({ key: found.key, gene: item.gene });
        if (found.key.startsWith(`${level}/`)) {
          if (item.gene === "all") {
            status.all = [status.all[0] + found.part.shown, status.all[1] + found.part.total];
          } else {
            const prev = status.genes[item.gene] ?? [0, 0];
            status.genes[item.gene] = [prev[0] + found.part.shown, prev[1] + found.part.total];
          }
        }
        if (!found.part.x.length) continue;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufferOf(found.part));
        gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.POINTS, 0, found.part.x.length);
      }
    }
    this.drawn = drawn;
    const key = JSON.stringify(status);
    if (key !== this.statusKey) {
      this.statusKey = key;
      window.setTimeout(() => this.onStatus(status), 0);
    }
    return canvas;
  }

  /** The transcript nearest a point of the map (map coordinates), within ``radius`` map units,
   * among those drawn. */
  pick(coordinate: number[], radius: number): PunctaPick | null {
    const px = coordinate[0];
    const py = -coordinate[1];
    let best: PunctaPick | null = null;
    let bestD = radius * radius;
    // genes on top first, then all
    const drawn = [...this.drawn].reverse();
    for (const { key } of drawn) {
      const part = this.parts.get(key);
      if (!part) continue;
      for (let i = 0; i < part.x.length; i++) {
        const dx = part.x[i] - px;
        const dy = part.y[i] - py;
        const d = dx * dx + dy * dy;
        if (d < bestD) {
          bestD = d;
          best = { gene: part.gene[i], x: part.x[i], y: part.y[i], z: part.z[i] };
        }
      }
      if (best) return best;
    }
    return best;
  }

  get level(): number {
    return this.lastLevel;
  }
}
