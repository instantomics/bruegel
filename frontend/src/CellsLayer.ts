// A segmentation's cells, drawn with WebGL from their outlines (cell_index.py): zoomed in each
// cell's outline (lines) and, coloured by its type, its inside (triangles, earcut); zoomed out
// a dot at each cell's centre. A tile sends the cells whose centre is in it, so each cell
// comes once; the layer asks for the tiles around the view too, for cells that reach into it.
// Colours are a colour a cell (by a table of types, or the layer's colour), so a change of
// types, colours or hidden types redraws without asking the server again.
import earcut from "earcut";
import Layer from "ol/layer/Layer";
import type { FrameState } from "ol/Map";

import { paintCells, type CellPaint } from "./cellLinks";
import type { CellGeneData, CellLayerSpec, CellTypesData } from "./types";

export interface CellsStyle {
  /** the outlines' colour when no types colour the cells */
  color: string;
  /** the types colouring the cells, with a colour each and those hidden; null: none */
  types: { data: CellTypesData; colors: string[]; hidden: boolean[]; noneColor: string; noneHidden: boolean } | null;
  /** cells chosen (a flag a cell): filled, the others faded; null: none chosen */
  selected?: Uint8Array | null;
  /** a gene colouring the cells by its count (before types); null: none */
  gene?: CellGeneData | null;
  /** how opaque a typed (or chosen) cell's inside is (0: outlines only) */
  fill: number;
  /** the dots' size in screen pixels (zoomed out) */
  dotSize: number;
}

interface Tile {
  mode: "dots" | "outlines";
  /** dots: a vertex a cell; outlines: the lines' vertices (2 a segment) */
  points: { position: Float32Array; cell: Uint32Array; buffer: WebGLBuffer | null; colors: WebGLBuffer | null };
  /** outlines: the insides' triangles */
  fills: { position: Float32Array; cell: Uint32Array; buffer: WebGLBuffer | null; colors: WebGLBuffer | null } | null;
  colored: number;
}

const VERTEX = `
attribute vec2 a_position;
attribute vec4 a_color;
uniform mat3 u_transform;
uniform float u_size;
varying vec4 v_color;
void main() {
  vec3 p = u_transform * vec3(a_position.x, -a_position.y, 1.0);
  gl_Position = vec4(p.xy, 0.0, 1.0);
  gl_PointSize = u_size;
  v_color = a_color;
}`;

const FRAGMENT = `
precision mediump float;
uniform bool u_round;
varying vec4 v_color;
void main() {
  float edge = 1.0;
  if (u_round) {
    float r = length(gl_PointCoord - vec2(0.5)) * 2.0;
    edge = smoothstep(1.0, 0.75, r);
    if (edge <= 0.0) discard;
  }
  float a = v_color.a * edge;
  if (a <= 0.0) discard;
  gl_FragColor = vec4(v_color.rgb * a, a);
}`;

/** A tile's response (cell_index.CellTile.to_bytes). */
export function readCellTile(buffer: ArrayBuffer): { mode: "dots" | "outlines"; cells: Uint32Array; x: Float32Array; y: Float32Array; ringStart: Uint32Array | null; ringOuter: Uint8Array | null } {
  const view = new DataView(buffer);
  const length = view.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length))) as { mode: "dots" | "outlines"; n: number; points: number; rings: number };
  let at = 4 + length;
  const cells = new Uint32Array(buffer, at, header.n);
  at += header.n * 4;
  let ringStart: Uint32Array | null = null;
  if (header.mode === "outlines") {
    ringStart = new Uint32Array(buffer, at, header.rings + 1);
    at += (header.rings + 1) * 4;
  }
  const x = new Float32Array(buffer, at, header.points);
  at += header.points * 4;
  const y = new Float32Array(buffer, at, header.points);
  at += header.points * 4;
  const ringOuter = header.mode === "outlines" ? new Uint8Array(buffer, at, header.rings) : null;
  return { mode: header.mode, cells, x, y, ringStart, ringOuter };
}

/** A table of types' response (cell_index.CellTypes.to_bytes). */
export function readCellTypes(buffer: ArrayBuffer): CellTypesData {
  const view = new DataView(buffer);
  const length = view.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length))) as { categories: string[]; counts: number[]; unmatched: number; cells: number; none: number };
  const codes = new Uint16Array(buffer.slice(4 + length, 4 + length + header.cells * 2));
  return { categories: header.categories, counts: header.counts, unmatched: header.unmatched, codes, none: header.none };
}

/** A tile's outlines as lines (two vertices a segment) and its outsides as triangles (with
 * their holes). */
function shapes(tile: ReturnType<typeof readCellTile>): Pick<Tile, "points" | "fills"> {
  const { cells, x, y, ringStart, ringOuter } = tile;
  if (tile.mode === "dots" || !ringStart || !ringOuter) {
    const position = new Float32Array(cells.length * 2);
    for (let i = 0; i < cells.length; i++) {
      position[2 * i] = x[i];
      position[2 * i + 1] = y[i];
    }
    return { points: { position, cell: cells, buffer: null, colors: null }, fills: null };
  }
  const rings = cells.length;
  let segments = 0;
  for (let r = 0; r < rings; r++) segments += Math.max(0, ringStart[r + 1] - ringStart[r] - 1);
  const lines = new Float32Array(segments * 4);
  const lineCell = new Uint32Array(segments * 2);
  let s = 0;
  for (let r = 0; r < rings; r++) {
    for (let i = ringStart[r]; i < ringStart[r + 1] - 1; i++) {
      lines.set([x[i], y[i], x[i + 1], y[i + 1]], s * 4);
      lineCell[2 * s] = cells[r];
      lineCell[2 * s + 1] = cells[r];
      s++;
    }
  }
  // each outside with the holes after it, as triangles
  const tri: number[] = [];
  const triCell: number[] = [];
  for (let r = 0; r < rings; ) {
    let end = r + 1;
    while (end < rings && !ringOuter[end] && cells[end] === cells[r]) end++;
    const flat: number[] = [];
    const holes: number[] = [];
    for (let k = r; k < end; k++) {
      if (k > r) holes.push(flat.length / 2);
      for (let i = ringStart[k]; i < ringStart[k + 1] - 1; i++) flat.push(x[i], y[i]);
    }
    for (const index of earcut(flat, holes.length ? holes : undefined, 2)) {
      tri.push(flat[2 * index], flat[2 * index + 1]);
      triCell.push(cells[r]);
    }
    r = end;
  }
  return {
    points: { position: lines, cell: lineCell, buffer: null, colors: null },
    fills: { position: Float32Array.from(tri), cell: Uint32Array.from(triCell), buffer: null, colors: null }
  };
}

export class CellsLayer extends Layer {
  private spec: CellLayerSpec;
  private style: CellsStyle = { color: "#ffffff", types: null, fill: 0, dotSize: 3 };
  private styleVersion = 1;
  /** a colour a cell (RGBA), for lines and dots, and for insides */
  private lineColors: Uint8Array | null = null;
  private fillColors: Uint8Array | null = null;
  private canvas = document.createElement("canvas");
  private gl: WebGLRenderingContext | null;
  private program: WebGLProgram | null = null;
  private tiles = new Map<string, Tile>();
  private loading = new Set<string>();
  private failed = new Set<string>();

  constructor(options: { spec: CellLayerSpec; zIndex?: number; visible?: boolean; opacity?: number }) {
    super({ zIndex: options.zIndex, visible: options.visible, opacity: options.opacity });
    this.spec = options.spec;
    for (const [k, v] of Object.entries({ position: "absolute", left: "0", top: "0", width: "100%", height: "100%", pointerEvents: "none" })) {
      (this.canvas.style as unknown as Record<string, string>)[k] = v;
    }
    this.gl = this.canvas.getContext("webgl", { premultipliedAlpha: true, alpha: true, antialias: true });
    if (this.gl) this.program = this.makeProgram(this.gl);
  }

  setStyle(style: CellsStyle): void {
    this.style = style;
    this.styleVersion += 1;
    this.lineColors = null;
    this.fillColors = null;
    this.changed();
  }

  disposeInternal(): void {
    const gl = this.gl;
    if (gl) {
      for (const tile of this.tiles.values()) {
        for (const part of [tile.points, tile.fills]) {
          if (part?.buffer) gl.deleteBuffer(part.buffer);
          if (part?.colors) gl.deleteBuffer(part.colors);
        }
      }
    }
    this.tiles.clear();
    super.disposeInternal();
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

  private levelFor(resolution: number): number {
    const level = Math.floor(Math.log2(Math.max(resolution, 1)));
    return Math.max(0, Math.min(this.spec.levels - 1, level));
  }

  /** The view's tiles and one more around it (cells reach out of the tile of their centre). */
  private tilesFor(frameState: FrameState, level: number): Array<[number, number]> {
    const extent = frameState.extent;
    if (!extent) return [];
    const size = this.spec.tile_size * 2 ** level;
    const x0 = Math.max(0, Math.floor(extent[0] / size) - 1);
    const x1 = Math.floor(extent[2] / size) + 1;
    const y0 = Math.max(0, Math.floor(-extent[3] / size) - 1);
    const y1 = Math.floor(-extent[1] / size) + 1;
    const tiles: Array<[number, number]> = [];
    for (let ty = y0; ty <= y1; ty++) for (let tx = x0; tx <= x1; tx++) tiles.push([tx, ty]);
    return tiles.length > 600 ? tiles.slice(0, 600) : tiles;
  }

  private fetchTile(level: number, tx: number, ty: number): void {
    const key = `${level}/${tx}/${ty}`;
    this.loading.add(key);
    const url = new URL(this.spec.tile_url.replace("{level}", String(level)).replace("{x}", String(tx)).replace("{y}", String(ty)), window.location.href);
    fetch(url, { headers: { Accept: "application/octet-stream" } })
      .then((response) => {
        if (!response.ok) throw new Error(`cells ${response.status}`);
        return response.arrayBuffer();
      })
      .then((buffer) => {
        const tile = readCellTile(buffer);
        this.tiles.set(key, { mode: tile.mode, ...shapes(tile), colored: 0 });
      })
      .catch(() => this.failed.add(key))
      .finally(() => {
        this.loading.delete(key);
        this.changed();
      });
  }

  /** A colour a cell, for its outline or dot and for its inside (typed cells, and chosen
   * ones: those chosen keep their colour, the others fade). */
  private colors(): [Uint8Array, Uint8Array] {
    if (this.lineColors && this.fillColors) return [this.lineColors, this.fillColors];
    const n = this.spec.cells;
    const paint: CellPaint = { color: this.style.color, types: this.style.types, selected: this.style.selected ?? null, gene: this.style.gene ?? null };
    const line = paintCells(n, paint);
    let fill: Uint8Array;
    if (this.style.types || this.style.gene) fill = paintCells(n, paint, this.style.fill);
    else if (paint.selected) {
      // without types, the chosen cells are filled in the layer's colour
      fill = paintCells(n, paint, Math.max(this.style.fill, 0.35));
      for (let i = 0; i < n; i++) if (!paint.selected[i]) fill[4 * i + 3] = 0;
    } else fill = new Uint8Array(n * 4);
    this.lineColors = line;
    this.fillColors = fill;
    return [line, fill];
  }

  private upload(part: Tile["points"], palette: Uint8Array, version: number, colored: number): void {
    const gl = this.gl!;
    if (!part.buffer) {
      part.buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, part.buffer);
      gl.bufferData(gl.ARRAY_BUFFER, part.position, gl.STATIC_DRAW);
    }
    if (!part.colors || colored !== version) {
      const colors = new Uint8Array(part.cell.length * 4);
      for (let i = 0; i < part.cell.length; i++) {
        const c = part.cell[i] * 4;
        colors[4 * i] = palette[c];
        colors[4 * i + 1] = palette[c + 1];
        colors[4 * i + 2] = palette[c + 2];
        colors[4 * i + 3] = palette[c + 3];
      }
      if (!part.colors) part.colors = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, part.colors);
      gl.bufferData(gl.ARRAY_BUFFER, colors, gl.DYNAMIC_DRAW);
    }
  }

  /** The tile to draw: this level's, else a coarser level's covering it (while it loads). */
  private tileFor(level: number, tx: number, ty: number): { key: string; tile: Tile } | null {
    for (let l = level; l < this.spec.levels; l++) {
      const f = 2 ** (l - level);
      const key = `${l}/${Math.floor(tx / f)}/${Math.floor(ty / f)}`;
      const tile = this.tiles.get(key);
      if (tile) return { key, tile };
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
    const wanted = this.tilesFor(frameState, level);
    for (const [tx, ty] of wanted) {
      const key = `${level}/${tx}/${ty}`;
      if (!this.tiles.has(key) && !this.loading.has(key) && !this.failed.has(key)) this.fetchTile(level, tx, ty);
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.program);
    const t = frameState.coordinateToPixelTransform;
    const sx = 2 / width;
    const sy = -2 / height;
    gl.uniformMatrix3fv(gl.getUniformLocation(this.program, "u_transform"), false, new Float32Array([t[0] * sx, t[1] * sy, 0, t[2] * sx, t[3] * sy, 0, t[4] * sx - 1, t[5] * sy + 1, 1]));
    const position = gl.getAttribLocation(this.program, "a_position");
    const color = gl.getAttribLocation(this.program, "a_color");
    const uSize = gl.getUniformLocation(this.program, "u_size");
    const uRound = gl.getUniformLocation(this.program, "u_round");
    gl.enableVertexAttribArray(position);
    gl.enableVertexAttribArray(color);
    gl.uniform1f(uSize, Math.max(1, this.style.dotSize * ratio));
    const [lineColors, fillColors] = this.colors();
    const seen = new Set<string>();
    const drawn: Tile[] = [];
    for (const [tx, ty] of wanted) {
      const found = this.tileFor(level, tx, ty);
      if (!found || seen.has(found.key)) continue;
      seen.add(found.key);
      drawn.push(found.tile);
    }
    const draw = (part: Tile["points"], palette: Uint8Array, mode: number, colored: number) => {
      if (!part.cell.length) return;
      this.upload(part, palette, this.styleVersion, colored);
      gl.bindBuffer(gl.ARRAY_BUFFER, part.buffer);
      gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, part.colors);
      gl.vertexAttribPointer(color, 4, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.drawArrays(mode, 0, mode === gl.POINTS ? part.cell.length : mode === gl.LINES ? part.position.length / 2 : part.position.length / 2);
    };
    // insides first, then outlines and dots over them
    gl.uniform1i(uRound, 0);
    if ((this.style.types || this.style.gene || this.style.selected) && this.style.fill > 0) for (const tile of drawn) if (tile.fills) draw(tile.fills, fillColors, gl.TRIANGLES, tile.colored);
    for (const tile of drawn) {
      gl.uniform1i(uRound, tile.mode === "dots" ? 1 : 0);
      draw(tile.points, lineColors, tile.mode === "dots" ? gl.POINTS : gl.LINES, tile.colored);
      tile.colored = this.styleVersion;
    }
    return canvas;
  }
}
