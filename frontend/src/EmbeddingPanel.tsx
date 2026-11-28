// A segmentation's cells in an embedding (a UMAP, of all cells or a zoom of some), beside the
// map and linked to it: a dot a cell in the colours the map gives it; the cell pointed at here
// is marked on the map and the one pointed at on the map here; cells chosen in either (a
// click, or drawing around them with Shift held) are chosen in both. Drawn with WebGL: a few
// hundred thousand dots pan and zoom at once.
import { useEffect, useMemo, useRef, useState } from "react";

import { PointGrid } from "./cellLinks";
import type { CellEmbeddingSpec, CellPoints } from "./types";

const VERTEX = `
attribute vec2 a_position;
attribute vec4 a_color;
uniform vec2 u_scale;
uniform vec2 u_offset;
uniform float u_size;
varying vec4 v_color;
void main() {
  gl_Position = vec4(a_position * u_scale + u_offset, 0.0, 1.0);
  gl_PointSize = u_size;
  v_color = a_color;
}`;

const FRAGMENT = `
precision mediump float;
varying vec4 v_color;
void main() {
  float r = length(gl_PointCoord - vec2(0.5)) * 2.0;
  float edge = smoothstep(1.0, 0.7, r);
  float a = v_color.a * edge;
  if (a <= 0.0) discard;
  gl_FragColor = vec4(v_color.rgb * a, a);
}`;

/** Where the view is: the embedding's point at the panel's centre, and pixels a unit. */
interface View {
  cx: number;
  cy: number;
  zoom: number;
}

export function EmbeddingPanel({
  label,
  embeddings,
  embeddingId,
  points,
  colors,
  chosen,
  chosenCount,
  hover,
  describe,
  onEmbedding,
  onHover,
  onChoose,
  onClear,
  onLocate,
  onClose
}: {
  /** the segmentation's name */
  label: string;
  embeddings: CellEmbeddingSpec[];
  embeddingId: string;
  /** the embedding's positions, by the cell's number (null: being read) */
  points: CellPoints | null;
  /** a colour a cell (RGBA), as the map shows it */
  colors: Uint8Array | null;
  chosen: Uint8Array | null;
  chosenCount: number;
  /** the cell pointed at (here or on the map) */
  hover: number | null;
  /** a cell's name and type, for the tip */
  describe: (n: number) => string;
  onEmbedding: (id: string) => void;
  onHover: (n: number | null) => void;
  /** cells chosen here: ``add`` to those chosen (Shift and Alt: taken out with ``remove``) */
  onChoose: (cells: number[], how: "replace" | "add" | "remove") => void;
  onClear: () => void;
  /** show these cells on the map */
  onLocate: (cells: number[] | null) => void;
  onClose: () => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const sketchRef = useRef<HTMLCanvasElement>(null);
  const glRef = useRef<{ gl: WebGLRenderingContext; program: WebGLProgram; position: WebGLBuffer; color: WebGLBuffer; count: number } | null>(null);
  const [view, setView] = useState<View | null>(null);
  const [size, setSize] = useState<[number, number]>([0, 0]);
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null);
  const drag = useRef<{ x: number; y: number; view: View; moved: boolean } | null>(null);
  const lasso = useRef<Array<[number, number]> | null>(null);
  const grid = useMemo(() => (points?.placed ? new PointGrid(points) : null), [points]);

  // the whole embedding in view, when it changes or the panel first has a size
  const fit = () => {
    if (!points?.extent || !size[0]) return;
    const [x0, y0, x1, y1] = points.extent;
    const zoom = 0.9 * Math.min(size[0] / Math.max(x1 - x0, 1e-9), size[1] / Math.max(y1 - y0, 1e-9));
    setView({ cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, zoom });
  };
  useEffect(fit, [points, size[0] > 0]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const observer = new ResizeObserver(() => setSize([canvas.clientWidth, canvas.clientHeight]));
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  // the dots' positions, once an embedding is read
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !points) return;
    let state = glRef.current;
    if (!state) {
      const gl = canvas.getContext("webgl", { premultipliedAlpha: true, alpha: true, antialias: true });
      if (!gl) return;
      const shader = (type: number, source: string) => {
        const s = gl.createShader(type)!;
        gl.shaderSource(s, source);
        gl.compileShader(s);
        return s;
      };
      const program = gl.createProgram()!;
      gl.attachShader(program, shader(gl.VERTEX_SHADER, VERTEX));
      gl.attachShader(program, shader(gl.FRAGMENT_SHADER, FRAGMENT));
      gl.linkProgram(program);
      state = { gl, program, position: gl.createBuffer()!, color: gl.createBuffer()!, count: 0 };
      glRef.current = state;
    }
    const xy = new Float32Array(points.x.length * 2);
    for (let i = 0; i < points.x.length; i++) {
      xy[2 * i] = points.x[i];
      xy[2 * i + 1] = points.y[i];
    }
    state.gl.bindBuffer(state.gl.ARRAY_BUFFER, state.position);
    state.gl.bufferData(state.gl.ARRAY_BUFFER, xy, state.gl.STATIC_DRAW);
    state.count = points.x.length;
  }, [points]);

  // their colours, as the map's (cells the embedding leaves out: NaN, never drawn)
  useEffect(() => {
    const state = glRef.current;
    if (!state || !colors) return;
    state.gl.bindBuffer(state.gl.ARRAY_BUFFER, state.color);
    state.gl.bufferData(state.gl.ARRAY_BUFFER, colors, state.gl.DYNAMIC_DRAW);
  }, [colors, points]);

  const dotSize = useMemo(() => {
    const n = points?.placed ?? 0;
    return n > 200_000 ? 2 : n > 50_000 ? 3 : n > 5_000 ? 4 : 6;
  }, [points]);

  // drawn when anything changes
  useEffect(() => {
    const canvas = canvasRef.current;
    const state = glRef.current;
    if (!canvas || !state || !view || !colors || !points) return;
    const ratio = window.devicePixelRatio || 1;
    const [w, h] = size;
    if (!w || !h) return;
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    const { gl, program } = state;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(program);
    // embedding units to clip space: y up as the embedding's
    gl.uniform2f(gl.getUniformLocation(program, "u_scale"), (2 * view.zoom) / w, (2 * view.zoom) / h);
    gl.uniform2f(gl.getUniformLocation(program, "u_offset"), (-2 * view.zoom * view.cx) / w, (-2 * view.zoom * view.cy) / h);
    gl.uniform1f(gl.getUniformLocation(program, "u_size"), dotSize * ratio);
    const position = gl.getAttribLocation(program, "a_position");
    const color = gl.getAttribLocation(program, "a_color");
    gl.enableVertexAttribArray(position);
    gl.enableVertexAttribArray(color);
    gl.bindBuffer(gl.ARRAY_BUFFER, state.position);
    gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, state.color);
    gl.vertexAttribPointer(color, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.drawArrays(gl.POINTS, 0, state.count);
  }, [view, colors, points, size, dotSize]);

  // the pointed cell's ring, and the outline being drawn, on a canvas over the dots
  const toScreen = (x: number, y: number): [number, number] =>
    view ? [size[0] / 2 + (x - view.cx) * view.zoom, size[1] / 2 - (y - view.cy) * view.zoom] : [0, 0];
  const toEmbedding = (px: number, py: number): [number, number] =>
    view ? [view.cx + (px - size[0] / 2) / view.zoom, view.cy - (py - size[1] / 2) / view.zoom] : [0, 0];
  const sketch = () => {
    const canvas = sketchRef.current;
    if (!canvas) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(size[0] * ratio);
    canvas.height = Math.round(size[1] * ratio);
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, size[0], size[1]);
    if (hover !== null && points && !Number.isNaN(points.x[hover])) {
      const [x, y] = toScreen(points.x[hover], points.y[hover]);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, 2 * Math.PI);
      ctx.stroke();
    }
    const outline = lasso.current;
    if (outline && outline.length > 1) {
      ctx.strokeStyle = "#8ab4ff";
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      outline.forEach(([x, y], i) => {
        const [sx, sy] = toScreen(x, y);
        if (i) ctx.lineTo(sx, sy);
        else ctx.moveTo(sx, sy);
      });
      ctx.closePath();
      ctx.stroke();
    }
  };
  useEffect(sketch, [hover, view, points, size]);

  const pointAt = (px: number, py: number): number | null => {
    if (!grid || !view) return null;
    const [x, y] = toEmbedding(px, py);
    return grid.nearest(x, y, Math.max(6, dotSize * 2) / view.zoom);
  };

  const local = (event: React.PointerEvent | React.WheelEvent): [number, number] => {
    const rect = (event.currentTarget as HTMLElement).getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  };

  return (
    <section className="embedding-panel" aria-label={`${label}: embedding`}>
      <header className="embedding-head">
        <strong>{label}</strong>
        {embeddings.length > 1 ? (
          <select aria-label="Embedding" value={embeddingId} onChange={(event) => onEmbedding(event.target.value)}>
            {embeddings.map((e) => (
              <option key={e.embedding_id} value={e.embedding_id}>
                {e.label}
              </option>
            ))}
          </select>
        ) : (
          <span>{embeddings[0]?.label}</span>
        )}
        {points && <small>{points.placed.toLocaleString("en-US")} cells</small>}
        <span className="embedding-spacer" />
        {chosenCount > 0 && (
          <>
            <span className="embedding-chosen">{chosenCount.toLocaleString("en-US")} chosen</span>
            <button type="button" title="Show the chosen cells on the map" onClick={() => onLocate(null)}>
              <i className="bi bi-geo-alt" aria-hidden="true" /> On map
            </button>
            <button type="button" title="Choose none (Esc)" onClick={onClear}>
              Clear
            </button>
          </>
        )}
        <span className="embedding-hint" title="Shift-drag around cells to choose them (with Alt: take them out); Ctrl-click adds one; a double-click finds it on the map">
          <i className="bi bi-question-circle" aria-hidden="true" />
        </span>
        <button type="button" title="The whole embedding" aria-label="The whole embedding" onClick={fit}>
          <i className="bi bi-arrows-fullscreen" aria-hidden="true" />
        </button>
        <button type="button" title="Close" aria-label="Close the embedding" onClick={onClose}>
          <i className="bi bi-x-lg" aria-hidden="true" />
        </button>
      </header>
      <div
        className="embedding-plot"
        onPointerDown={(event) => {
          const [px, py] = local(event);
          (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
          if (event.shiftKey && view) {
            lasso.current = [toEmbedding(px, py)];
            return;
          }
          if (view) drag.current = { x: px, y: py, view, moved: false };
        }}
        onPointerMove={(event) => {
          const [px, py] = local(event);
          if (lasso.current) {
            lasso.current.push(toEmbedding(px, py));
            sketch();
            return;
          }
          const d = drag.current;
          if (d) {
            if (Math.abs(px - d.x) + Math.abs(py - d.y) > 3) d.moved = true;
            if (d.moved) {
              setView({ ...d.view, cx: d.view.cx - (px - d.x) / d.view.zoom, cy: d.view.cy + (py - d.y) / d.view.zoom });
              setTip(null);
            }
            return;
          }
          const n = pointAt(px, py);
          onHover(n);
          setTip(n === null ? null : { x: px, y: py, text: describe(n) });
        }}
        onPointerUp={(event) => {
          const outline = lasso.current;
          lasso.current = null;
          const d = drag.current;
          drag.current = null;
          if (outline) {
            sketch();
            if (outline.length > 2 && grid) onChoose(grid.inside(outline), event.altKey ? "remove" : "add");
            return;
          }
          if (d && !d.moved) {
            const [px, py] = local(event);
            const n = pointAt(px, py);
            if (n === null) onClear();
            else onChoose([n], event.ctrlKey || event.metaKey ? "add" : "replace");
          }
        }}
        onDoubleClick={(event) => {
          const [px, py] = local(event as unknown as React.PointerEvent);
          const n = pointAt(px, py);
          if (n !== null) onLocate([n]);
        }}
        onPointerLeave={() => {
          if (drag.current || lasso.current) return;
          onHover(null);
          setTip(null);
        }}
        onWheel={(event) => {
          if (!view) return;
          const [px, py] = local(event);
          const [x, y] = toEmbedding(px, py);
          const zoom = view.zoom * Math.exp(-event.deltaY * 0.0015);
          // the point under the pointer stays where it is
          setView({ zoom, cx: x - (px - size[0] / 2) / zoom, cy: y + (py - size[1] / 2) / zoom });
        }}
      >
        <canvas ref={canvasRef} className="embedding-dots" />
        <canvas ref={sketchRef} className="embedding-sketch" />
        {!points && <p className="embedding-note">Reading the embedding…</p>}
        {tip && (
          <div className="embedding-tip" style={{ left: tip.x + 12, top: tip.y + 12 }}>
            {tip.text}
          </div>
        )}
      </div>
    </section>
  );
}
