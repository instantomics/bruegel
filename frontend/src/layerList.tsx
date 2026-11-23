// The layers as one list, top first (and the genes of an expression layer, the same way). A layer is moved by its handle: dragged, or with the
// arrow keys while the handle has the focus.
import { useEffect, useRef, useState, type ReactNode } from "react";
import type { ExpressionLayerSpec } from "./types";

export function LayerList({
  order,
  label = "Layers, top first",
  labelOf,
  render,
  onMove
}: {
  order: string[];
  label?: string;
  labelOf: (key: string) => string;
  render: (key: string) => ReactNode;
  onMove: (key: string, to: number) => void;
}) {
  const [dragged, setDragged] = useState<string | null>(null);
  const [armed, setArmed] = useState<string | null>(null);
  const [target, setTarget] = useState<{ key: string; after: boolean } | null>(null);
  const handles = useRef(new Map<string, HTMLButtonElement>());
  const [refocus, setRefocus] = useState<string | null>(null);

  useEffect(() => {
    if (refocus) handles.current.get(refocus)?.focus();
  }, [order, refocus]);

  function drop(key: string): void {
    if (!dragged || !target) return;
    const from = order.indexOf(dragged);
    let to = order.indexOf(key) + (target.after ? 1 : 0);
    if (from < to) to -= 1;
    onMove(dragged, to);
  }

  const items = order.map((key) => ({ key, content: render(key) })).filter((item) => item.content !== null);
  return (
    <ol className="layer-list-ordered" aria-label={label}>
      {items.map(({ key, content }) => {
        const label = labelOf(key);
        const index = order.indexOf(key);
        const marker = target?.key === key && dragged && dragged !== key ? (target.after ? " drop-after" : " drop-before") : "";
        return (
          <li
            key={key}
            className={`layer-item${dragged === key ? " dragging" : ""}${marker}`}
            draggable={armed === key}
            onDragStart={(event) => {
              setDragged(key);
              event.dataTransfer.effectAllowed = "move";
              event.dataTransfer.setData("text/plain", label);
            }}
            onDragOver={(event) => {
              if (!dragged) return;
              event.preventDefault();
              const box = event.currentTarget.getBoundingClientRect();
              setTarget({ key, after: event.clientY > box.top + box.height / 2 });
            }}
            onDrop={(event) => {
              event.preventDefault();
              drop(key);
            }}
            onDragEnd={() => {
              setDragged(null);
              setArmed(null);
              setTarget(null);
            }}
          >
            <button
              type="button"
              className="layer-handle"
              ref={(element) => {
                if (element) handles.current.set(key, element);
                else handles.current.delete(key);
              }}
              title="Drag to move; or the arrow keys"
              aria-label={`Move ${label} (now ${index + 1} of ${order.length}): arrow up or down`}
              onPointerDown={() => setArmed(key)}
              onPointerUp={() => setArmed(null)}
              onKeyDown={(event) => {
                const step = event.key === "ArrowUp" ? -1 : event.key === "ArrowDown" ? 1 : 0;
                if (!step) return;
                event.preventDefault();
                setRefocus(key);
                onMove(key, index + step);
              }}
            ><i className="bi bi-grip-vertical" aria-hidden="true" /></button>
            <div className="layer-item-body">{content}</div>
          </li>
        );
      })}
    </ol>
  );
}

/** Another layer of an expression's counts, with genes of its own. */
export function AddLayerMenu({
  expressions,
  onAdd
}: {
  expressions: ExpressionLayerSpec[];
  onAdd: (expressionId: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (event: PointerEvent) => {
      if (!box.current?.contains(event.target as Node)) setOpen(false);
    };
    window.addEventListener("pointerdown", close);
    return () => window.removeEventListener("pointerdown", close);
  }, [open]);
  const available = expressions.filter((expression) => expression.available);
  if (available.length === 0) return null;
  return (
    <div className="add-layer" ref={box}>
      <button
        type="button"
        className="add-layer-button"
        aria-expanded={open}
        title="Add a layer"
        onClick={() => setOpen((value) => !value)}
      ><i className="bi bi-plus-lg" aria-hidden="true" />Add</button>
      {open && (
        <div className="add-layer-menu" role="menu">
          {available.map((expression) => (
            <button
              type="button"
              role="menuitem"
              key={expression.expression_id}
              onClick={() => {
                setOpen(false);
                onAdd(expression.expression_id);
              }}
            >
              <i className="bi bi-bar-chart-line" aria-hidden="true" />
              <span><strong>{expression.label}</strong><small>another layer of genes</small></span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
