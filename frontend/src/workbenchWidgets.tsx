import { useEffect,useId,useLayoutEffect,useRef,useState,type ComponentProps,type CSSProperties,type ReactNode } from "react";
import { createPortal } from "react-dom";
import {
restartServer,waitForRestart
} from "./api";
import { Button,Notice } from "./ui";
import { GroupDocument,messageFrom } from "./workbenchModel";

export function RestartButton({
  csrfToken,
  available,
  hasUnsavedChanges
}: {
  csrfToken: string;
  available: boolean;
  hasUnsavedChanges: boolean;
}) {
  const [restarting, setRestarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  if (!available) return null;

  async function restart(): Promise<void> {
    if (
      hasUnsavedChanges &&
      !window.confirm("Restarting reloads the page and may discard unsaved changes. Restart anyway?")
    ) return;
    setRestarting(true);
    setError(null);
    try {
      await restartServer(csrfToken);
      await waitForRestart();
      window.location.reload();
    } catch (restartError) {
      setError(messageFrom(restartError));
      setRestarting(false);
    }
  }

  return (
    <div className="restart-control">
      <Button disabled={restarting} onClick={() => void restart()}>
        {restarting ? "Restarting..." : "Restart server"}
      </Button>
      {error && <span>{error}</span>}
    </div>
  );
}

const CELL_OUTLINE = "M3 5.5 7 2l6 1 4 5-2 7-6 3-6-4Z";

function ellipse(cx: number, cy: number, rx: number, ry: number): string {
  return `M${cx - rx} ${cy}a${rx} ${ry} 0 1 0 ${2 * rx} 0a${rx} ${ry} 0 1 0 ${-2 * rx} 0Z`;
}

// A part is an outline, unless filled (a resulting shape, as in Illustrator's Pathfinder) or dashed (a nucleus).
type IconPart = string | { d: string; filled?: boolean; dashed?: boolean };

const TOOL_ICONS = {
  select: [{ d: "M4 2.5 15.5 11 10 12l-2.5 5.5Z", filled: true }],
  bulk: ["M3.5 3.5h8v8h-8Zm5 5h8v8h-8Z"],
  cell: [CELL_OUTLINE],
  nucleus: [{ d: ellipse(10, 10, 6, 5), dashed: true }],
  "from-nucleus": [CELL_OUTLINE, { d: ellipse(9.5, 10, 3, 2.5), dashed: true }],
  "by-cells": [{ d: ellipse(10, 10, 7.5, 5), dashed: true }, "M10 1.5c-1.5 4 1.5 7 0 17"],
  include: ["M2.5 6 6 3l5 1 2.5 4-1.5 6-5 3-4.5-3.5Z", { d: ellipse(14, 11, 4, 3.2), dashed: true }],
  empty: ["M4 5.5 8 2l6 1 3 5-2 7-6 3-6-4Zm3 2 6 6m0-6-6 6"],
  region: ["M3 4h14v12H3Zm1 7 6-6m-3 10 8-8m-4 8 5-5"],
  zone: ["M2.5 6c3-2.5 5 1 8-.5s4-2.5 7-1M2.5 10.5c3-2.5 5 1 8-.5s4-2.5 7-1M2.5 15c3-2.5 5 1 8-.5s4-2.5 7-1"],
  fill: ["M4 15h12M6 12l4-9 4 9Zm2-3h4"],
  focus: ["M3 6V3h3m8 0h3v3m0 8v3h-3M6 17H3v-3m3-4h8"],
  expand: ["M7 7 3 3m0 0v4m0-4h4m6 4 4-4m0 0v4m0-4h-4M7 13l-4 4m0 0v-4m0 4h4m6-4 4 4m0 0v-4m0 4h-4"],
  freehand: ["M3 15c1.5-3 3-8.5 5.5-8.5S9.5 13 12 13s2.5-8 5-8"],
  lasso: ["M15.5 13.5c2-1.5 2-5-1-7-3.5-2.5-9-1-10.5 2-1.5 3 2 5.5 6 5.5 3 0 5-1 5.5-2.5M15.5 13.5c-1 1-3 .5-3.5-.5-.5-1 1-2 2.5-1.5 1 .3 1.5 1.2 1 2Z"],
  pulse: ["M2 10h3l2-5 3 10 3-8 2 3h3"],
  trim: ["M3 4h11v11H3Zm7 6h7v7h-7Zm-5 7L17 5"],
  autotrim: ["M3 4h11v11H3Zm7 6h7v7h-7ZM14 2l1 2 2 1-2 1-1 2-1-2-2-1 2-1Z"],
  autoinclude: [
    "M2.5 7.5 6 4.5l5 1 2.5 4-1.5 6-5 3-4.5-3.5Z",
    { d: ellipse(13.5, 12.5, 3.5, 2.8), dashed: true },
    "M15.5 1.5l.8 1.7 1.7.8-1.7.8-.8 1.7-.8-1.7-1.7-.8 1.7-.8Z"
  ],
  // Pathfinder-style: the filled part is what remains.
  union: [{ d: "M3 3h9v5h5v9H8v-5H3Z", filled: true }],
  subtract: [{ d: "M3 3h10v5H8v5H3Z", filled: true }, "M8 8h9v9H8Z"],
  intersect: ["M3 3h10v10H3Zm4 4h10v10H7Z", { d: "M7 7h6v6H7Z", filled: true }],
  add: ["M3.5 3.5h13v13h-13Zm6.5 3v7m-3.5-3.5h7"],
  cut: ["M3.5 3.5h13v13h-13Zm3 6.5h7"],
  split: ["M5 3c5 1 5 13 10 14M3 10h14"],
  undo: ["M8 5 3.5 9 8 13M4 9h7c3 0 5 1.5 5 5"],
  redo: ["M12 5 16.5 9 12 13M16 9H9c-3 0-5 1.5-5 5"],
  vertex: ["M2 15 8 6l9 3M6.5 4h3v3h-3Zm6 7 4 4m0-4-4 4"],
  vertices: ["M3 15 8.5 4.5 16.5 8M1.5 13.5h3v3h-3Zm5.5-10.5h3v3H7Zm8 3.5h3v3h-3Z"],
  delete: ["M4 5.5h12M8 5.5V3.5h4v2m-6.5 0 1 11h7l1-11M8.5 8.5v5m3-5v5"],
  "grow-to": ["M2.5 10h9m-3-3 3 3-3 3M14 3.5h3.5v13H14"],
  apply: ["M4 10.5 8 14.5 16 5.5"],
  polygon: ["M10 2.5 17 8l-2.7 8.5H5.7L3 8Z"],
  point: [{ d: ellipse(10, 10, 3, 3), filled: true }, { d: ellipse(10, 10, 6.5, 6.5) }],
  path: ["M3 15.5 8 6l4.5 7L17 4.5"],
  body: [CELL_OUTLINE, "M7 8.5h6"],
  genes: ["M3 16.5h14M5 14V9m3.5 5V4m3.5 10V7m3.5 7v-3"],
  next: ["M3 10h12m-4.5-4.5L15 10l-4.5 4.5M17 4v12"],
  help: ["M10 2.5a7.5 7.5 0 1 0 0 15a7.5 7.5 0 1 0 0-15ZM7.7 7.8a2.4 2.4 0 1 1 3.3 2.2c-.7.3-1 .8-1 1.5v.5M10 14.2v.3"]
} satisfies Record<string, IconPart[]>;

export type ToolIconName = keyof typeof TOOL_ICONS;

export function ToolIcon({ name }: { name: ToolIconName }) {
  return (
    <svg className="tool-icon" viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
      {(TOOL_ICONS[name] as IconPart[]).map((part, index) => {
        const { d, filled, dashed } = typeof part === "string" ? { d: part } : part;
        return <path key={index} d={d} fill={filled ? "currentColor" : undefined} strokeDasharray={dashed ? "2.5 1.8" : undefined} />;
      })}
    </svg>
  );
}

/** Underlines the shortcut letter in the label, preferring the start of a word. */
function labelWithShortcut(label: string, shortcut?: string): ReactNode {
  if (!shortcut || !/^[A-Z]$/.test(shortcut)) return label;
  const lower = label.toLowerCase();
  const letter = shortcut.toLowerCase();
  const wordStart = [...lower].findIndex((character, index) => character === letter && (index === 0 || !/[a-z]/.test(lower[index - 1])));
  const index = wordStart >= 0 ? wordStart : lower.indexOf(letter);
  if (index < 0) return label;
  // One span, so the button's flex gap does not separate the underlined letter from the rest.
  return <span>{label.slice(0, index)}<u className="tool-shortcut">{label[index]}</u>{label.slice(index + 1)}</span>;
}

/** A toolbar tool: its help text, shortcut and icon also feed the tool help. */
export function ToolButton({ icon, label, shortcut, help, ...props }: Omit<ComponentProps<typeof Button>, "title" | "children"> & {
  icon: ToolIconName;
  label: string;
  shortcut?: string;
  help: string;
}) {
  return (
    <Button
      {...props}
      title={shortcut ? `${help} (${shortcut})` : help}
      aria-keyshortcuts={shortcut}
      data-help={help}
      data-key={shortcut && /^[A-Z]$/.test(shortcut) ? shortcut : undefined}
    >
      <ToolIcon name={icon} /><span className="tool-label">{labelWithShortcut(label, shortcut)}</span>
    </Button>
  );
}

/** Messages name annotations by ID; each ID of an existing annotation becomes a button that shows it. */
export function MessageWithIds({ text, onShow, isKnown }: {
  text: string;
  onShow: (id: string) => void;
  isKnown: (id: string) => boolean;
}) {
  return (
    <>
      {text.split(/(annotation-[0-9A-Za-z]+)/g).map((part, index) => index % 2 === 1 && isKnown(part) ? (
        <button key={index} type="button" className="message-id" title="Show this annotation" onClick={() => onShow(part)}>
          {part}
        </button>
      ) : part)}
    </>
  );
}

export interface ToolHelpItem {
  icon: string;
  name: string;
  description: string;
  shortcut?: string;
}

const KEYBOARD_HELP: Array<[string, string]> = [
  ["Enter", "Accept the highlighted cell-type suggestion"],
  ["Tab / Shift+Tab", "Highlight the next or previous suggestion"],
  ["1–9, 0, -", "Set the selected cell's type; with nothing selected, the next new cell's type"],
  ["T, number, Enter", "Set any type by its number; Shift+T adds a candidate type"],
  ["/", "Search cell types"],
  ["L", "Zoom to the selection"],
  ["Esc", "Cancel the active tool, or clear the selection"],
  ["[ / ]", "Previous or next linked review region"],
  ["Ctrl/Command+Z", "Undo; add Shift to redo"]
];

export function ToolHelp({ items, onClose }: { items: ToolHelpItem[]; onClose: () => void }) {
  const titleId = useId();
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  useEffect(() => {
    function keyDown(event: KeyboardEvent): void {
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopImmediatePropagation();
      onCloseRef.current();
    }
    window.addEventListener("keydown", keyDown, true);
    return () => window.removeEventListener("keydown", keyDown, true);
  }, []);
  return (
    <div className="overlay-modal-backdrop" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <section className="overlay-modal tool-help" role="dialog" aria-modal="true" aria-labelledby={titleId}>
        <header className="overlay-modal-header">
          <h2 id={titleId}>Tools</h2>
          <button type="button" className="overlay-modal-close" aria-label="Close tool help" onClick={onClose}>
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="m4 4 12 12M16 4 4 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>
          </button>
        </header>
        <div className="tool-help-body">
          <ul className="tool-help-list">
            {items.map((item) => (
              <li key={item.name}>
                <span className="tool-help-icon" dangerouslySetInnerHTML={{ __html: item.icon }} />
                <span>
                  <strong>{item.name}{item.shortcut && <kbd>{item.shortcut}</kbd>}</strong>
                  {item.description && <small>{item.description}</small>}
                </span>
              </li>
            ))}
          </ul>
          <section className="tool-help-keys">
            <h3>Keyboard</h3>
            <dl>
              {KEYBOARD_HELP.map(([keys, action]) => (
                <div key={keys}><dt><kbd>{keys}</kbd></dt><dd>{action}</dd></div>
              ))}
            </dl>
          </section>
        </div>
      </section>
    </div>
  );
}

export function EyeIcon({ visible }: { visible: boolean }) {
  return (
    <svg className="eye-icon" viewBox="0 0 20 20" aria-hidden="true">
      <path
        d="M2.5 10s2.7-5 7.5-5 7.5 5 7.5 5-2.7 5-7.5 5-7.5-5-7.5-5Z"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      <circle cx="10" cy="10" r="2.2" fill="none" stroke="currentColor" strokeWidth="1.6" />
      {!visible && (
        <path d="m3 3 14 14" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
      )}
    </svg>
  );
}

/** A sidebar section that folds behind its heading; the choice is remembered in this browser. */
export function LayerSection({
  title,
  icon,
  meta,
  defaultOpen = true,
  children
}: {
  title: string;
  /** A Bootstrap Icons name, without its "bi-". */
  icon?: string;
  meta?: React.ReactNode;
  defaultOpen?: boolean;
  children: React.ReactNode;
}) {
  const key = `bruegel.ui.section-open.v1:${title}`;
  const [open, setOpen] = useState<boolean>(() => {
    try {
      const stored = localStorage.getItem(key);
      return stored === null ? defaultOpen : stored === "1";
    } catch {
      return defaultOpen;
    }
  });
  function toggle(): void {
    setOpen(!open);
    try { localStorage.setItem(key, open ? "0" : "1"); } catch { /* Optional preference storage. */ }
  }
  return (
    <section className={`layer-section ${open ? "" : "collapsed"}`}>
      <h3>
        <button type="button" aria-expanded={open} onClick={toggle}>
          <Caret open={open} />
          {icon && <i className={`bi bi-${icon} layer-section-icon`} aria-hidden="true" />}
          {title}
        </button>
        {meta && <small>{meta}</small>}
      </h3>
      {open && <div className="layer-list">{children}</div>}
    </section>
  );
}

export function Caret({ open }: { open: boolean }) {
  return (
    <svg className={`caret ${open ? "open" : ""}`} viewBox="0 0 10 10" aria-hidden="true">
      <path d="m3 2 4 3-4 3" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function SaveIndicator({ documents }: { documents: GroupDocument[] }) {
  const conflicts = documents.some((document) => document.status === "conflict");
  const errors = documents.some((document) => document.status === "error");
  const saving = documents.some((document) => document.status === "saving");
  const dirty = documents.some((document) => document.status === "dirty");
  const status = conflicts ? "Conflict" : errors ? "Save failed" : saving ? "Saving draft" : dirty ? "Unsaved changes" : "All changes saved";
  const tone = conflicts || errors ? "problem" : saving || dirty ? "working" : "saved";
  return <div className={`save-indicator ${tone}`} role="status" aria-live="polite" title={status}><i />{status}</div>;
}

export function ErrorNotice({ message }: { message: string }) {
  return <Notice tone="danger" className="error-notice" role="alert"><strong>Could not continue</strong><span>{message}</span></Notice>;
}

/** Fills the screen with the page, and back; follows Escape and the browser's own controls. */
export function FullScreenButton() {
  const [full, setFull] = useState(() => Boolean(document.fullscreenElement));
  useEffect(() => {
    const changed = () => setFull(Boolean(document.fullscreenElement));
    document.addEventListener("fullscreenchange", changed);
    return () => document.removeEventListener("fullscreenchange", changed);
  }, []);
  return (
    <button
      type="button"
      title={full ? "Leave full screen" : "Full screen"}
      aria-label={full ? "Leave full screen" : "Full screen"}
      onClick={() => void (full ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => undefined)}
    ><i className={`bi bi-${full ? "fullscreen-exit" : "arrows-fullscreen"}`} aria-hidden="true" /></button>
  );
}

export interface MenuItem {
  key: string;
  label: string;
  icon?: ToolIconName;
  shortcut?: string;
  help?: string;
  active?: boolean;
  disabled?: boolean;
  tone?: "danger";
  onClick: () => void;
}

/** A button that opens a short menu beside it: above when the button is low on the screen
 *  (the dock), below when it is high. The menu is fixed to the window, so a toolbar that
 *  scrolls does not clip it, and drawn in the workbench (a panel that is moved with a
 *  transform would carry a fixed menu along). */
export function MenuButton({ items = [], panel, label, className = "", children, disabled }: {
  items?: MenuItem[];
  /** Settings shown instead of a list of items; they stay open while changed. */
  panel?: ReactNode;
  label: string;
  className?: string;
  children: ReactNode;
  disabled?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [place, setPlace] = useState<CSSProperties>({});
  const trigger = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (!open || !trigger.current || !menu.current) return;
    const at = trigger.current.getBoundingClientRect();
    const width = menu.current.offsetWidth;
    const left = Math.min(Math.max(8, at.left + at.width / 2 - width / 2), window.innerWidth - width - 8);
    setPlace(at.top > window.innerHeight / 2
      ? { left, bottom: window.innerHeight - at.top + 8 }
      : { left, top: at.bottom + 8 });
    menu.current.querySelector<HTMLElement>("button:not(:disabled), input:not(:disabled)")?.focus();
  }, [open]);
  useEffect(() => {
    if (!open) return;
    function away(event: PointerEvent): void {
      const target = event.target as Node;
      if (!menu.current?.contains(target) && !trigger.current?.contains(target)) setOpen(false);
    }
    function key(event: KeyboardEvent): void {
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopImmediatePropagation();
      setOpen(false);
      trigger.current?.focus();
    }
    window.addEventListener("pointerdown", away, true);
    window.addEventListener("keydown", key, true);
    return () => {
      window.removeEventListener("pointerdown", away, true);
      window.removeEventListener("keydown", key, true);
    };
  }, [open]);
  return (
    <>
      <button
        ref={trigger}
        type="button"
        className={`menu-trigger ${className}`}
        aria-label={label}
        title={label}
        aria-haspopup={panel ? "dialog" : "menu"}
        aria-expanded={open}
        disabled={disabled}
        onClick={() => { setPlace({}); setOpen(!open); }}
      >{children}</button>
      {open && createPortal(
        <div ref={menu} className={`popup-menu${panel ? " popup-panel" : ""}`} role={panel ? "dialog" : "menu"} aria-label={label} style={{ visibility: place.left === undefined ? "hidden" : undefined, ...place }}>
          {panel}
          {items.map((item) => (
            <button
              key={item.key}
              type="button"
              role="menuitem"
              className={`popup-menu-item${item.active ? " active" : ""}${item.tone === "danger" ? " danger" : ""}`}
              title={item.help}
              disabled={item.disabled}
              onClick={() => { setOpen(false); item.onClick(); }}
            >
              {item.icon && <ToolIcon name={item.icon} />}
              <span>{item.label}</span>
              {item.shortcut && <kbd>{item.shortcut}</kbd>}
            </button>
          ))}
        </div>,
        trigger.current?.closest(".workbench") ?? document.body
      )}
    </>
  );
}

export interface ToolChoiceItem {
  key: string;
  icon: ToolIconName;
  label: string;
  shortcut?: string;
  help: string;
  active?: boolean;
  disabled?: boolean;
  tone?: "danger";
  onClick: () => void;
}

/** Tools of one kind (drawing a polygon, a path or a point) as one dock button: it shows the
 *  tool in use, else the one chosen last, and a small arrow beside it lists them all. One tool
 *  is a plain button; ``flat`` shows every tool as its own button (the profile layout). */
export function ToolChoice({ label, tools, flat = false }: {
  label: string;
  tools: ToolChoiceItem[];
  flat?: boolean;
}) {
  const [chosen, setChosen] = useState<string | null>(null);
  const active = tools.find((tool) => tool.active);
  useEffect(() => {
    if (active) setChosen(active.key);
  }, [active?.key]);
  if (tools.length === 0) return null;
  const button = (tool: ToolChoiceItem) => (
    <ToolButton
      key={tool.key}
      icon={tool.icon}
      label={tool.label}
      shortcut={tool.shortcut}
      help={tool.help}
      active={tool.active}
      disabled={tool.disabled}
      tone={tool.tone}
      onClick={() => { setChosen(tool.key); tool.onClick(); }}
    />
  );
  if (flat || tools.length === 1) return <>{tools.map(button)}</>;
  const shown = active ?? tools.find((tool) => tool.key === chosen) ?? tools.find((tool) => !tool.disabled) ?? tools[0];
  return (
    <span className="tool-choice">
      {button(shown)}
      <MenuButton
        className="tool-choice-more"
        label={`${label}: all tools`}
        disabled={tools.every((tool) => tool.disabled)}
        items={tools.map((tool) => ({
          key: tool.key,
          label: tool.label,
          icon: tool.icon,
          shortcut: tool.shortcut,
          help: tool.help,
          active: tool.active,
          disabled: tool.disabled,
          tone: tool.tone,
          onClick: () => { setChosen(tool.key); tool.onClick(); }
        }))}
      ><svg viewBox="0 0 8 8" aria-hidden="true"><path d="M1.5 5.5 4 3l2.5 2.5" /></svg></MenuButton>
    </span>
  );
}
