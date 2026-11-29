// A gene typed with suggestions as one types: the arrow keys go through them, Enter takes the
// highlighted one (the first when none is), Escape closes them. A list pasted at once (names
// separated by commas, spaces or new lines) is handed over whole.
import { useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { searchExpression, useDebouncedSearch } from "./debouncedSearch";
import type { ExpressionFeature } from "./types";

export function GeneCombobox({
  searchUrl,
  placeholder,
  label,
  taken = [],
  disabled = false,
  onPick,
  onPasteList
}: {
  searchUrl: string | null;
  placeholder: string;
  label: string;
  /** genes already there: shown as such, not picked again */
  taken?: number[];
  disabled?: boolean;
  onPick: (feature: ExpressionFeature) => void;
  /** a pasted list of several names */
  onPasteList?: (text: string) => void;
}) {
  const id = useId();
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const [open, setOpen] = useState(false);
  // the latest handler: a gene looked up after Enter arrives after other renders
  const onPickRef = useRef(onPick);
  onPickRef.current = onPick;
  const takenRef = useRef(taken);
  takenRef.current = taken;
  const [place, setPlace] = useState<CSSProperties | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const search = useDebouncedSearch(searchUrl, query, searchExpression);
  const results = search.results.slice(0, 12);
  const shown = open && query.trim() !== "" && (results.length > 0 || search.phase === "done");

  useEffect(() => setActive(0), [search.results]);


  // the suggestions float over everything, under the input (a panel would cut them off)
  useLayoutEffect(() => {
    if (!shown) return;
    const measure = () => {
      const rect = box.current?.getBoundingClientRect();
      if (rect) setPlace({ position: "fixed", top: rect.bottom + 3, left: rect.left, width: Math.max(rect.width, 240) });
    };
    measure();
    window.addEventListener("resize", measure);
    window.addEventListener("scroll", measure, true);
    return () => {
      window.removeEventListener("resize", measure);
      window.removeEventListener("scroll", measure, true);
    };
  }, [shown]);

  /** The gene named exactly as typed, else the highlighted suggestion. */
  function best(): ExpressionFeature | undefined {
    const exact = exactly(search.results, query);
    return active === 0 && exact ? exact : results[active] ?? results[0];
  }

  /** Enter before the suggestions came: the gene is looked up on its own, and the next can
   * be typed meanwhile. */
  function lookUp(typed: string): void {
    if (!searchUrl) return;
    setQuery("");
    setOpen(false);
    searchExpression(searchUrl, typed, new AbortController().signal).then((found) => {
      const feature = exactly(found, typed) ?? found[0];
      if (feature && !takenRef.current.includes(feature.feature_index)) onPickRef.current(feature);
    }).catch(() => undefined);
  }

  function pick(feature: ExpressionFeature | undefined): void {
    if (!feature || taken.includes(feature.feature_index)) return;
    onPick(feature);
    setQuery("");
    setOpen(false);
  }

  const host = box.current?.closest(".workbench") ?? document.body;
  return (
    <div className="gene-combobox" ref={box}>
      <i className="bi bi-search" aria-hidden="true" />
      <input
        className="pt-input"
        type="text"
        role="combobox"
        aria-label={label}
        aria-expanded={shown}
        aria-controls={`${id}-list`}
        aria-autocomplete="list"
        aria-activedescendant={shown && results[active] ? `${id}-${active}` : undefined}
        autoComplete="off"
        spellCheck={false}
        value={query}
        placeholder={placeholder}
        disabled={disabled}
        onChange={(event) => {
          setQuery(event.target.value);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => window.setTimeout(() => setOpen(false), 120)}
        onPaste={(event) => {
          const text = event.clipboardData.getData("text");
          if (onPasteList && /[\s,;]/.test(text.trim())) {
            event.preventDefault();
            onPasteList(text);
          }
        }}
        onKeyDown={(event) => {
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            setOpen(true);
            if (results.length) {
              const step = event.key === "ArrowDown" ? 1 : -1;
              setActive((current) => (current + step + results.length) % results.length);
            }
          } else if (event.key === "Enter") {
            event.preventDefault();
            if (search.phase === "done") pick(best());
            else if (query.trim()) lookUp(query.trim());
          } else if (event.key === "Escape") {
            setOpen(false);
          }
        }}
      />
      {search.phase === "searching" && <span className="gene-combobox-busy" aria-hidden="true" />}
      {shown && place && createPortal(
        <ul className="gene-combobox-list" style={place} id={`${id}-list`} role="listbox" aria-label={`${label}: suggestions`}>
          {results.length === 0 && <li className="gene-combobox-empty">No gene called “{query.trim()}”</li>}
          {results.map((feature, index) => {
            const name = feature.feature_symbol ?? feature.feature_id;
            const isTaken = taken.includes(feature.feature_index);
            return (
              <li
                key={feature.feature_index}
                id={`${id}-${index}`}
                role="option"
                aria-selected={index === active}
                aria-disabled={isTaken}
                className={`${index === active ? "active" : ""}${isTaken ? " taken" : ""}`}
                onMouseEnter={() => setActive(index)}
                onMouseDown={(event) => {
                  event.preventDefault();
                  pick(feature);
                }}
              >
                <strong>{highlight(name, query.trim())}</strong>
                {feature.feature_symbol && feature.feature_symbol !== feature.feature_id && <code>{feature.feature_id}</code>}
                <small>{isTaken ? "shown" : `${feature.nonzero_count.toLocaleString()} bins`}</small>
              </li>
            );
          })}
        </ul>,
        host
      )}
      {search.error && <div className="expression-search-status" role="status">{search.error}</div>}
    </div>
  );
}

function exactly(features: ExpressionFeature[], typed: string): ExpressionFeature | undefined {
  const name = typed.trim().toLowerCase();
  return features.find((feature) =>
    feature.feature_symbol?.toLowerCase() === name || feature.feature_id.toLowerCase() === name);
}

/** The typed part of a name in bold. */
function highlight(name: string, typed: string): ReactNode {
  const at = typed ? name.toLowerCase().indexOf(typed.toLowerCase()) : -1;
  if (at < 0) return name;
  return <>{name.slice(0, at)}<mark>{name.slice(at, at + typed.length)}</mark>{name.slice(at + typed.length)}</>;
}
