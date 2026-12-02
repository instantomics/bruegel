import { searchExpression,searchGenes,useDebouncedSearch } from "./debouncedSearch";
import { useEffect,useId,useRef,useState } from "react";
import { createPortal } from "react-dom";
import { MAX_OVERLAY_GENES } from "./overlaySemantics";
import {
ANNOTATION_PALETTE,cellTypeChoices
} from "./displayColors";
import { Button } from "./ui";
import type {
CellTranscriptDensityResponse,
CellViewColorBy,
ExpressionFeature,
ExpressionLayerSpec,
ExpressionGene,ExpressionViewState,OverlayCategory,
OverlayLayerSpec,
OverlayViewState,VectorGroupSpec
} from "./types";
import { Caret,ToolIcon,EyeIcon } from "./workbenchWidgets";
import { ExpressionRange, useHistogram } from "./ExpressionRange";
import { channelIndices } from "./layerStack";
import { GeneCombobox } from "./geneInput";
import { LayerList } from "./layerList";
import { DEFAULT_PROFILE_CLASS_VIEW,type ProfileClassView } from "./profileClasses";

export function CellViewControls({
  overlay,
  colorBy,
  selectedGene,
  densityState,
  densityMaximum,
  selectedDensity,
  onColorBy,
  onGene
}: {
  overlay: OverlayLayerSpec | null;
  colorBy: CellViewColorBy;
  selectedGene: OverlayCategory | null;
  densityState: { pending: boolean; result: CellTranscriptDensityResponse | null; error: string | null };
  densityMaximum: number;
  selectedDensity?: number;
  onColorBy: (value: CellViewColorBy) => void;
  onGene: (gene: OverlayCategory) => void;
}) {
  const [query, setQuery] = useState(selectedGene?.name ?? "");
  const search = useDebouncedSearch(
    colorBy === "gene_density" ? overlay?.category_search_url : null,
    query.trim() === selectedGene?.name ? "" : query,
    searchGenes
  );

  const unit = densityState.result
    ? `transcripts / ${densityState.result.area_scale.toLocaleString()} ${densityState.result.area_unit}²`
    : "transcripts / surface area";
  return (
    <div className="cell-view-controls">
      <label>
        <span>Color segments by</span>
        <select
          className="pt-input"
          value={colorBy}
          aria-label="Cell view color by"
          onChange={(event) => onColorBy(event.target.value as CellViewColorBy)}
        >
          <option value="cell_type">Cell type</option>
          <option value="gene_density" disabled={!overlay}>Gene density</option>
        </select>
      </label>
      {colorBy === "gene_density" && overlay && (
        <div className="cell-view-gene">
          <label>
            <span>Gene</span>
            <input
              className="pt-input"
              type="search"
              value={query}
              placeholder="Search transcript genes"
              aria-label="Cell view gene"
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
          <div className="cell-view-gene-status" role="status">
            {search.phase === "searching" ? "Searching..." : search.error}
          </div>
          {search.results.length > 0 && (
            <div className="cell-view-gene-results" aria-label="Cell view gene results">
              {search.results.map((gene) => (
                <button key={gene.name} type="button" onClick={() => {
                  onGene(gene);
                  setQuery(gene.name);
                }}>
                  <strong>{gene.name}</strong><small>{gene.count.toLocaleString()}</small>
                </button>
              ))}
            </div>
          )}
          {selectedGene && (
            <div className="cell-density-legend">
              <div><strong>{selectedGene.name}</strong><span>{densityState.pending ? "Calculating..." : unit}</span></div>
              <i aria-hidden="true" />
              <div><span>0</span><span>{densityState.result ? densityMaximum.toFixed(2) : "-"}</span></div>
              {selectedDensity !== undefined && <small>Focused feature: {selectedDensity.toFixed(2)} {unit}</small>}
            </div>
          )}
          {densityState.error && <small className="warning-text">{densityState.error}</small>}
        </div>
      )}
    </div>
  );
}

export function OverlayControl({
  depthControl,
  overlay,
  setting,
  viewState,
  annotationColorSpec,
  csrfToken,
  pulsingGroupIds,
  onLayerChange,
  onViewStateChange,
  onPulse,
  panelControl,
  panelSummary,
  storageLabel = "saved in this browser"
}: {
  panelControl?: React.ReactNode;
  // Shown under the summary line, outside the configuration dialog.
  panelSummary?: React.ReactNode;
  storageLabel?: string;
  depthControl?: React.ReactNode;
  overlay: OverlayLayerSpec;
  setting?: { visible: boolean; opacity: number };
  viewState?: OverlayViewState;
  annotationColorSpec?: VectorGroupSpec;
  csrfToken: string;
  pulsingGroupIds: Set<string>;
  onLayerChange: (change: Partial<{ visible: boolean; opacity: number }>) => void;
  onViewStateChange: (change: Partial<OverlayViewState>) => void;
  onPulse: (groupId: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [activeGroupId, setActiveGroupId] = useState<string | null>(null);
  const [configureOpen, setConfigureOpen] = useState(false);
  // Groups whose genes the legend lists; folded by default so the colours stay readable at a glance.
  const [shownGeneGroups, setShownGeneGroups] = useState<Set<string>>(() => new Set());
  const configureTitleId = useId();
  const configureButtonRef = useRef<HTMLButtonElement>(null);
  const configureCloseRef = useRef<HTMLButtonElement>(null);
  const configureModalRef = useRef<HTMLElement>(null);
  const groups = viewState?.groups ?? [];
  const groupsRef = useRef(groups);
  groupsRef.current = groups;
  const activeGroup = groups.find((group) => group.id === activeGroupId) ?? groups[0] ?? null;
  const selectedGenes = groups.flatMap((group) => group.genes);
  const supportsCategories = Boolean(overlay.category_search_url && overlay.category_tile_url);
  const allGenesShown = groups.length > 0 && groups.every((group) => shownGeneGroups.has(group.id));

  function toggleGeneList(id: string): void {
    setShownGeneGroups((current) => {
      const next = new Set(current);
      if (!next.delete(id)) next.add(id);
      return next;
    });
  }

  // The configuration drawer leaves the map visible and usable, so colour and gene edits show at once.
  useEffect(() => {
    if (!configureOpen) return;
    const focusTimer = window.setTimeout(() => configureCloseRef.current?.focus(), 0);
    function handleKey(event: KeyboardEvent): void {
      if (event.key !== "Escape" || !configureModalRef.current?.contains(document.activeElement)) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      setConfigureOpen(false);
      configureButtonRef.current?.focus();
    }
    window.addEventListener("keydown", handleKey, true);
    return () => {
      window.clearTimeout(focusTimer);
      window.removeEventListener("keydown", handleKey, true);
    };
  }, [configureOpen]);

  const search = useDebouncedSearch(overlay.available ? overlay.category_search_url : null, query, searchGenes);
  const results = search.results.filter((category) => !selectedGenes.some((item) => item.name === category.name));

  function selectCategory(category: OverlayCategory): void {
    if (selectedGenes.length >= MAX_OVERLAY_GENES) return;
    if (activeGroup) {
      onViewStateChange({
        groups: groups.map((group) =>
          group.id === activeGroup.id
            ? { ...group, genes: [...group.genes, { ...category, enabled: true, size: group.size }] }
            : group
        )
      });
    } else {
      const id = crypto.randomUUID();
      onViewStateChange({
        groups: [{
          id,
          name: "Colour 1",
          color: ANNOTATION_PALETTE[0],
          size: 4,
          enabled: true,
          genes: [{ ...category, enabled: true, size: 4 }]
        }]
      });
      setActiveGroupId(id);
    }
    onLayerChange({ visible: true });
    setQuery("");
  }

  function addGroup(): void {
    const id = crypto.randomUUID();
    onViewStateChange({
      groups: [
        ...groups,
        {
          id,
          name: `Colour ${groups.length + 1}`,
          color: ANNOTATION_PALETTE[groups.length % ANNOTATION_PALETTE.length],
          size: 4,
          enabled: true,
          genes: []
        }
      ]
    });
    setActiveGroupId(id);
  }

  function updateGroup(
    id: string,
    change: Partial<{ name: string; color: string; size: number; enabled: boolean }>
  ): void {
    onViewStateChange({
      groups: groups.map((group) => group.id === id ? { ...group, ...change } : group)
    });
  }

  function moveGroup(id: string, offset: -1 | 1): void {
    const index = groups.findIndex((group) => group.id === id);
    const destination = index + offset;
    if (index < 0 || destination < 0 || destination >= groups.length) return;
    const reordered = [...groups];
    [reordered[index], reordered[destination]] = [reordered[destination], reordered[index]];
    onViewStateChange({ groups: reordered });
  }

  function toggleGene(groupId: string, name: string): void {
    onViewStateChange({
      groups: groups.map((group) =>
        group.id === groupId
          ? {
              ...group,
              genes: group.genes.map((gene) =>
                gene.name === name ? { ...gene, enabled: !gene.enabled } : gene
              )
            }
          : group
      )
    });
  }

  function removeGene(groupId: string, name: string): void {
    const nextGroups = groups.map((group) =>
      group.id === groupId
        ? { ...group, genes: group.genes.filter((gene) => gene.name !== name) }
        : group
    );
    onViewStateChange({
      groups: nextGroups
    });
    if (nextGroups.every((group) => group.genes.length === 0)) {
      onLayerChange({ visible: false });
    }
  }

  function updateGene(groupId: string, name: string, change: { size: number }): void {
    onViewStateChange({
      groups: groups.map((group) =>
        group.id === groupId
          ? {
              ...group,
              genes: group.genes.map((gene) => gene.name === name ? { ...gene, ...change } : gene)
            }
          : group
      )
    });
  }

  function removeGroup(id: string): void {
    const remaining = groups.filter((group) => group.id !== id);
    onViewStateChange({ groups: remaining });
    if (remaining.every((group) => group.genes.length === 0)) {
      onLayerChange({ visible: false });
    }
    if (activeGroup?.id === id) setActiveGroupId(remaining[0]?.id ?? null);
  }

  return (
    <div className={supportsCategories ? "expression-control overlay-category-control" : ""}>
      <LayerControl
        label={overlay.label}
        detail={
          overlay.available
            ? overlay.n_points === undefined
              ? "Point tile overlay"
              : `${overlay.n_points.toLocaleString()} points`
            : "Unavailable"
        }
        color="#e7c66b"
        disabled={!overlay.available}
        setting={setting}
        onChange={onLayerChange}
      />
      {depthControl}
      {overlay.available && supportsCategories && (
        <div className="expression-body">
          {panelSummary}
          <div className="overlay-group-heading">
            <span title={storageLabel}>{groups.length} colours · {selectedGenes.length} genes</span>
            <div>
              {groups.length > 0 && (
                <button
                  type="button"
                  aria-pressed={allGenesShown}
                  onClick={() => setShownGeneGroups(allGenesShown ? new Set() : new Set(groups.map((group) => group.id)))}
                >{allGenesShown ? "Hide genes" : "Genes"}</button>
              )}
              <button
                ref={configureButtonRef}
                type="button"
                className="overlay-configure-button"
                aria-pressed={configureOpen}
                onClick={() => setConfigureOpen(!configureOpen)}
              >Configure</button>
            </div>
          </div>
          {groups.length > 0 ? (
            <div className="transcript-legend" aria-label="Transcript colours">
              {groups.map((group) => {
                const genesShown = shownGeneGroups.has(group.id);
                const hiddenGenes = group.genes.filter((gene) => !gene.enabled).length;
                return (
                  <div className={`transcript-legend-row ${group.enabled ? "" : "disabled"}`} key={group.id}>
                    <div className="transcript-legend-main">
                      <button
                        type="button"
                        className="transcript-legend-name"
                        aria-expanded={genesShown}
                        title={`${genesShown ? "Hide" : "Show"} the genes of ${group.name}`}
                        onClick={() => toggleGeneList(group.id)}
                      >
                        <i style={{ backgroundColor: group.color }} />
                        <span>{group.name}</span>
                        <small>{hiddenGenes ? `${group.genes.length - hiddenGenes}/${group.genes.length}` : group.genes.length}</small>
                        <Caret open={genesShown} />
                      </button>
                      <button
                        type="button"
                        className={`eye-button pulse-button ${pulsingGroupIds.has(group.id) ? "active" : ""}`}
                        aria-label={`${pulsingGroupIds.has(group.id) ? "Stop pulsing" : "Pulse"} ${group.name}`}
                        aria-pressed={pulsingGroupIds.has(group.id)}
                        disabled={!group.enabled || !group.genes.some((gene) => gene.enabled)}
                        title={`${pulsingGroupIds.has(group.id) ? "Stop pulsing" : "Pulse"} ${group.name}`}
                        onClick={() => onPulse(group.id)}
                      ><ToolIcon name="pulse" /></button>
                      <button
                        type="button"
                        className="eye-button"
                        aria-label={`${group.enabled ? "Hide" : "Show"} ${group.name}`}
                        aria-pressed={group.enabled}
                        title={`${group.enabled ? "Hide" : "Show"} ${group.name}`}
                        onClick={() => updateGroup(group.id, { enabled: !group.enabled })}
                      >
                        <EyeIcon visible={group.enabled} />
                      </button>
                    </div>
                    {genesShown && (
                      <div className="transcript-gene-chips">
                        {group.genes.map((gene) => (
                          <span className={gene.enabled ? "" : "disabled"} key={gene.name}>
                            <strong>{gene.name}</strong>
                            <small title={overlay.depth ? "Field total across all depths" : undefined}>{gene.count.toLocaleString()}</small>
                            <button
                              type="button"
                              className="eye-button"
                              aria-label={`${gene.enabled ? "Hide" : "Show"} ${gene.name}`}
                              aria-pressed={gene.enabled}
                              title={`${gene.enabled ? "Hide" : "Show"} ${gene.name}`}
                              onClick={() => toggleGene(group.id, gene.name)}
                            ><EyeIcon visible={gene.enabled} /></button>
                          </span>
                        ))}
                        {group.genes.length === 0 && <em>No genes configured</em>}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="expression-prompt">Configure colours and genes to render transcripts.</p>
          )}
          {configureOpen && createPortal(
            <div className="overlay-drawer-dock">
              <section
                ref={configureModalRef}
                className="overlay-modal overlay-drawer"
                role="dialog"
                aria-modal="false"
                aria-labelledby={configureTitleId}
              >
                <header className="overlay-modal-header">
                  <div>
                    <h2 id={configureTitleId}>Configure transcripts</h2>
                    <small>{overlay.label}</small>
                  </div>
                  <button
                    ref={configureCloseRef}
                    type="button"
                    className="overlay-modal-close"
                    aria-label="Close transcript configuration"
                    title="Close"
                    onClick={() => setConfigureOpen(false)}
                  >
                    <svg viewBox="0 0 20 20" aria-hidden="true">
                      <path d="m4 4 12 12M16 4 4 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
                    </svg>
                  </button>
                </header>
                <div className="overlay-modal-body">
                  {panelControl}
                  <div className="overlay-group-heading">
                    <span>{groups.length} colours · {selectedGenes.length} genes</span>
                    <div>
                      {groups.length > 0 && (
                        <button
                          type="button"
                          onClick={() => {
                            onViewStateChange({ groups: [] });
                            onLayerChange({ visible: false });
                            setActiveGroupId(null);
                          }}
                        >Clear</button>
                      )}
                      <button type="button" onClick={addGroup}>Add colour</button>
                    </div>
                  </div>
                  <label className="expression-search">
                    <span>
                      {activeGroup
                        ? `Add gene to ${activeGroup.name}`
                        : "Add a colour before searching"}
                    </span>
                    <input
                      className="pt-input"
                      type="search"
                      value={query}
                      autoComplete="off"
                      disabled={!activeGroup || selectedGenes.length >= MAX_OVERLAY_GENES}
                      placeholder={selectedGenes.length >= MAX_OVERLAY_GENES ? "64 gene maximum" : "Search genes"}
                      onChange={(event) => setQuery(event.target.value)}
                    />
                  </label>
                  <div className="expression-search-status" role="status">
                    {search.phase === "searching" ? "Searching..." : search.error}
                  </div>
                  {results.length > 0 && (
                    <div className="expression-results" aria-label={`${overlay.label} gene search results`}>
                      {results.map((category) => (
                        <button type="button" key={category.name} onClick={() => selectCategory(category)}>
                          <span>{category.name}</span>
                          <small>{category.count.toLocaleString()} transcripts</small>
                        </button>
                      ))}
                    </div>
                  )}
                  <div className="transcript-color-groups transcript-config-groups">
                    {groups.map((group, index) => (
                      <section
                        className={`transcript-color-group ${group.id === activeGroup?.id ? "active" : ""}`}
                        key={group.id}
                        onClick={() => setActiveGroupId(group.id)}
                      >
                        <div className="transcript-color-group-header">
                          <i className="transcript-color-preview" style={{ backgroundColor: group.color }} />
                          <input
                            className="pt-input transcript-color-name"
                            value={group.name}
                            maxLength={80}
                            aria-label={`Name for colour ${index + 1}`}
                            onClick={(event) => event.stopPropagation()}
                            onChange={(event) => updateGroup(group.id, { name: event.target.value })}
                            onBlur={(event) => updateGroup(group.id, {
                              name: event.target.value.trim() || `Colour ${index + 1}`
                            })}
                          />
                          <button
                            type="button"
                            aria-pressed={group.id === activeGroup?.id}
                            onClick={(event) => {
                              event.stopPropagation();
                              setActiveGroupId(group.id);
                            }}
                          >Add genes here</button>
                          <button
                            type="button"
                            disabled={index === 0}
                            aria-label={`Move ${group.name} up`}
                            onClick={(event) => { event.stopPropagation(); moveGroup(group.id, -1); }}
                          >Up</button>
                          <button
                            type="button"
                            disabled={index === groups.length - 1}
                            aria-label={`Move ${group.name} down`}
                            onClick={(event) => { event.stopPropagation(); moveGroup(group.id, 1); }}
                          >Down</button>
                          <button
                            type="button"
                            aria-label={`Remove ${group.name}`}
                            onClick={(event) => { event.stopPropagation(); removeGroup(group.id); }}
                          >Remove</button>
                        </div>
                        <div className="annotation-palette" aria-label={`Palette for colour ${index + 1}`}>
                          {ANNOTATION_PALETTE.map((color) => (
                            <button
                              type="button"
                              key={color}
                              className={group.color.toLowerCase() === color ? "selected" : ""}
                              style={{ backgroundColor: color }}
                              aria-label={`Use ${color} for colour ${index + 1}`}
                              aria-pressed={group.color.toLowerCase() === color}
                              disabled={Boolean(annotationColorSpec && cellTypeChoices(annotationColorSpec).includes(group.name))}
                              title={annotationColorSpec && cellTypeChoices(annotationColorSpec).includes(group.name)
                                ? `${group.name} uses its annotation colour`
                                : undefined}
                              onClick={(event) => {
                                event.stopPropagation();
                                updateGroup(group.id, { color });
                              }}
                            />
                          ))}
                        </div>
                        <label className="overlay-dot-size">
                          <span>Default size</span>
                          <input
                            type="range"
                            min="1"
                            max="10"
                            step="0.5"
                            value={group.size}
                            aria-label={`Default dot size for ${group.name}`}
                            onChange={(event) => updateGroup(group.id, { size: Number(event.target.value) })}
                          />
                          <output>{group.size}×</output>
                        </label>
                        <div className="transcript-gene-settings">
                          {group.genes.map((gene) => (
                            <div key={gene.name}>
                              <strong>{gene.name}</strong>
                              <small>{gene.count.toLocaleString()}</small>
                              <label>
                                <span>Size</span>
                                <input
                                  type="range"
                                  min="1"
                                  max="10"
                                  step="0.5"
                                  value={gene.size}
                                  aria-label={`Dot size for ${gene.name}`}
                                  onChange={(event) => updateGene(
                                    group.id,
                                    gene.name,
                                    { size: Number(event.target.value) }
                                  )}
                                />
                                <output>{gene.size}×</output>
                              </label>
                              <button
                                type="button"
                                aria-label={`Remove ${gene.name}`}
                                onClick={(event) => {
                                  event.stopPropagation();
                                  removeGene(group.id, gene.name);
                                }}
                              >Remove</button>
                            </div>
                          ))}
                        </div>
                      </section>
                    ))}
                  </div>
                </div>
              </section>
            </div>,
            configureButtonRef.current?.closest(".workbench") ?? document.body
          )}
        </div>
      )}
    </div>
  );
}

/** Colours for genes shown together: bright enough on H&E, told apart from each other. */
export const GENE_COLORS = ["#00e676", "#2979ff", "#ffea00", "#ff1744", "#00e5ff", "#ff9100", "#d500f9", "#ffffff", "#76ff03", "#f50057"];

export function ExpressionControl({
  expression,
  label,
  setting,
  viewState,
  onLayerChange,
  onViewStateChange,
  onRemove,
  otherColors = [],
  foldWhenHidden = false
}: {
  expression: ExpressionLayerSpec;
  /** the layer's name, when it is not the expression's own (an added layer) */
  label?: string;
  setting?: { visible: boolean; opacity: number };
  viewState?: ExpressionViewState;
  onLayerChange: (change: Partial<{ visible: boolean; opacity: number }>) => void;
  onViewStateChange: (change: Partial<ExpressionViewState>) => void;
  /** takes an added layer out */
  onRemove?: () => void;
  /** colours the other expression layers use: a new gene takes another */
  otherColors?: string[];
  /** the genes and the gene box only while the layer is shown (Studio) */
  foldWhenHidden?: boolean;
}) {
  const [setFormOpen, setSetFormOpen] = useState(false);
  const [setNote, setSetNote] = useState<string | null>(null);
  const genes = viewState?.genes ?? [];
  const canSet = Boolean(expression.resolve_url && expression.set_histogram_url);

  function nextColor(): string {
    const own = new Set(genes.map((gene) => gene.color));
    const used = new Set([...own, ...otherColors]);
    return GENE_COLORS.find((candidate) => !used.has(candidate))
      ?? GENE_COLORS.find((candidate) => !own.has(candidate))
      ?? GENE_COLORS[genes.length % GENE_COLORS.length];
  }

  // a new gene or set goes on top
  function addFeature(feature: ExpressionFeature): void {
    onLayerChange({ visible: true });
    if (genes.some((gene) => !gene.set && gene.feature.feature_index === feature.feature_index)) return;
    onViewStateChange({
      genes: [{ feature, color: nextColor(), vmin: shortNumber(feature.default_vmin), vmax: shortNumber(feature.default_vmax) }, ...genes]
    });
  }

  function addSet(name: string, features: ExpressionFeature[], range: [number, number], missing: string[]): void {
    onLayerChange({ visible: true });
    setSetFormOpen(false);
    setSetNote(missing.length ? `${name}: not in this layer, left out: ${missing.join(", ")}` : null);
    onViewStateChange({
      genes: [{
        feature: features[0],
        set: { name, features },
        color: nextColor(),
        vmin: shortNumber(range[0]),
        vmax: shortNumber(range[1])
      }, ...genes]
    });
  }

  function updateGene(index: number, change: Partial<ExpressionGene>): void {
    onViewStateChange({ genes: genes.map((gene, at) => (at === index ? { ...gene, ...change } : gene)) });
  }

  function removeGene(index: number): void {
    onViewStateChange({ genes: genes.filter((_, at) => at !== index) });
  }

  const keys = geneKeys(genes);
  return (
    <div className="expression-control">
      <LayerControl
        label={label ?? expression.label}
        detail={
          expression.available && expression.normalization
            ? expression.normalization.method === "log1p_count"
              ? `log1p ${expression.normalization.layer} per bin`
              : `log1p ${expression.normalization.layer}, target ${(expression.normalization.target_sum ?? 0).toLocaleString()}`
            : "Unavailable"
        }
        color="#ad5f74"
        disabled={!expression.available}
        setting={setting}
        onChange={onLayerChange}
        onRemove={onRemove}
      />
      {expression.available && (!foldWhenHidden || setting?.visible) && (
        <div className="expression-body">
          {expression.diagnostics.map((diagnostic) => (
            <p className="expression-diagnostic" key={diagnostic}>{diagnostic}</p>
          ))}
          <div className="expression-add">
            <GeneCombobox
              searchUrl={expression.search_url}
              label={`Add a gene to ${label ?? expression.label}`}
              placeholder="Add a gene…"
              taken={genes.filter((gene) => !gene.set).map((gene) => gene.feature.feature_index)}
              disabled={genes.length >= 12}
              onPick={addFeature}
              onPasteList={canSet ? () => setSetFormOpen(true) : undefined}
            />
            {canSet && !setFormOpen && (
              <button
                type="button"
                className="marker-set-open"
                title="Several genes as one colour: their mean in each bin"
                onClick={() => setSetFormOpen(true)}
              ><i className="bi bi-collection" aria-hidden="true" />Set</button>
            )}
          </div>
          {canSet && setFormOpen && (
            <MarkerSetForm
              searchUrl={expression.search_url}
              resolveUrl={expression.resolve_url!}
              histogramUrl={expression.set_histogram_url!}
              onAdd={addSet}
              onCancel={() => setSetFormOpen(false)}
            />
          )}
          {setNote && <p className="expression-prompt marker-set-message">{setNote}</p>}
          {genes.length > 0 ? (
            <div className="expression-genes" aria-label={`${expression.label} genes shown`}>
              <LayerList
                order={keys}
                label="Genes, top first"
                labelOf={(key) => {
                  const gene = genes[keys.indexOf(key)];
                  return gene ? geneName(gene) : key;
                }}
                render={(key) => {
                  const index = keys.indexOf(key);
                  const gene = genes[index];
                  return (
                    <ExpressionGeneRow
                      gene={gene}
                      searchUrl={expression.search_url}
                      resolveUrl={expression.resolve_url ?? null}
                      setHistogramUrl={expression.set_histogram_url ?? null}
                      histogramUrl={
                        gene.set
                          ? expression.set_histogram_url?.replace("{features}", channelIndices(gene)) ?? null
                          : expression.histogram_url
                            ? expression.histogram_url.replace("{feature_index}", String(gene.feature.feature_index))
                            : null
                      }
                      onChange={(change) => updateGene(index, change)}
                      onRemove={() => removeGene(index)}
                    />
                  );
                }}
                onMove={(key, to) => {
                  const from = keys.indexOf(key);
                  const moved = genes.filter((_, at) => at !== from);
                  moved.splice(Math.max(0, Math.min(genes.length - 1, to)), 0, genes[from]);
                  onViewStateChange({ genes: moved });
                }}
              />
            </div>
          ) : (
            <p className="expression-prompt">Add genes, or a marker set, to show them, each in its own colour.</p>
          )}
        </div>
      )}
    </div>
  );
}

/** A gene's or marker set's key in the layer's list: a set by its name, so that changing its
 * genes keeps its row (and its open settings). */
function geneKey(gene: ExpressionGene): string {
  return gene.set ? `set:${gene.set.name}` : `gene:${gene.feature.feature_index}`;
}

/** The keys of a layer's genes, made unique (two sets may share a name). */
function geneKeys(genes: ExpressionGene[]): string[] {
  const seen = new Map<string, number>();
  return genes.map((gene) => {
    const key = geneKey(gene);
    const n = (seen.get(key) ?? 0) + 1;
    seen.set(key, n);
    return n === 1 ? key : `${key}#${n}`;
  });
}

function geneName(gene: ExpressionGene): string {
  return gene.set ? gene.set.name : gene.feature.feature_symbol ?? gene.feature.feature_id;
}

/** A value of a gene's range, as people read it: two decimals at most. */
function shortNumber(value: number): string {
  return String(Number(value.toFixed(2)));
}

/** One gene of the expression layer: its colour, name and range; the range's slider, with the
 * gene's histogram behind it, folds out. */
function ExpressionGeneRow({
  gene,
  histogramUrl,
  searchUrl,
  resolveUrl,
  setHistogramUrl,
  onChange,
  onRemove
}: {
  gene: ExpressionGene;
  histogramUrl: string | null;
  searchUrl: string | null;
  resolveUrl: string | null;
  /** a marker set's histogram, {features} its genes' indices joined by '+' */
  setHistogramUrl: string | null;
  onChange: (change: Partial<ExpressionGene>) => void;
  onRemove: () => void;
}) {
  const [open, setOpen] = useState(false);
  const histogram = useHistogram(open ? histogramUrl : null);
  const name = geneName(gene);
  const members = gene.set?.features.map((feature) => feature.feature_symbol ?? feature.feature_id);
  const lo = Number(gene.vmin);
  const hi = Number(gene.vmax);
  const valid = Number.isFinite(lo) && Number.isFinite(hi) && hi > lo;
  const size = gene.size ?? 1;
  return (
    <div className={`expression-gene-item gene-compact${open ? " open" : ""}${gene.hidden ? " gene-hidden" : ""}`}>
      <div className="expression-gene gene-row">
        <input
          type="color"
          className="gene-swatch"
          value={gene.color}
          aria-label={`Colour of ${name}`}
          onChange={(event) => onChange({ color: event.target.value })}
        />
        <span className="gene-name" title={members ? `${name}: ${members.join(", ")}` : gene.feature.feature_id}>
          {name}
          {members && <small className="gene-count">{members.length}</small>}
          {!valid && <small className="gene-invalid">range?</small>}
        </span>
        <button
          type="button"
          className="expression-gene-eye"
          aria-label={`${gene.hidden ? "Show" : "Hide"} ${name}`}
          aria-pressed={!gene.hidden}
          title={`${gene.hidden ? "Show" : "Hide"} ${name}`}
          onClick={() => onChange({ hidden: !gene.hidden })}
        ><EyeIcon visible={!gene.hidden} /></button>
        <button
          type="button"
          className="gene-more"
          aria-expanded={open}
          aria-label={`${open ? "Close" : "Open"} the settings of ${name}`}
          title={members ? "Genes, range and size" : "Range and size"}
          onClick={() => setOpen((value) => !value)}
        ><Caret open={open} /></button>
      </div>
      {open && (
        <div className="gene-details">
          {gene.set && (
            <SetGenes
              gene={gene}
              searchUrl={searchUrl}
              resolveUrl={resolveUrl}
              setHistogramUrl={setHistogramUrl}
              onChange={onChange}
            />
          )}
          <ExpressionRange
            value={valid ? [lo, hi] : [0, Math.max(gene.feature.default_vmax, 1e-6)]}
            histogram={histogram}
            color={gene.color}
            onChange={([low, high]) => onChange({ vmin: String(low), vmax: String(high) })}
          />
          <label className="expression-gene-size-control" title="The squares, as large as a bin at ×1">
            <span>Size</span>
            <input
              type="range"
              min={0.25}
              max={3}
              step={0.05}
              value={size}
              aria-label={`Size of ${name}`}
              onChange={(event) => onChange({ size: Number(event.target.value) })}
              onDoubleClick={() => onChange({ size: 1 })}
            />
            <output>×{size.toFixed(2)}</output>
          </label>
          <button type="button" className="gene-remove" onClick={onRemove}>
            Remove {gene.set ? "set" : "gene"}
          </button>
        </div>
      )}
    </div>
  );
}

/** A marker set's genes, each taken out by its ×, more added by name or a pasted list; the
 * set's range starts again at its new default (its 99th percentile) when they change. */
function SetGenes({
  gene,
  searchUrl,
  resolveUrl,
  setHistogramUrl,
  onChange
}: {
  gene: ExpressionGene;
  searchUrl: string | null;
  resolveUrl: string | null;
  setHistogramUrl: string | null;
  onChange: (change: Partial<ExpressionGene>) => void;
}) {
  const [note, setNote] = useState<string | null>(null);
  const features = gene.set?.features ?? [];

  async function change(next: ExpressionFeature[]): Promise<void> {
    if (!gene.set || next.length === 0) return;
    let range: [string, string] = [gene.vmin, gene.vmax];
    if (setHistogramUrl) {
      const indices = next.map((feature) => feature.feature_index).join("+");
      const histogram = await fetch(setHistogramUrl.replace("{features}", indices), { headers: { Accept: "application/json" } })
        .then((reply) => (reply.ok ? reply.json() : null))
        .catch(() => null) as { default_vmin?: number; default_vmax?: number } | null;
      if (histogram?.default_vmax !== undefined) {
        range = [shortNumber(histogram.default_vmin ?? 0), shortNumber(histogram.default_vmax)];
      }
    }
    onChange({ feature: next[0], set: { name: gene.set.name, features: next }, vmin: range[0], vmax: range[1] });
  }

  function add(more: ExpressionFeature[]): void {
    const next = [...features];
    for (const feature of more) {
      if (!next.some((other) => other.feature_index === feature.feature_index)) next.push(feature);
    }
    if (next.length !== features.length) void change(next);
  }

  async function paste(text: string): Promise<void> {
    if (!resolveUrl) return;
    const url = new URL(resolveUrl, window.location.href);
    url.searchParams.set("names", text);
    const reply = await fetch(url, { headers: { Accept: "application/json" } }).catch(() => null);
    if (!reply?.ok) {
      setNote("Could not read the genes");
      return;
    }
    const resolved = (await reply.json()) as { features: ExpressionFeature[]; missing: string[] };
    setNote(resolved.missing.length ? `Not in this layer: ${resolved.missing.join(", ")}` : null);
    add(resolved.features);
  }

  return (
    <div className="set-genes">
      <div className="marker-set-chips" aria-label={`Genes of ${gene.set?.name}`}>
        {features.map((feature) => {
          const symbol = feature.feature_symbol ?? feature.feature_id;
          return (
            <span className="marker-set-chip" key={feature.feature_index}>
              {symbol}
              {features.length > 1 && (
                <button
                  type="button"
                  aria-label={`Take ${symbol} out of ${gene.set?.name}`}
                  onClick={() => void change(features.filter((other) => other.feature_index !== feature.feature_index))}
                >×</button>
              )}
            </span>
          );
        })}
      </div>
      <GeneCombobox
        searchUrl={searchUrl}
        label={`Add a gene to ${gene.set?.name}`}
        placeholder="Add a gene, or paste a list…"
        taken={features.map((feature) => feature.feature_index)}
        onPick={(feature) => add([feature])}
        onPasteList={resolveUrl ? (text) => void paste(text) : undefined}
      />
      {note && <p className="marker-set-message" role="status">{note}</p>}
    </div>
  );
}

export function LayerControl({
  label,
  detail,
  color,
  disabled = false,
  active = false,
  setting,
  onActivate,
  onChange,
  onRemove
}: {
  label: string;
  detail: string;
  color: string;
  disabled?: boolean;
  active?: boolean;
  setting?: { visible: boolean; opacity: number };
  onActivate?: () => void;
  onChange: (change: Partial<{ visible: boolean; opacity: number }>) => void;
  /** a layer that can be taken out (one added) */
  onRemove?: () => void;
}) {
  const visible = setting?.visible ?? false;
  const opacity = setting?.opacity ?? 1;
  const [expanded, setExpanded] = useState(false);
  return (
    <div className={`layer-control ${active ? "active" : ""} ${disabled ? "disabled" : ""}${onRemove ? " removable" : ""}`}>
      <div className="layer-main">
        <label className="visibility-toggle" title={visible ? "Hide layer" : "Show layer"}>
          <input
            type="checkbox"
            aria-label={`${visible ? "Hide" : "Show"} ${label}`}
            checked={visible}
            disabled={disabled}
            onChange={(event) => onChange({ visible: event.target.checked })}
          />
          <span />
        </label>
        <button className="layer-identity" onClick={onActivate} disabled={!onActivate} title={label}>
          <i style={{ backgroundColor: color }} />
          <span><strong>{label}</strong><small>{detail}{opacity < 1 ? ` · ${Math.round(opacity * 100)}%` : ""}</small></span>
        </button>
        <button
          type="button"
          className="layer-expand"
          aria-expanded={expanded}
          aria-label={`${expanded ? "Hide" : "Show"} opacity for ${label}`}
          title="Opacity"
          disabled={disabled}
          onClick={() => setExpanded(!expanded)}
        ><Caret open={expanded} /></button>
        {onRemove && (
          <button
            type="button"
            className="layer-remove"
            aria-label={`Remove the layer ${label}`}
            title="Remove this layer"
            onClick={onRemove}
          ><i className="bi bi-x-lg" aria-hidden="true" /></button>
        )}
      </div>
      {expanded && (
        <label className="opacity-control">
          <span>Opacity</span>
          <input
            type="range"
            aria-label={`Opacity for ${label}`}
            min="0"
            max="1"
            step="0.05"
            value={opacity}
            disabled={disabled}
            onChange={(event) => onChange({ opacity: Number(event.target.value) })}
          />
          <output>{Math.round(opacity * 100)}</output>
        </label>
      )}
    </div>
  );
}

export interface ProfileClassRow {
  key: string;
  label: string;
  color: string;
  count: number;
  // Nuclei are drawn as dashed outlines rather than filled shapes.
  outline?: boolean;
}

function toggled(set: ReadonlySet<string>, key: string): Set<string> {
  const next = new Set(set);
  if (!next.delete(key)) next.add(key);
  return next;
}

function without(set: ReadonlySet<string>, key: string): Set<string> {
  const next = new Set(set);
  next.delete(key);
  return next;
}

/** Per cell type (and for nuclei and empty regions): highlight it, show only it, or hide it on the map. */
export function ProfileClassLegend({ rows, view, onChange }: {
  rows: ProfileClassRow[];
  view: ProfileClassView;
  onChange: (view: ProfileClassView) => void;
}) {
  const filtered = view.hidden.size > 0 || view.highlighted.size > 0;
  return (
    <div className="expression-body">
      <div className="overlay-group-heading">
        <span>{view.highlighted.size > 0 ? `${view.highlighted.size} highlighted` : "Click a class to highlight it"}{view.hidden.size > 0 ? ` · ${view.hidden.size} hidden` : ""}</span>
        <div>
          {filtered && <button type="button" onClick={() => onChange(DEFAULT_PROFILE_CLASS_VIEW)}>Show all</button>}
        </div>
      </div>
      <div className="transcript-legend cell-class-legend" aria-label="Cell classes">
        {rows.map((row) => {
          const hidden = view.hidden.has(row.key);
          const highlighted = view.highlighted.has(row.key);
          const only = highlighted && view.highlighted.size === 1;
          return (
            <div className={`transcript-legend-row ${hidden || row.count === 0 ? "disabled" : ""} ${highlighted ? "highlighted" : ""}`} key={row.key}>
              <div className="transcript-legend-main">
                <button
                  type="button"
                  className="transcript-legend-name"
                  aria-pressed={only}
                  title={only ? "Stop highlighting" : `Highlight only ${row.label}`}
                  onClick={() => onChange({
                    hidden: without(view.hidden, row.key),
                    highlighted: only ? new Set() : new Set([row.key])
                  })}
                >
                  <i className={row.outline ? "outline" : ""} style={row.outline ? { borderColor: row.color } : { backgroundColor: row.color }} />
                  <span>{row.label}</span>
                  <small>{row.count.toLocaleString()}</small>
                </button>
                <button
                  type="button"
                  className={`eye-button pulse-button ${highlighted ? "active" : ""}`}
                  aria-label={`${highlighted ? "Stop highlighting" : "Also highlight"} ${row.label}`}
                  aria-pressed={highlighted}
                  title={`${highlighted ? "Stop highlighting" : "Also highlight"} ${row.label}`}
                  onClick={() => onChange({ hidden: without(view.hidden, row.key), highlighted: toggled(view.highlighted, row.key) })}
                ><ToolIcon name="focus" /></button>
                <button
                  type="button"
                  className="eye-button"
                  aria-label={`${hidden ? "Show" : "Hide"} ${row.label}`}
                  aria-pressed={!hidden}
                  title={`${hidden ? "Show" : "Hide"} ${row.label}`}
                  onClick={() => onChange({ hidden: toggled(view.hidden, row.key), highlighted: without(view.highlighted, row.key) })}
                ><EyeIcon visible={!hidden} /></button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/** A marker set: a name and its genes, each typed with suggestions or a list pasted at once. */
function MarkerSetForm({
  searchUrl,
  resolveUrl,
  histogramUrl,
  onAdd,
  onCancel
}: {
  searchUrl: string;
  resolveUrl: string;
  histogramUrl: string;
  onAdd: (name: string, features: ExpressionFeature[], range: [number, number], missing: string[]) => void;
  onCancel: () => void;
}) {
  const [name, setName] = useState("");
  const [features, setFeatures] = useState<ExpressionFeature[]>([]);
  const [missing, setMissing] = useState<string[]>([]);
  const [state, setState] = useState<{ busy: boolean; message: string | null }>({ busy: false, message: null });

  function addAll(more: ExpressionFeature[]): void {
    setFeatures((current) => [
      ...current,
      ...more.filter((feature, at) =>
        !current.some((other) => other.feature_index === feature.feature_index) &&
        more.findIndex((other) => other.feature_index === feature.feature_index) === at)
    ]);
  }

  async function paste(text: string): Promise<void> {
    setState({ busy: true, message: null });
    try {
      const url = new URL(resolveUrl, window.location.href);
      url.searchParams.set("names", text);
      const response = await fetch(url, { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error((await response.json().catch(() => null))?.error?.message ?? `${response.status}`);
      const resolved = (await response.json()) as { features: ExpressionFeature[]; missing: string[] };
      addAll(resolved.features);
      setMissing((current) => [...new Set([...current, ...resolved.missing])]);
      setState({ busy: false, message: null });
    } catch (error) {
      setState({ busy: false, message: `Could not read the genes: ${error instanceof Error ? error.message : String(error)}` });
    }
  }

  async function submit(): Promise<void> {
    if (features.length === 0) return;
    setState({ busy: true, message: null });
    const indices = features.map((feature) => feature.feature_index).join("+");
    const histogram = await fetch(histogramUrl.replace("{features}", indices), { headers: { Accept: "application/json" } })
      .then((reply) => (reply.ok ? reply.json() : null))
      .catch(() => null) as { default_vmin?: number; default_vmax?: number } | null;
    const title = name.trim() || features.slice(0, 3).map((feature) => feature.feature_symbol ?? feature.feature_id).join(" + ");
    onAdd(title, features, [histogram?.default_vmin ?? 0, histogram?.default_vmax ?? 1], missing);
  }

  return (
    <form
      className="marker-set-form"
      onSubmit={(event) => {
        event.preventDefault();
        void submit();
      }}
    >
      <input
        className="pt-input"
        value={name}
        placeholder="Name (e.g. Kupffer cells)"
        aria-label="Name of the marker set"
        onChange={(event) => setName(event.target.value)}
      />
      {features.length > 0 && (
        <div className="marker-set-chips" aria-label="Genes of the set">
          {features.map((feature) => {
            const gene = feature.feature_symbol ?? feature.feature_id;
            return (
              <span className="marker-set-chip" key={feature.feature_index}>
                {gene}
                <button
                  type="button"
                  aria-label={`Take ${gene} out of the set`}
                  onClick={() => setFeatures((current) => current.filter((other) => other.feature_index !== feature.feature_index))}
                >×</button>
              </span>
            );
          })}
        </div>
      )}
      <GeneCombobox
        searchUrl={searchUrl}
        label="Genes of the marker set"
        placeholder={features.length ? "Another gene…" : "A gene, or paste a list…"}
        taken={features.map((feature) => feature.feature_index)}
        onPick={(feature) => addAll([feature])}
        onPasteList={(text) => void paste(text)}
      />
      {missing.length > 0 && (
        <p className="marker-set-message" role="status">Not in this layer: {missing.join(", ")}</p>
      )}
      {state.message && <p className="marker-set-message" role="status">{state.message}</p>}
      <div className="marker-set-actions">
        <button type="button" className="pt-button" onClick={onCancel}>Cancel</button>
        <button type="submit" className="pt-button pt-button-primary" disabled={state.busy || features.length === 0}>
          {state.busy ? "Reading…" : `Add set${features.length ? ` of ${features.length}` : ""}`}
        </button>
      </div>
    </form>
  );
}
