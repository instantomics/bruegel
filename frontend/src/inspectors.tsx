import { useEffect,useState } from "react";
import {
cellTypeChoices,
cellTypeColor,missingRequiredFields
} from "./displayColors";
import { Button,Notice } from "./ui";
import {
type DrawingPreferences
} from "./viewPreferences";
import type {
AnnotationValue,AnnotationField,ProfileDisplayMode,
ProfileAnnotationKind,
ProfileLineWeight,SelectedAnnotation
} from "./types";
import { AnnotationMode,GroupDocument,DIRECT_TYPE_KEYS,cellTypeShortcut,needsType } from "./workbenchModel";

export function ProfileInspector({
  document,
  selections,
  focused,
  nextPrimary,
  drawingMode,
  displayMode,
  lineWeight,
  searchRef,
  emptyRegionTypes,
  emptyRegionType,
  nucleusProposalsAvailable,
  nucleusProposalPending,
  selectedProposalCount,
  proposalCount,
  nucleusProposalMessage,
  nucleusProposalError,
  onPrimary,
  onToggleCandidate,
  onClearCandidates,
  onKind,
  onEmptyRegionType,
  onDisplayMode,
  onLineWeight,
  drawing,
  onDrawing,
  onLocate,
  onClear,
  onAddSelectedNuclei,
  onAddVisibleNuclei,
  onAddAllNuclei,
  onNextUntyped
}: {
  document: GroupDocument;
  selections: SelectedAnnotation[];
  focused: SelectedAnnotation | null;
  nextPrimary: string | null;
  drawingMode: AnnotationMode | null;
  displayMode: ProfileDisplayMode;
  lineWeight: ProfileLineWeight;
  searchRef: React.RefObject<HTMLInputElement | null>;
  emptyRegionTypes: string[];
  emptyRegionType: string | null;
  nucleusProposalsAvailable: boolean;
  nucleusProposalPending: boolean;
  selectedProposalCount: number;
  proposalCount: number;
  nucleusProposalMessage: string | null;
  nucleusProposalError: boolean;
  onPrimary: (value: string | null) => void;
  onToggleCandidate: (value: string) => void;
  onClearCandidates: () => void;
  onKind: (kind: ProfileAnnotationKind) => void;
  onEmptyRegionType: (value: string) => void;
  onDisplayMode: (mode: ProfileDisplayMode) => void;
  onLineWeight: (weight: ProfileLineWeight) => void;
  drawing: DrawingPreferences;
  onDrawing: (preferences: DrawingPreferences) => void;
  onLocate: () => void;
  onClear: () => void;
  onAddSelectedNuclei: () => void;
  onAddVisibleNuclei: () => void;
  onAddAllNuclei: () => void;
  onNextUntyped: () => void;
}) {
  const [query, setQuery] = useState("");
  const [activeResult, setActiveResult] = useState(0);
  const choices = cellTypeChoices(document.spec);
  const normalizedQuery = query.trim().toLowerCase();
  const visibleChoices = choices.filter((choice) => choice.toLowerCase().includes(normalizedQuery));
  const profileSelections = selections.filter((item) => item.groupId === document.spec.group_id);
  const cells = profileSelections.filter((item) => item.properties.annotation_kind === "Cell");
  const nuclei = profileSelections.filter((item) => item.properties.annotation_kind === "Nucleus");
  const emptyRegions = profileSelections.filter((item) => item.properties.annotation_kind === "Empty");
  const typeRegions = profileSelections.filter((item) => item.properties.annotation_kind === "Type region");
  const supportsTypeRegions = document.spec.fields.some((field) => field.name === "annotation_kind" && field.choices?.includes("Type region"));
  const standaloneNuclei = nuclei.filter((item) => !item.properties.parent_cell_id);
  const classifiableUnits = [...cells, ...standaloneNuclei, ...typeRegions];
  const unclassified = profileSelections.filter((item) =>
    !["Cell", "Nucleus", "Empty", "Type region"].includes(String(item.properties.annotation_kind ?? ""))
  );
  const contextProperties = profileSelections.length > 0
    ? profileSelections.map((item) => item.properties)
    : document.payload.geojson.features.map((item) => (item.properties ?? {}) as Record<string, AnnotationValue>);
  const contextCells = contextProperties.filter((item) => item.annotation_kind === "Cell");
  const contextNuclei = contextProperties.filter((item) => item.annotation_kind === "Nucleus");
  const contextEmpty = contextProperties.filter((item) => item.annotation_kind === "Empty");
  const contextRegions = contextProperties.filter((item) => item.annotation_kind === "Type region");
  const contextStandalone = contextNuclei.filter((item) => !item.parent_cell_id);
  const classifiable = profileSelections.length === 0
    ? selectedProposalCount === 0
    : classifiableUnits.length > 0;
  const primaryValues = new Set(classifiableUnits.map((item) => item.properties.cell_type ?? null));
  const currentPrimary = profileSelections.length === 0
    ? nextPrimary
    : primaryValues.size === 1
      ? [...primaryValues][0]
      : undefined;
  const candidateSets = classifiableUnits.map((item) => new Set(
    Array.isArray(item.properties.cell_type_candidates)
      ? item.properties.cell_type_candidates.filter((value): value is string => typeof value === "string")
      : []
  ));
  const incompleteCells = document.payload.geojson.features.filter((feature) => needsType(feature.properties ?? {}));
  const selectedIds = new Set(profileSelections.map((item) => item.id));
  const diagnostics = document.payload.diagnostics.filter((item) =>
    selectedIds.size === 0 || selectedIds.has(item.nucleus_id) || item.containing_cell_ids.some((id) => selectedIds.has(id))
  );
  const target = profileSelections.length === 0
    ? selectedProposalCount > 0
      ? `${selectedProposalCount} Cellpose ${selectedProposalCount === 1 ? "proposal" : "proposals"}`
      : "Next annotation"
    : typeRegions.length > 0
      ? `${cells.length ? `${cells.length} cells · ` : ""}${typeRegions.length} ${typeRegions.length === 1 ? "region" : "regions"}`
    : classifiableUnits.length > 0
      ? `${classifiableUnits.length} biological ${classifiableUnits.length === 1 ? "unit" : "units"}${standaloneNuclei.length ? ` · ${standaloneNuclei.length} nucleus-only` : ""}`
      : emptyRegions.length > 0
          ? `${emptyRegions.length} empty ${emptyRegions.length === 1 ? "region" : "regions"}`
          : `${unclassified.length} unclassified ${unclassified.length === 1 ? "polygon" : "polygons"}`;

  function handleSearchKey(event: React.KeyboardEvent<HTMLInputElement>): void {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const direction = event.key === "ArrowDown" ? 1 : -1;
      setActiveResult((index) => (index + direction + visibleChoices.length) % Math.max(1, visibleChoices.length));
    } else if (event.key === "Enter" && visibleChoices[activeResult] && classifiable) {
      event.preventDefault();
      onPrimary(visibleChoices[activeResult]);
    }
  }

  useEffect(() => setActiveResult(0), [query]);

  const proposalActions = (
    <div className="nucleus-proposal-action">
      <div>
        <Button
          tone="primary"
          disabled={selectedProposalCount === 0 || nucleusProposalPending}
          onClick={onAddSelectedNuclei}
        >
          {nucleusProposalPending
            ? "Transferring..."
            : `Transfer selected${selectedProposalCount ? ` (${selectedProposalCount})` : ""}`}
        </Button>
        <Button
          disabled={!nucleusProposalsAvailable || nucleusProposalPending}
          onClick={onAddVisibleNuclei}
        >
          Transfer visible safe
        </Button>
        <Button
          disabled={!nucleusProposalsAvailable || nucleusProposalPending}
          onClick={onAddAllNuclei}
        >
          Transfer all safe{proposalCount ? ` (${proposalCount})` : ""}
        </Button>
      </div>
      {nucleusProposalsAvailable && (
        <small>Safe transfer skips occupied cells, empty regions, and nuclei with at least 50% overlap.</small>
      )}
      {!nucleusProposalsAvailable && <small>No Cellpose proposals are available yet.</small>}
      {nucleusProposalMessage && (
        <small className={nucleusProposalError ? "warning-text" : ""}>{nucleusProposalMessage}</small>
      )}
    </div>
  );

  return (
    <div className="profile-inspector">
      <section className="profile-target" aria-label="Classification target">
        <span>Target</span><strong>{target}</strong>
        {focused && (
          <div className="profile-kind-choice">
            <span>Change kind</span>
            <div className="profile-kind-buttons" role="group" aria-label="Change selected annotation kind">
              {(["Cell", "Nucleus", ...(emptyRegionTypes.length > 0 ? ["Empty"] : []), ...(supportsTypeRegions ? ["Type region"] : [])] as ProfileAnnotationKind[]).map((kind) =>
                <Button key={kind} active={focused.properties.annotation_kind === kind} disabled={!document.spec.editable || document.status === "conflict"} title={kind === "Type region" ? "Convert this outline to a typed region; keep its cell type" : kind === "Cell" ? "Convert this outline to an individual cell; keep its cell type" : `Convert this outline to ${kind.toLowerCase()}`} onClick={() => { if (focused.properties.annotation_kind !== kind) onKind(kind); }}>{kind === "Type region" ? "Region" : kind}</Button>
              )}
            </div>
            {["Cell", "Type region"].includes(String(focused.properties.annotation_kind)) && <small>Cell ↔ Region keeps the outline and cell type.</small>}
          </div>
        )}
      </section>

      {selectedProposalCount > 0 && (
        <section className="profile-proposal-review">
          <div className="profile-section-heading">
            <h3>Cellpose review</h3>
            <span>read-only evidence</span>
          </div>
          {proposalActions}
        </section>
      )}

      {selectedProposalCount === 0 && emptyRegionTypes.length > 0 && (emptyRegions.length > 0 || (profileSelections.length === 0 && drawingMode !== "type_region")) && (
        <section className="profile-empty-regions">
          <div className="profile-section-heading">
            <h3>Empty regions</h3>
            <span>non-cell area</span>
          </div>
          <label>
            <span>{emptyRegions.length > 0 ? "Selected subtype" : "Next subtype"}</span>
            <select
              className="pt-input"
              aria-label="Empty region subtype"
              value={
                emptyRegions.length === 1 && typeof emptyRegions[0].properties.empty_region_type === "string"
                  ? emptyRegions[0].properties.empty_region_type as string
                  : emptyRegionType ?? emptyRegionTypes[0]
              }
              onChange={(event) => onEmptyRegionType(event.target.value)}
            >
              {emptyRegionTypes.map((value) => <option value={value} key={value}>{value}</option>)}
            </select>
          </label>
        </section>
      )}

      {selectedProposalCount === 0 && <section className="profile-classification">
        <div className="profile-section-heading">
          <h3>Cell type</h3>
          <span><kbd>1</kbd>–<kbd>9</kbd> <kbd>0</kbd> <kbd>-</kbd> assign</span>
        </div>
        <input
          ref={searchRef}
          className="pt-input profile-type-search"
          type="search"
          value={query}
          placeholder="Search cell types (/)"
          aria-label="Search cell types"
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={handleSearchKey}
        />
        <div className="profile-type-list" role="listbox" aria-label="Cell types">
          {visibleChoices.map((choice, index) => {
            const choiceNumber = choices.indexOf(choice) + 1;
            const shortcut = DIRECT_TYPE_KEYS[choiceNumber - 1];
            const primary = currentPrimary === choice;
            const eligibleCandidates = classifiableUnits.flatMap((unit, unitIndex) =>
              unit.properties.cell_type === choice ? [] : [candidateSets[unitIndex]]
            );
            const candidateForAll = eligibleCandidates.length > 0 && eligibleCandidates.every((items) => items.has(choice));
            const candidateForSome = !candidateForAll && eligibleCandidates.some((items) => items.has(choice));
            return (
              <div className={`profile-type-row ${index === activeResult ? "active" : ""}`} key={choice}>
                <button
                  type="button"
                  className="profile-primary-choice"
                  disabled={!classifiable}
                  aria-selected={primary}
                  aria-keyshortcuts={shortcut}
                  onClick={() => onPrimary(choice)}
                >
                  <i style={{ backgroundColor: cellTypeColor(document.spec, choice) }} />
                  <strong title={choice}>{choice}</strong>
                  {primary && <b aria-label="Primary cell type">Primary</b>}
                  <kbd title={shortcut ? `Press ${shortcut}` : `Press T, ${choiceNumber}, Enter`}>{shortcut ?? `T${choiceNumber}`}</kbd>
                </button>
                <button
                  type="button"
                  className={`profile-candidate-toggle ${candidateForAll ? "checked" : candidateForSome ? "mixed" : ""}`}
                   disabled={classifiableUnits.length === 0 || eligibleCandidates.length === 0}
                  aria-label={`${candidateForAll ? "Remove" : "Add"} ${choice} candidate`}
                  aria-pressed={candidateForAll}
                  title="Toggle candidate (Shift+T, index, Enter)"
                  onClick={() => onToggleCandidate(choice)}
                >{candidateForAll ? "✓" : candidateForSome ? "−" : "+"}</button>
              </div>
            );
          })}
          {visibleChoices.length === 0 && <p>No matching cell types</p>}
        </div>
        <div className="profile-clear-types">
          <Button disabled={!classifiable} onClick={() => onPrimary(null)}>Clear primary</Button>
          <Button disabled={classifiableUnits.length === 0} onClick={onClearCandidates}>Clear candidates</Button>
        </div>
      </section>}

      <section className="profile-context">
        <h3>Context</h3>
        {selectedProposalCount === 0 && (nucleusProposalsAvailable || nucleusProposalPending || nucleusProposalMessage) && proposalActions}
        <dl>
          <div><dt>Pairing</dt><dd>{contextCells.length} cells · {contextNuclei.length - contextStandalone.length} paired nuclei · {contextStandalone.length} standalone · {contextEmpty.length} empty{contextRegions.length > 0 ? ` · ${contextRegions.length} regions` : ""}</dd></div>
          <div>
            <dt>Completeness</dt>
            <dd className={incompleteCells.length ? "warning-text" : ""}>
              {incompleteCells.length ? `${incompleteCells.length} annotations still need a type (untyped or Uncertain)` : "All annotations typed"}
              {incompleteCells.length > 0 && <button type="button" className="next-incomplete" onClick={onNextUntyped}>Next to type</button>}
            </dd>
          </div>
        </dl>
        {diagnostics.map((item) => (
          <Notice tone="warning" key={item.nucleus_id}>
            Nucleus {item.nucleus_id} overlaps {item.containing_cell_ids.length} cells by at least 80%; paired to {item.parent_cell_id}.
          </Notice>
        ))}
        <div className="profile-context-actions">
          <Button disabled={selections.length === 0} onClick={onLocate}>Locate</Button>
          <Button disabled={selections.length === 0} onClick={onClear}>Clear selection</Button>
        </div>
      </section>

      <section className="profile-display">
        <h3>Display</h3>
        <div className="profile-display-modes">
          {(["type", "uncertainty", "uniform"] as ProfileDisplayMode[]).map((mode) => (
            <Button key={mode} active={displayMode === mode} onClick={() => onDisplayMode(mode)}>
              {mode[0].toUpperCase() + mode.slice(1)}
            </Button>
          ))}
        </div>
        <div className="profile-line-weight" aria-label="Boundary weight">
          <span>Boundary weight</span>
          <Button active={lineWeight === "standard"} onClick={() => onLineWeight("standard")}>Standard</Button>
          <Button active={lineWeight === "bold"} onClick={() => onLineWeight("bold")}>Bold</Button>
        </div>
      </section>

      {document.spec.editable && <section className="profile-drawing">
        <h3>Drawing clean-up</h3>
        <DrawingCleanup drawing={drawing} onDrawing={onDrawing} />
        <label className="profile-drawing-control">
          <span>Auto-include nuclei lying inside a cell by at least</span>
          <input
            type="range"
            aria-label="Auto-include nuclei lying inside a cell by at least, in percent"
            min="0.1"
            max="0.95"
            step="0.05"
            value={drawing.includeShare}
            onChange={(event) => onDrawing({ ...drawing, includeShare: Number(event.target.value) })}
          />
          <output>{drawing.autoInclude ? `${Math.round(drawing.includeShare * 100)}%` : "Off"}</output>
        </label>
        <small>Applied to each new outline. Crossing loops are always removed; distances are screen pixels at the zoom you draw.</small>
      </section>}
    </div>
  );
}

export function BulkInspector({
  selections,
  documents,
  onChange,
  onLocate,
  onClear,
  onDelete
}: {
  selections: SelectedAnnotation[];
  documents: GroupDocument[];
  onChange: (name: string, value: AnnotationValue) => void;
  onLocate: () => void;
  onClear: () => void;
  onDelete: () => void;
}) {
  const selectedDocuments = selections.flatMap((selection) => {
    const document = documents.find((item) => item.spec.group_id === selection.groupId);
    return document ? [document] : [];
  });
  const firstDocument = selectedDocuments[0];
  const fields = (firstDocument?.spec.fields ?? []).filter((field) =>
    selectedDocuments.every((document) =>
      document.spec.fields.some(
        (candidate) =>
          candidate.name === field.name && JSON.stringify(candidate) === JSON.stringify(field)
      )
    )
  );
  const editable =
    selectedDocuments.length === selections.length &&
    selectedDocuments.every(
      (document) => document.spec.editable && document.status !== "conflict"
    );

  return (
    <div className="bulk-inspector">
      <div className="bulk-summary">
        <strong>{selections.length} annotations selected</strong>
        <span>Changes below apply immediately to the whole selection.</span>
      </div>
      {!editable && (
        <div className="readonly-banner">The selection contains read-only or conflicted annotations.</div>
      )}
      <div className="bulk-fields">
        {fields.map((field) => (
          <BulkFieldControl
            key={field.name}
            field={field}
            values={selections.map((selection) => selection.properties[field.name] ?? null)}
            disabled={!editable}
            onChange={(value) => onChange(field.name, value)}
          />
        ))}
      </div>
      <div className="bulk-inspector-actions">
        <Button onClick={onLocate}>Locate all</Button>
        <Button onClick={onClear}>Clear selection</Button>
        <Button tone="danger" disabled={!editable} onClick={onDelete}>
          Delete {selections.length}
        </Button>
      </div>
    </div>
  );
}

export function BulkFieldControl({
  field,
  values,
  disabled,
  onChange
}: {
  field: AnnotationField;
  values: AnnotationValue[];
  disabled: boolean;
  onChange: (value: AnnotationValue) => void;
}) {
  const first = values[0] ?? null;
  const mixed = values.some((value) => JSON.stringify(value) !== JSON.stringify(first));
  const label = field.label ?? field.name.replaceAll("_", " ");
  const kind = field.value_type ?? field.type ?? "str";

  if (field.multiple && field.choices?.length) {
    const selected = Array.isArray(first) ? first : [];
    return (
      <fieldset className="bulk-field-control multiple-field" disabled={disabled}>
        <legend>{label}{mixed ? " · mixed" : ""}</legend>
        {field.choices.map((choice) => {
          const checked = !mixed && selected.some((value) => Object.is(value, choice));
          return (
            <label key={JSON.stringify(choice)}>
              <input
                type="checkbox"
                checked={checked}
                onChange={() => onChange(checked
                  ? selected.filter((value) => !Object.is(value, choice))
                  : [...selected, choice])}
              />
              {String(choice)}
            </label>
          );
        })}
      </fieldset>
    );
  }

  if (field.choices?.length) {
    return (
      <label className="bulk-field-control">
        <span>{label}</span>
        <select
          className="pt-input"
          value={mixed ? "__mixed__" : JSON.stringify(first)}
          disabled={disabled}
          onChange={(event) => onChange(JSON.parse(event.target.value))}
        >
          {mixed && <option value="__mixed__" disabled>Mixed values</option>}
          {!mixed && first === null && field.required && (
            <option value="null" disabled>Not set</option>
          )}
          {!field.required && <option value="null">Clear value</option>}
          {field.choices.map((choice) => (
            <option key={JSON.stringify(choice)} value={JSON.stringify(choice)}>
              {String(choice)}
            </option>
          ))}
        </select>
      </label>
    );
  }

  if (kind === "bool") {
    return (
      <label className="bulk-field-control">
        <span>{label}</span>
        <select
          className="pt-input"
          value={mixed ? "__mixed__" : String(first)}
          disabled={disabled}
          onChange={(event) =>
            onChange(event.target.value === "null" ? null : event.target.value === "true")
          }
        >
          {mixed && <option value="__mixed__" disabled>Mixed values</option>}
          {!mixed && first === null && <option value="null" disabled={field.required}>Not set</option>}
          {!field.required && (mixed || first !== null) && <option value="null">Clear value</option>}
          <option value="true">Yes</option>
          <option value="false">No</option>
        </select>
      </label>
    );
  }

  return (
    <label className="bulk-field-control">
      <span>{label}</span>
      <input
        key={`${field.name}:${String(first)}:${mixed}`}
        className="pt-input"
        type={kind === "int" || kind === "float" ? "number" : "text"}
        min={kind === "int" || kind === "float" ? field.minimum ?? field.min : undefined}
        max={kind === "int" || kind === "float" ? field.maximum ?? field.max : undefined}
        step={kind === "int" || kind === "float" ? field.step ?? (kind === "int" ? 1 : "any") : undefined}
        defaultValue={mixed || first === null ? "" : String(first)}
        placeholder={mixed ? "Mixed values" : field.required ? "Required" : "Optional"}
        disabled={disabled}
        onBlur={(event) => {
          if (event.target.value === "") {
            if (!field.required && (mixed || first !== null)) onChange(null);
            return;
          }
          const value =
            kind === "int"
              ? Number.parseInt(event.target.value, 10)
              : kind === "float"
                ? Number(event.target.value)
                : event.target.value;
          if (mixed || !Object.is(value, first)) onChange(value);
        }}
      />
    </label>
  );
}

export function FeatureInspector({
  selection,
  document,
  onChange
}: {
  selection: SelectedAnnotation;
  document: GroupDocument;
  onChange: (name: string, value: AnnotationValue) => void;
}) {
  const missing = missingRequiredFields(document.spec, selection.properties);
  return (
    <div className="feature-form">
      <div className="feature-id">
        <span>Instance</span>
        <code title={selection.id}>{selection.id || "unidentified"}</code>
      </div>
      {!document.spec.editable && <div className="readonly-banner">Read-only reference group</div>}
      {missing.length > 0 && (
        <div className="incomplete-banner" role="status">
          Complete required {missing.join(missing.length > 2 ? ", " : " and ")}
        </div>
      )}
      {document.spec.fields
        .filter(
          (field) =>
            selection.properties.annotation_kind !== "Nucleus" ||
            field.name !== "cell_type"
        )
        .map((field) => (
          <FieldControl
            key={field.name}
            field={field}
            value={selection.properties[field.name] ?? null}
            disabled={!document.spec.editable || document.status === "conflict"}
            onChange={(value) => onChange(field.name, value)}
          />
        ))}
      {Object.keys(document.spec.fixed_properties).length > 0 && (
        <section className="fixed-properties">
          <h3>Fixed properties</h3>
          {Object.entries(document.spec.fixed_properties).map(([name, value]) => (
            <div key={name}><span>{name}</span><code>{String(value)}</code></div>
          ))}
        </section>
      )}
    </div>
  );
}

export function FieldControl({
  field,
  value,
  disabled,
  onChange
}: {
  field: AnnotationField;
  value: AnnotationValue;
  disabled: boolean;
  onChange: (value: AnnotationValue) => void;
}) {
  const kind = field.value_type ?? field.type ?? "str";
  const incomplete = field.required && (value === null || value === "" || (Array.isArray(value) && value.length === 0));
  const label = field.label ?? field.name.replaceAll("_", " ");

  if (field.multiple) {
    const values = Array.isArray(value) ? value : [];
    if (field.choices?.length) {
      return (
        <fieldset className={`field-control multiple-field ${incomplete ? "incomplete" : ""}`} disabled={disabled}>
          <legend>{label}{field.required && <sup>required</sup>}</legend>
          {field.description && <small>{field.description}</small>}
          {field.choices.map((choice) => {
            const checked = values.some((item) => Object.is(item, choice));
            return (
              <label key={JSON.stringify(choice)}>
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={() => onChange(checked
                    ? values.filter((item) => !Object.is(item, choice))
                    : [...values, choice])}
                />
                {String(choice)}
              </label>
            );
          })}
        </fieldset>
      );
    }
    return (
      <label className={`field-control ${incomplete ? "incomplete" : ""}`}>
        <span className="field-label"><strong>{label}</strong></span>
        <input
          className="pt-input"
          type="text"
          disabled={disabled}
          value={values.join(", ")}
          placeholder="Comma-separated values"
          onChange={(event) => onChange(event.target.value === "" ? [] : event.target.value.split(",").map((item) => {
            const raw = item.trim();
            if (kind === "int") return Number.parseInt(raw, 10);
            if (kind === "float") return Number(raw);
            if (kind === "bool") return raw.toLowerCase() === "true";
            return raw;
          }))}
        />
      </label>
    );
  }

  if (kind === "bool") {
    return (
      <label className={`field-control boolean-field ${incomplete ? "incomplete" : ""}`}>
        <span><strong>{label}</strong>{field.description && <small>{field.description}</small>}</span>
        <input
          type="checkbox"
          checked={value === true}
          disabled={disabled}
          onChange={(event) => onChange(event.target.checked)}
        />
      </label>
    );
  }

  return (
    <label className={`field-control ${incomplete ? "incomplete" : ""}`}>
      <span className="field-label">
        <strong>{label}{field.required && <sup>required</sup>}</strong>
        {field.description && <small>{field.description}</small>}
      </span>
      {field.choices?.length ? (
        <select
          className="pt-input"
          value={value === null ? "__none__" : JSON.stringify(value)}
          disabled={disabled}
          onChange={(event) => onChange(event.target.value === "__none__" ? null : JSON.parse(event.target.value))}
        >
          <option value="__none__">Select a value</option>
          {field.choices.map((choice, index) => (
            <option key={JSON.stringify(choice)} value={JSON.stringify(choice)}>
              {field.name === "cell_type" && cellTypeShortcut(index)
                ? `${cellTypeShortcut(index)} · ${String(choice)}`
                : String(choice)}
            </option>
          ))}
        </select>
      ) : (
        <input
          className="pt-input"
          type={kind === "int" || kind === "float" ? "number" : "text"}
          value={value === null ? "" : String(value)}
          min={field.minimum ?? field.min}
          max={field.maximum ?? field.max}
          step={field.step ?? (kind === "int" ? 1 : kind === "float" ? "any" : undefined)}
          disabled={disabled}
          placeholder={field.required ? "Required" : "Optional"}
          onChange={(event) => {
            if (event.target.value === "") onChange(null);
            else if (kind === "int") onChange(Number.parseInt(event.target.value, 10));
            else if (kind === "float") onChange(Number(event.target.value));
            else onChange(event.target.value);
          }}
        />
      )}
    </label>
  );
}

/** How a traced outline is cleaned up: spikes trimmed, near-straight corners dropped. */
/** The drawing options of the cell and nucleus profile, behind the dock's Freehand arrow: what a
 *  new outline does to those it overlaps, and how a traced one is cleaned up. */
export function ProfileDrawingOptions({ drawing, onDrawing }: {
  drawing: DrawingPreferences;
  onDrawing: (preferences: DrawingPreferences) => void;
}) {
  return (
    <>
      <label className="profile-drawing-toggle">
        <input type="checkbox" checked={drawing.autoTrim}
          onChange={(event) => onDrawing({ ...drawing, autoTrim: event.target.checked })} />
        <span>Auto-trim <kbd>A</kbd><small>Cut a new outline back where it overlaps cells, nuclei or empty regions; Shift as you finish it eats into them instead</small></span>
      </label>
      <label className="profile-drawing-toggle">
        <input type="checkbox" checked={drawing.autoInclude}
          onChange={(event) => onDrawing({ ...drawing, autoInclude: event.target.checked })} />
        <span>Auto-include<small>Grow a new or grown cell over the nuclei lying inside it, and a cell over a new nucleus inside it</small></span>
      </label>
      {drawing.autoInclude && <label className="profile-drawing-control">
        <span>Inside by at least</span>
        <input type="range" aria-label="Auto-include nuclei lying inside a cell by at least, in percent"
          min="0.1" max="0.95" step="0.05" value={drawing.includeShare}
          onChange={(event) => onDrawing({ ...drawing, includeShare: Number(event.target.value) })} />
        <output>{Math.round(drawing.includeShare * 100)}%</output>
      </label>}
      <DrawingCleanup drawing={drawing} onDrawing={onDrawing} />
    </>
  );
}

export function DrawingCleanup({ drawing, onDrawing }: {
  drawing: DrawingPreferences;
  onDrawing: (preferences: DrawingPreferences) => void;
}) {
  return (
    <>
      <label className="profile-drawing-control">
        <span>Trim extensions thinner than</span>
        <input
          type="range"
          aria-label="Trim extensions thinner than, in screen pixels"
          min="0"
          max="12"
          step="1"
          value={drawing.trimWidth}
          onChange={(event) => onDrawing({ ...drawing, trimWidth: Number(event.target.value) })}
        />
        <output>{drawing.trimWidth ? `${drawing.trimWidth} px` : "Off"}</output>
      </label>
      <label className="profile-drawing-control">
        <span>Simplify outline within</span>
        <input
          type="range"
          aria-label="Simplify outline within, in screen pixels"
          min="0"
          max="8"
          step="0.5"
          value={drawing.smoothing}
          onChange={(event) => onDrawing({ ...drawing, smoothing: Number(event.target.value) })}
        />
        <output>{drawing.smoothing ? `${drawing.smoothing} px` : "Off"}</output>
      </label>
    </>
  );
}
