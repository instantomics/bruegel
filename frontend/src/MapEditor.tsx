import { forwardRef,useEffect,useImperativeHandle,useRef,useState,type ReactNode } from "react";
import { createPortal } from "react-dom";
import type { Feature as GeoJsonFeature,FeatureCollection,Geometry as GeoJsonGeometry } from "geojson";
import Collection from "ol/Collection";
import OlFeature,{ type FeatureLike } from "ol/Feature";
import GeoJSON from "ol/format/GeoJSON";
import OlLineString from "ol/geom/LineString";
import OlMultiPoint from "ol/geom/MultiPoint";
import OlMultiPolygon from "ol/geom/MultiPolygon";
import OlPoint from "ol/geom/Point";
import OlPolygon from "ol/geom/Polygon";
import OlMap from "ol/Map";
import type MapBrowserEvent from "ol/MapBrowserEvent";
import Overlay from "ol/Overlay";
import type { EventsKey } from "ol/events";
import { unByKey } from "ol/Observable";
import { getUid } from "ol/util";
import View from "ol/View";
import { defaults as defaultControls } from "ol/control";
import { defaults as defaultInteractions,Draw,Modify,Select,Snap } from "ol/interaction";
import PointerInteraction from "ol/interaction/Pointer";
import { closestOnSegment,type Coordinate } from "ol/coordinate";
import { altKeyOnly,noModifierKeys,pointerMove,primaryAction,shiftKeyOnly,singleClick } from "ol/events/condition";
import { createEmpty,extend,intersects,type Extent } from "ol/extent";
import VectorLayer from "ol/layer/Vector";
import Projection from "ol/proj/Projection";
import { addCoordinateTransforms } from "ol/proj";
import VectorSource from "ol/source/Vector";
import { Circle as CircleStyle,Fill,Stroke,Style,Text } from "ol/style";
import TileGrid from "ol/tilegrid/TileGrid";
import type Geometry from "ol/geom/Geometry";
import polygonClipping from "polygon-clipping";
import { annotationColor,missingRequiredFields,profileAnnotationColor } from "./displayColors";
import {
cleanDrawnOutline,
clipPolygons,
combinePolygonCoordinates,
enclosedRegionAtPoint,
expandPolygonToEnclosedRegion,
growPolygonCoordinates,
largestPolygon,
ringPullWeights,
splitPolygonCoordinates
} from "./geometryOperations";
import { categoryEntries } from "./overlaySemantics";
import { MIN_NUCLEUS_CELL_OVERLAP,geometryArea,nucleusCellOverlap } from "./profileSemantics";
import { cellDensityColor } from "./cellViewSemantics";
import { comparisonFill } from "./comparisonAppearance";
import { createViewerTileLayer,ViewerTileSource,type ViewerTileLayer } from "./tileRendering";
import { zoneChoices,zoneColor } from "./zones";
import type { DrawingPreferences } from "./viewPreferences";
import { loadMapPlace, saveMapPlace, startRasterChannels } from "./viewPreferences";
import { rasterChannelQuery } from "./RasterChannels";
import { PunctaLayer, type PunctaStatus } from "./PunctaLayer";
import { CellsLayer } from "./CellsLayer";
import { NO_TYPE_COLOR, typeColors } from "./CellsControl";
import { profileClass,type ProfileClassView } from "./profileClasses";
import type {
AnnotationDiagnostic,
AnnotationValue,
ComparisonFeatureStyle,
CellViewColorBy,
ExpressionLayerSpec,
ExpressionViewState,
ExpressionViewStates,
GeometryKind,
GroupPayload,
LayerSettings,
OverlayLayerSpec,
OverlayViewState,
OverlayViewStates,
PolygonOperation,
ProfileDisplayMode,
ProfileAnnotationKind,
ProfileLineWeight,
ProjectDetail,
RasterChannelsState,
RasterChannelStates,
RasterLayerSpec,
TranscriptViewStates,
CellViewStates,
CellTypesData,
CellLayerSpec,
CellPoints,
CellSelection,
CellGeneData,
SelectedAnnotation,
VectorGroupSpec
} from "./types";
import { PointGrid } from "./cellLinks";
import { channelIndices, type ExpressionLayerInstance } from "./layerStack";

export interface LoadedGroup {
  spec: VectorGroupSpec;
  payload: GroupPayload;
}

interface MapEditorProps {
  onDepthLoadingChange?: (loading: boolean) => void;
  project: ProjectDetail;
  groups: LoadedGroup[];
  layerSettings: LayerSettings;
  comparisonStyles?: Record<string, Record<string, ComparisonFeatureStyle>>;
  typeAgreementOverlay?: FeatureCollection;
  expressionViewStates: ExpressionViewStates;
  /** Each fluorescence raster's channels as shown now: the tiles ask for them. */
  rasterChannelStates?: RasterChannelStates;
  /** Each puncta layer's genes, all transcripts and planes as shown now. */
  transcriptViewStates?: TranscriptViewStates;
  /** What a puncta layer shows now: of each gene how many of how many, its level. */
  onTranscriptStatus?: (layerId: string, status: PunctaStatus) => void;
  /** Each cell layer as shown now, and the table of types colouring it (once read). */
  cellViewStates?: CellViewStates;
  cellTypes?: Record<string, CellTypesData | null>;
  /** Cells chosen (on the map or in an embedding), the cell pointed at, and the cells'
   * centres by layer (once read): to find the cell under a point and to mark one. */
  cellSelection?: CellSelection | null;
  /** a gene's count in each cell, by layer/gene (once read) */
  cellGenes?: Record<string, CellGeneData | null>;
  hoverCell?: { layerId: string; n: number } | null;
  cellCentres?: Record<string, CellPoints | null>;
  /** Choosing cells on the map: a click on one (Explore), drawing around them (``cellLasso``). */
  cellPicking?: boolean;
  cellLasso?: boolean;
  onCellHover?: (layerId: string, n: number | null) => void;
  onCellChoose?: (layerId: string, cells: number[], how: "replace" | "add" | "remove") => void;
  /** The expression layers, the project's and those added: their view states are by layer id. */
  expressionLayers: ExpressionLayerInstance[];
  /** Each layer's place in the drawing order (the map's layer keys). */
  layerZ: Record<string, number>;
  overlayViewStates: OverlayViewStates;
  activeGroupId: string | null;
  drawMode: GeometryKind | null;
  drawProperties: Record<string, AnnotationValue>;
  lassoMode: boolean;
  splitNucleusMode: boolean;
  fillEmptyRegionType: string | null;
  expandToGapMode: boolean;
  combineWithMode: "union" | "difference" | null;
  polygonOperation: PolygonOperation | null;
  vertexMode: "edit" | "delete" | null;
  // Screen pixels along the outline over which a dragged vertex pulls its neighbours.
  vertexPull: number;
  bulkSelectMode: boolean;
  lockedGroupIds: string[];
  profileGroupId: string | null;
  // The profile's zone polygons: drawn as outlined areas and only selectable while their group is active.
  zoneGroupId?: string | null;
  profileDisplayMode: ProfileDisplayMode;
  profileClassView: ProfileClassView;
  profileLineWeight: ProfileLineWeight;
  // How new outlines in the profile group are drawn and cleaned up.
  profileDrawing: DrawingPreferences;
  emphasizedGroupId: string | null;
  cellViewColorBy: CellViewColorBy;
  cellViewDensities: Record<string, number>;
  cellViewDensityMaximum: number;
  cellViewDensityRevision: string;
  pulsingOverlayGroups: Array<{ overlayId: string; groupId: string }>;
  suggestionHighlight?: { groupId: string; featureId: string; color: string } | null;
  suggestionLabel?: { groupId: string; featureId: string; content: ReactNode } | null;
  // Called with the data-cell-type of a tapped or clicked element in the suggestion label.
  onSuggestionPick?: (cellType: string) => void;
  // Field-pixel boxes [x0, y0, x1, y1] to review; the view follows the active one.
  reviewRegions?: Array<[number, number, number, number]>;
  activeReviewRegion?: number;
  onGroupChange: (groupId: string, geojson: FeatureCollection, diagnostics?: AnnotationDiagnostic[]) => void;
  onSelectionChange: (selection: SelectedAnnotation[]) => void;
  onCoordinateChange: (coordinate: string) => void;
  // The view centre in field pixels after each pan or zoom.
  onViewCenterChange?: (center: [number, number]) => void;
  onOperationError: (message: string | null) => void;
  onSplitComplete: () => void;
  onExpandToComplete: () => void;
}

export interface MapEditorHandle {
  isModifyingGroup: (groupId: string) => boolean;
  undoLastSplitCut: () => void;
  applySplitCuts: () => void;
  finishDrawing: () => void;
  /** Takes back the last point of an unfinished outline; false when there is none. */
  removeLastDrawPoint: () => boolean;
  combineSelectedCells: (operation: "union" | "difference") => void;
  splitFocusedNucleusByCells: () => void;
  createCellFromFocusedNucleus: () => void;
  includeSelectedNuclei: () => void;
  expandFocusedCell: () => void;
  removeFocusedOverlaps: () => void;
  deleteSelected: () => void;
  /** Deletes one annotation on its own, e.g. a nucleus without the cell it belongs to. */
  deleteFeature: (groupId: string, featureId: string) => void;
  updateSelectedProperty: (
    name: string,
    value: AnnotationValue,
    groupId?: string
  ) => void;
  updateSelectedProperties: (
    properties: Record<string, AnnotationValue>,
    groupId?: string
  ) => void;
  classifySelected: (value: string | null) => void;
  toggleSelectedCandidate: (value: string) => void;
  clearSelectedCandidates: () => void;
  setFocusedProfileKind: (
    kind: ProfileAnnotationKind,
    emptyRegionType: string | null
  ) => void;
  replaceGroup: (groupId: string, geojson: FeatureCollection) => void;
  selectFeature: (groupId: string, featureId: string) => void;
  selectFeatures: (
    groupId: string,
    featureIds: string[],
    mode: "replace" | "add" | "toggle"
  ) => void;
  clearSelection: () => void;
  zoomToSelected: () => void;
  getVisibleExtent: () => [number, number, number, number] | null;
  /** Zooms in (factor > 1) or out around the middle of the map. */
  zoomBy: (factor: number) => void;
  /** Shows the whole project. */
  fitAll: () => void;
  /** Shows a box of the project (x0, y0, x1, y1, its units). */
  fitBox: (box: [number, number, number, number]) => void;
}

type VectorFeature = OlFeature<Geometry>;
const PROFILE_BOUNDARY_KINDS = new Set(["Cell", "Nucleus", "Empty"]);
// Empty and type regions also give way to type regions when trimmed; cells and nuclei do not.
const AREA_TRIM_KINDS = new Set([...PROFILE_BOUNDARY_KINDS, "Type region"]);
type BruegelVectorLayer = VectorLayer<VectorSource<VectorFeature>>;

const geojsonFormat = new GeoJSON();
const OVERZOOM_LEVELS = 3;
const PULSE_RING_RADII = [4, 9, 14] as const;

function rasterKey(id: string): string {
  return `raster:${id}`;
}

function overlayKey(id: string): string {
  return `overlay:${id}`;
}

function pulsingOverlayKey(overlayId: string, groupId: string, ringIndex: number): string {
  return `overlay-pulse:${overlayId}:${groupId}:${ringIndex}`;
}

function expressionKey(id: string): string {
  return `expression:${id}`;
}

function groupKey(id: string): string {
  return `group:${id}`;
}

function resolutions(levelCount: number): number[] {
  return Array.from({ length: levelCount }, (_, zoom) => 2 ** (levelCount - zoom - 1));
}

function viewResolutions(levelCount: number): number[] {
  return [
    ...resolutions(levelCount),
    ...Array.from({ length: OVERZOOM_LEVELS }, (_, index) => 2 ** -(index + 1))
  ];
}

function usefulMaxZoom(project: ProjectDetail): number {
  return Math.max(1, ...project.rasters.map((raster) => raster.level_count)) - 1 + OVERZOOM_LEVELS;
}

// Locating a shape stops at twice the full resolution (8x blurred a single cell's stains);
// the wheel still goes as far as usefulMaxZoom.
const LOCATE_OVERZOOM_LEVELS = 1;

function locateMaxZoom(project: ProjectDetail): number {
  return usefulMaxZoom(project) - OVERZOOM_LEVELS + LOCATE_OVERZOOM_LEVELS;
}

function overlayLevelCount(project: ProjectDetail): number {
  const maximumLevels = Math.max(1, ...project.rasters.map((raster) => raster.level_count));
  return project.rasters.find((raster) => raster.available)?.level_count ?? maximumLevels;
}

function tileUrl(template: string, levelCount: number, tileCoordinate: number[] | null): string | undefined {
  if (!tileCoordinate) return undefined;
  const [zoom, x, y] = tileCoordinate;
  const sourceLevel = Math.max(0, levelCount - zoom - 1);
  return template
    .replaceAll("{z}", String(zoom))
    .replaceAll("{level}", String(sourceLevel))
    .replaceAll("{x}", String(x))
    .replaceAll("{y}", String(y));
}

/** A raster tile's address; of a fluorescence raster with the channels shown (none: no tile). */
function rasterTileUrl(
  raster: RasterLayerSpec,
  state: RasterChannelsState | undefined,
  tileCoordinate: number[] | null
): string | undefined {
  const path = tileUrl(raster.tile_url, raster.level_count, tileCoordinate);
  if (!path || !(raster.channel_display ?? []).length) return path;
  const query = rasterChannelQuery(state ?? startRasterChannels(raster));
  return query ? `${path}${path.includes("?") ? "&" : "?"}${query}` : undefined;
}

function expressionTileUrl(
  expression: ExpressionLayerSpec,
  state: ExpressionViewState | undefined,
  levelCount: number,
  tileCoordinate: number[] | null
): string | undefined {
  // the genes whose range can be read: each in its colour and size, the first on top, in one tile
  const genes = (state?.genes ?? []).filter((gene) => {
    if (gene.hidden) return false;
    const low = Number(gene.vmin);
    const high = Number(gene.vmax);
    return gene.vmin.trim() !== "" && gene.vmax.trim() !== "" && Number.isFinite(low) && Number.isFinite(high) && high > low;
  });
  if (!expression.available || genes.length === 0 || !expression.genes_tile_url) return undefined;
  const path = tileUrl(expression.genes_tile_url, levelCount, tileCoordinate);
  if (!path) return undefined;
  const query = genes
    .map((gene) => `gene=${encodeURIComponent(`${channelIndices(gene)}:${gene.color.replace("#", "")}:${gene.vmin}:${gene.vmax}${gene.size && gene.size !== 1 ? `:${gene.size}` : ""}`)}`)
    .join("&");
  return `${path}${path.includes("?") ? "&" : "?"}${query}`;
}

function overlayTileUrl(
  overlay: OverlayLayerSpec,
  state: OverlayViewState | undefined,
  levelCount: number,
  tileCoordinate: number[] | null,
  ringRadius?: number
): string | undefined {
  const style = ringRadius === undefined ? state?.style : null;
  const categories = categoryEntries(state?.groups ?? []);
  if (overlay.category_tile_url && categories.length === 0 && !style) return undefined;
  const template = categories.length > 0 || style ? overlay.category_tile_url : overlay.tile_url;
  if (!template) return undefined;
  const path = tileUrl(template, levelCount, tileCoordinate);
  if (!path || (categories.length === 0 && !style)) return path;
  const requestUrl = new URL(path, window.location.href);
  if (style) {
    // Colours per zone; the zone revision keys cached tiles to the saved zones.
    requestUrl.searchParams.set("style", style.digest);
    requestUrl.searchParams.set("zones", style.zonesRevision);
    return requestUrl.toString();
  }
  for (const category of categories) {
    requestUrl.searchParams.append("gene", category.gene);
    requestUrl.searchParams.append("color", category.color);
    requestUrl.searchParams.append("size", String(category.size));
  }
  if (ringRadius !== undefined) {
    requestUrl.searchParams.set("effect", "ring");
    requestUrl.searchParams.set("ring_radius", String(ringRadius));
  }
  return requestUrl.toString();
}

function overlayTileStateKey(
  overlay: OverlayLayerSpec,
  state: OverlayViewState | undefined,
  levelCount: number,
  ringRadius?: number
): string {
  return overlayTileUrl(overlay, state, levelCount, [0, 0, 0], ringRadius) ?? `${overlay.overlay_id}:empty`;
}

// Nuclei are drawn, and so clicked, above the cells that contain them.
const NUCLEUS_Z_INDEX = 2;

function vectorStyle(
  spec: VectorGroupSpec,
  profile: boolean,
  displayMode: ProfileDisplayMode,
  lineWeight: ProfileLineWeight,
  emphasized: boolean,
  cellViewColorBy: CellViewColorBy,
  cellViewDensities: Record<string, number>,
  cellViewDensityMaximum: number,
  comparisonColors?: Record<string, ComparisonFeatureStyle>,
  zoneGroup = false,
  classView?: ProfileClassView
): (feature: FeatureLike) => Style | Style[] {
  const styles = new globalThis.Map<string, Style>();
  const zones = zoneGroup ? zoneChoices(spec) : [];
  const incompleteStyle = new Style({
    stroke: new Stroke({ color: "#ff5a36", width: 5, lineDash: [4, 4] }),
    image: new CircleStyle({
      radius: 8,
      fill: new Fill({ color: "#ff5a36" }),
      stroke: new Stroke({ color: "#ffffff", width: 2 })
    })
  });
  const hoverStyle = new Style({
    stroke: new Stroke({ color: "rgba(255,255,255,.8)", width: 2.5 }),
    fill: new Fill({ color: "rgba(255,255,255,.1)" })
  });
  const nucleusHoverStyle = hoverStyle.clone();
  nucleusHoverStyle.setZIndex(NUCLEUS_Z_INDEX);
  return (feature) => {
    if (zoneGroup) {
      const zone = feature.get("zone");
      const key = `zone:${String(zone)}`;
      let style = styles.get(key);
      if (!style) {
        const color = zoneColor(zones, zone);
        style = new Style({
          stroke: new Stroke({ color, width: 3, lineDash: [12, 6] }),
          fill: new Fill({ color: `${color}1a` }),
          text: new Text({
            text: typeof zone === "string" ? zone : "Zone?",
            font: "600 13px system-ui, sans-serif",
            fill: new Fill({ color }),
            stroke: new Stroke({ color: "rgba(0,0,0,.75)", width: 3 }),
            overflow: true
          })
        });
        styles.set(key, style);
      }
      return typeof zone === "string" ? [style] : [incompleteStyle, style];
    }
    const comparison = comparisonColors?.[featureIdentifier(feature as VectorFeature)];
    if (comparisonColors && !comparison) return [];
    const kind = feature.get("annotation_kind");
    const featureClass = profile && classView ? profileClass(kind, feature.get("cell_type")) : null;
    if (featureClass && classView!.hidden.has(featureClass)) return [];
    const highlighting = Boolean(featureClass && classView!.highlighted.size > 0);
    const faded = highlighting && !classView!.highlighted.has(featureClass!);
    const segmentationRegion = profile ? kind === "Cell"
      : ["Polygon", "MultiPolygon"].includes(feature.getGeometry()?.getType() ?? "");
    const color = comparison?.color ?? (emphasized && segmentationRegion && cellViewColorBy === "gene_density"
      ? cellDensityColor(cellViewDensities[featureIdentifier(feature as VectorFeature)], cellViewDensityMaximum)
      : profile
      ? profileAnnotationColor(
          spec,
          kind,
          feature.get("cell_type"),
          feature.get("cell_type_candidates"),
          emphasized && cellViewColorBy === "cell_type" ? "type" : displayMode,
          kind !== "Nucleus" || Boolean(feature.get("parent_cell_id"))
        )
      : annotationColor(spec, kind, feature.get("cell_type")));
    const emphasis = faded ? "faded" : highlighting ? "highlighted" : "";
    const styleKey = `${color}:${profile ? String(kind) : "generic"}:${comparison?.status ?? ""}:${comparison?.display ?? ""}:${emphasis}`;
    let style = styles.get(styleKey);
    if (!style) {
      const strokeWidth = profile && lineWeight === "bold" ? 3.5 : spec.editable ? 2.2 : 1.7;
      style = new Style({
        zIndex: profile && kind === "Nucleus" ? NUCLEUS_Z_INDEX : undefined,
        stroke: new Stroke({
          color: faded ? `${color}40` : color,
          width: faded ? 1 : strokeWidth,
          offset: profile && kind === "Cell" ? strokeWidth / 2 : undefined,
          lineDash: comparison?.display === "types" ? undefined : comparisonColors ? (spec.comparison ? [7, 5] : undefined)
            : profile && kind === "Type region" ? [2, 4]
            : profile && kind === "Nucleus" ? [7, 5] : spec.editable ? undefined : [7, 5]
        }),
        fill: new Fill({ color: comparison?.display === "types" ? `${color}dd`
          : comparison ? comparisonFill(comparison.status, color)
          : faded ? `${color}00`
          : `${color}${emphasized && segmentationRegion ? "b8" : highlighting ? "66" : "24"}` }),
        image: new CircleStyle({
          radius: spec.editable ? 5 : 4,
          fill: new Fill({ color }),
          stroke: new Stroke({ color: "#ffffff", width: 1.5 })
        })
      });
      styles.set(styleKey, style);
    }
    const properties = Object.fromEntries(
      Object.entries(feature.getProperties()).filter(([name]) => !name.startsWith("_bruegel_"))
    );
    const profileIncomplete = profile && (kind === "Cell" || kind === "Type region") &&
      !feature.get("cell_type") && !(feature.get("cell_type_candidates") as unknown[] | undefined)?.length;
    const base = !comparisonColors && !faded && (missingRequiredFields(spec, properties).length > 0 || profileIncomplete || feature.get("_bruegel_diagnostic"))
      ? [incompleteStyle, style]
      : [style];
    if (!feature.get("_bruegel_hover")) return base;
    return [...base, profile && kind === "Nucleus" ? nucleusHoverStyle : hoverStyle];
  };
}

/** Holding Space lets a drag pan the map instead of drawing. */
function holdSpaceToPan(target: HTMLElement): { held: () => boolean; dispose: () => void } {
  let held = false;
  const onSpace = (event: KeyboardEvent) => {
    if (event.code !== "Space") return;
    if ((event.target as HTMLElement | null)?.closest("input, select, textarea, [contenteditable='true']")) return;
    event.preventDefault();
    held = event.type === "keydown";
    target.classList.toggle("space-pan", held);
  };
  const release = () => {
    held = false;
    target.classList.remove("space-pan");
  };
  window.addEventListener("keydown", onSpace, true);
  window.addEventListener("keyup", onSpace, true);
  window.addEventListener("blur", release);
  return {
    held: () => held,
    dispose: () => {
      window.removeEventListener("keydown", onSpace, true);
      window.removeEventListener("keyup", onSpace, true);
      window.removeEventListener("blur", release);
      release();
    }
  };
}

/**
 * Whether Shift is held, read from keys and from every pointer event before the map sees it, so it
 * is right at the moment an outline is finished. While held, the target is marked for the eat cursor.
 */
/** Whether Shift and Alt are held, while a tool needs to know (the cell lasso: add, take out);
 * ``target`` says it in ``data-keys`` ("add", "remove"), for its cursor. */
function trackModifiers(target: HTMLElement): { shift: () => boolean; alt: () => boolean; dispose: () => void } {
  let shift = false;
  let alt = false;
  const show = () => {
    const keys = alt ? "remove" : shift ? "add" : "";
    if ((target.dataset.keys ?? "") !== keys) {
      if (keys) target.dataset.keys = keys;
      else delete target.dataset.keys;
    }
  };
  const update = (event: KeyboardEvent | PointerEvent) => {
    shift = event.shiftKey;
    alt = event.altKey;
    show();
  };
  const release = () => {
    shift = false;
    alt = false;
    show();
  };
  const events = ["keydown", "keyup", "pointerdown", "pointermove", "pointerup"] as const;
  for (const type of events) window.addEventListener(type, update, true);
  window.addEventListener("blur", release);
  return {
    shift: () => shift,
    alt: () => alt,
    dispose: () => {
      for (const type of events) window.removeEventListener(type, update, true);
      window.removeEventListener("blur", release);
      release();
    }
  };
}

/** The outline being drawn around cells: as the embedding's lasso, dashed light blue. */
const LASSO_STYLE = new Style({
  stroke: new Stroke({ color: "#8ab4ff", width: 1.5, lineDash: [5, 4] }),
  fill: new Fill({ color: "rgba(138, 180, 255, 0.12)" })
});

function trackShift(target: HTMLElement): { held: () => boolean; dispose: () => void } {
  let held = false;
  const update = (event: KeyboardEvent | PointerEvent) => {
    held = event.shiftKey;
    target.classList.toggle("eat-armed", held);
  };
  const release = () => {
    held = false;
    target.classList.remove("eat-armed");
  };
  const events = ["keydown", "keyup", "pointerdown", "pointermove", "pointerup"] as const;
  for (const type of events) window.addEventListener(type, update, true);
  window.addEventListener("blur", release);
  return {
    held: () => held,
    dispose: () => {
      for (const type of events) window.removeEventListener(type, update, true);
      window.removeEventListener("blur", release);
      release();
    }
  };
}

/**
 * When to trace freehand. With Freehand on, always (unless Space pans). With it off, a Shift-drag
 * that starts an outline traces it to the end, while Shift during a clicked outline is left free
 * for finishing it (see Eat), since Draw re-reads the condition on every pointer event.
 */
function freehandTracing(freehand: boolean, space: { held: () => boolean }, sketching: { current: boolean }) {
  let tracing = false;
  let last = false;
  return {
    // Draw ignores clicks with any modifier by default; Shift must still place and finish points.
    clickCondition: (event: MapBrowserEvent) => noModifierKeys(event) || shiftKeyOnly(event),
    condition: (event: MapBrowserEvent) => {
      last = !space.held() && (freehand || (sketching.current ? tracing : shiftKeyOnly(event)));
      return last;
    },
    drawStarted: () => {
      tracing = last;
    },
    /** Whether the outline drawn last was traced (Freehand, or a Shift-drag), not clicked. */
    traced: () => tracing
  };
}

function cleanClone(feature: VectorFeature): VectorFeature {
  const clone = feature.clone();
  clone.setId(feature.getId());
  for (const name of Object.keys(clone.getProperties())) {
    if (name.startsWith("_bruegel_")) clone.unset(name, true);
  }
  return clone;
}

function polygonCoordinates(geometry: Geometry): polygonClipping.MultiPolygon | null {
  if (geometry instanceof OlPolygon) {
    return [geometry.getCoordinates() as polygonClipping.Polygon];
  }
  if (geometry instanceof OlMultiPolygon) {
    return geometry.getCoordinates() as polygonClipping.MultiPolygon;
  }
  return null;
}

function normalizeProperties(feature: VectorFeature): Record<string, AnnotationValue> {
  const properties: Record<string, AnnotationValue> = {};
  for (const [name, value] of Object.entries(feature.getProperties())) {
    if (name === feature.getGeometryName() || name.startsWith("_bruegel_")) continue;
    if (
      value === null ||
      ["string", "number", "boolean"].includes(typeof value) ||
      (Array.isArray(value) && value.every((item) => item === null || ["string", "number", "boolean"].includes(typeof item)))
    ) {
      properties[name] = structuredClone(value) as AnnotationValue;
    }
  }
  return properties;
}

interface ReconcileEntry {
  signature: string;
  extent: Extent;
  id: string;
  kind: unknown;
}

// Everything the cell-nucleus pairing of one feature depends on; a changed entry marks its surroundings for re-pairing.
function reconcileEntry(feature: VectorFeature): ReconcileEntry {
  const geometry = feature.getGeometry();
  const id = featureIdentifier(feature);
  const kind = feature.get("annotation_kind");
  return {
    signature: [
      geometry ? getUid(geometry) : "",
      geometry?.getRevision() ?? -1,
      id,
      kind,
      feature.get("cell_type"),
      JSON.stringify(feature.get("cell_type_candidates") ?? null)
    ].join("\u0000"),
    extent: geometry ? [...geometry.getExtent()] : createEmpty(),
    id,
    kind
  };
}

function featureIdentifier(feature: VectorFeature): string {
  return String(
    feature.get("_bruegel_selection_id") ?? feature.getId() ?? feature.get("instance_id") ?? ""
  );
}

export const MapEditor = forwardRef<MapEditorHandle, MapEditorProps>(function MapEditor(
  {
    project,
    groups,
    layerSettings,
    comparisonStyles,
    typeAgreementOverlay,
    expressionViewStates,
    rasterChannelStates = {},
    transcriptViewStates = {},
    onTranscriptStatus,
    cellViewStates = {},
    cellTypes = {},
    cellSelection = null,
    cellGenes = {},
    hoverCell = null,
    cellCentres = {},
    cellPicking = false,
    cellLasso = false,
    onCellHover,
    onCellChoose,
    expressionLayers,
    layerZ,
    overlayViewStates,
    activeGroupId,
    drawMode,
    drawProperties,
    lassoMode,
    splitNucleusMode,
    fillEmptyRegionType,
    expandToGapMode,
    combineWithMode,
    polygonOperation,
    vertexMode,
    vertexPull,
    bulkSelectMode,
    lockedGroupIds,
    profileGroupId,
    profileDisplayMode,
    profileClassView,
    profileLineWeight,
    profileDrawing,
    emphasizedGroupId,
    cellViewColorBy,
    cellViewDensities,
    cellViewDensityMaximum,
    cellViewDensityRevision,
    pulsingOverlayGroups,
    suggestionHighlight,
    suggestionLabel,
    onSuggestionPick,
    reviewRegions,
    activeReviewRegion,
    onGroupChange,
    onSelectionChange,
    onCoordinateChange,
    onViewCenterChange,
    onOperationError,
    onSplitComplete,
    onExpandToComplete,
    onDepthLoadingChange,
    zoneGroupId = null
  },
  ref
) {
  const targetRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<OlMap | null>(null);
  const mapProjectionRef = useRef<Projection | null>(null);
  const canonicalProjectionRef = useRef<Projection | null>(null);
  const layersRef = useRef(new globalThis.Map<string, ViewerTileLayer | BruegelVectorLayer | PunctaLayer | CellsLayer>());
  const onTranscriptStatusRef = useRef(onTranscriptStatus);
  onTranscriptStatusRef.current = onTranscriptStatus;
  const rasterChannelsRef = useRef<RasterChannelStates>(rasterChannelStates);
  const expressionSourcesRef = useRef(new globalThis.Map<string, ViewerTileSource>());
  // the latest drawing order and settings, for layers made later than the map
  const layerZRef = useRef(layerZ);
  layerZRef.current = layerZ;
  const layerSettingsRef = useRef(layerSettings);
  layerSettingsRef.current = layerSettings;
  const sourcesRef = useRef(new globalThis.Map<string, VectorSource<VectorFeature>>());
  const groupSpecsRef = useRef(new globalThis.Map(groups.map((group) => [group.spec.group_id, group.spec])));
  const lockedGroupIdsRef = useRef(new Set(lockedGroupIds));
  const selectRef = useRef<Select | null>(null);
  const focusedFeatureRef = useRef<VectorFeature | null>(null);
  const modifyFeaturesRef = useRef(new Collection<VectorFeature>());
  const modifyingGroupIdsRef = useRef(new Set<string>());
  const reconcileSnapshotRef = useRef(new globalThis.Map<VectorFeature, ReconcileEntry>());
  const profileDiagnosticsRef = useRef(new globalThis.Map<string, AnnotationDiagnostic>());
  const activeGroupRef = useRef(activeGroupId);
  const drawPropertiesRef = useRef(drawProperties);
  const profileDrawingRef = useRef(profileDrawing);
  profileDrawingRef.current = profileDrawing;
  const onGroupChangeRef = useRef(onGroupChange);
  const onSelectionChangeRef = useRef(onSelectionChange);
  const onCoordinateChangeRef = useRef(onCoordinateChange);
  const onViewCenterChangeRef = useRef(onViewCenterChange);
  onViewCenterChangeRef.current = onViewCenterChange;
  const zoneGroupIdRef = useRef(zoneGroupId);
  zoneGroupIdRef.current = zoneGroupId;
  const onOperationErrorRef = useRef(onOperationError);
  const onSplitCompleteRef = useRef(onSplitComplete);
  const onExpandToCompleteRef = useRef(onExpandToComplete);
  const vertexModeRef = useRef(vertexMode);
  const vertexPullRef = useRef(vertexPull);
  const modifyRef = useRef<Modify | null>(null);
  const vertexLayerRef = useRef<VectorLayer<VectorSource<VectorFeature>> | null>(null);
  const bulkSelectModeRef = useRef(bulkSelectMode);
  const splitCutsRef = useRef<VectorSource<VectorFeature> | null>(null);
  const applySplitCutsRef = useRef<(() => void) | null>(null);
  const activeDrawRef = useRef<Draw | null>(null);
  // Whether the active Draw has an unfinished outline whose last point can be taken back.
  const sketchingRef = useRef(false);
  // Set by a touch long-press so the tap it ends with adds to the selection instead of replacing it.
  const longPressRef = useRef(false);
  const profileDisplayModeRef = useRef(profileDisplayMode);
  const profileLineWeightRef = useRef(profileLineWeight);
  const emphasizedGroupIdRef = useRef(emphasizedGroupId);
  const comparisonStylesRef = useRef(comparisonStyles);
  comparisonStylesRef.current = comparisonStyles;
  const cellViewRef = useRef({
    colorBy: cellViewColorBy,
    densities: cellViewDensities,
    maximum: cellViewDensityMaximum,
    revision: cellViewDensityRevision
  });

  activeGroupRef.current = activeGroupId;
  drawPropertiesRef.current = drawProperties;
  onGroupChangeRef.current = onGroupChange;
  onSelectionChangeRef.current = onSelectionChange;
  onCoordinateChangeRef.current = onCoordinateChange;
  onOperationErrorRef.current = onOperationError;
  onSplitCompleteRef.current = onSplitComplete;
  onExpandToCompleteRef.current = onExpandToComplete;
  const onSuggestionPickRef = useRef(onSuggestionPick);
  onSuggestionPickRef.current = onSuggestionPick;
  vertexModeRef.current = vertexMode;
  vertexPullRef.current = vertexPull;
  bulkSelectModeRef.current = bulkSelectMode;
  profileDisplayModeRef.current = profileDisplayMode;
  profileLineWeightRef.current = profileLineWeight;
  emphasizedGroupIdRef.current = emphasizedGroupId;
  cellViewRef.current = {
    colorBy: cellViewColorBy,
    densities: cellViewDensities,
    maximum: cellViewDensityMaximum,
    revision: cellViewDensityRevision
  };
  lockedGroupIdsRef.current = new Set(lockedGroupIds);
  const lockedGroupIdsKey = lockedGroupIds.join("\0");
  const pulsingOverlayGroupsKey = pulsingOverlayGroups
    .map(({ overlayId, groupId }) => `${overlayId}\0${groupId}`)
    .join("\u0001");

  function profileSelectStyle(): (feature: FeatureLike) => Style | Style[] {
    const styles = new globalThis.Map<string, ReturnType<typeof vectorStyle>>();
    const halo = new Style({
      stroke: new Stroke({ color: "rgba(255,255,255,.95)", width: 5 }),
      image: new CircleStyle({
        radius: 8,
        fill: new Fill({ color: "rgba(255,255,255,.25)" }),
        stroke: new Stroke({ color: "#ffffff", width: 3 })
      })
    });
    const nucleusHalo = new Style({
      stroke: new Stroke({ color: "rgba(255,255,255,.95)", width: 5, lineDash: [7, 5] }),
      zIndex: NUCLEUS_Z_INDEX
    });
    return (feature) => {
      const groupId = String(feature.get("_bruegel_group") ?? "");
      const spec = groupSpecsRef.current.get(groupId);
      if (!spec) return halo;
      const emphasized = groupId === emphasizedGroupIdRef.current;
      const cellView = cellViewRef.current;
      const colors = comparisonStylesRef.current?.[groupId];
      const styleKey = `${groupId}:${profileDisplayModeRef.current}:${profileLineWeightRef.current}:${emphasized}:${cellView.colorBy}:${cellView.revision}:${JSON.stringify(colors)}`;
      let style = styles.get(styleKey);
      if (!style) {
        style = vectorStyle(
          spec,
          true,
          profileDisplayModeRef.current,
          profileLineWeightRef.current,
          emphasized,
          cellView.colorBy,
          cellView.densities,
          cellView.maximum,
          colors,
          groupId === zoneGroupIdRef.current
        );
        styles.set(styleKey, style);
      }
      const base = style(feature);
      return [feature.get("annotation_kind") === "Nucleus" ? nucleusHalo : halo, ...(Array.isArray(base) ? base : [base])];
    };
  }

  function groupIsEditable(groupId: string): boolean {
    return Boolean(groupSpecsRef.current.get(groupId)?.editable) && !lockedGroupIdsRef.current.has(groupId);
  }

  function serializeSource(groupId: string): FeatureCollection {
    const source = sourcesRef.current.get(groupId);
    const canonicalProjection = canonicalProjectionRef.current;
    const mapProjection = mapProjectionRef.current;
    if (!source || !canonicalProjection || !mapProjection) {
      return { type: "FeatureCollection", features: [] };
    }
    return geojsonFormat.writeFeaturesObject(source.getFeatures().map(cleanClone), {
      dataProjection: canonicalProjection,
      featureProjection: mapProjection
    }) as FeatureCollection;
  }

  function profileUnitFeatures(features: VectorFeature[]): VectorFeature[] {
    if (!profileGroupId || features.length === 0) return features;
    const profileSource = sourcesRef.current.get(profileGroupId);
    const requested = features.filter(
      (feature) => String(feature.get("_bruegel_group") ?? "") === profileGroupId
    );
    if (!profileSource || requested.length !== features.length) return features;
    const cellIds = new Set<string>();
    const standaloneIds = new Set<string>();
    for (const feature of requested) {
      const id = featureIdentifier(feature);
      if (feature.get("annotation_kind") === "Cell") cellIds.add(id);
      else if (feature.get("annotation_kind") === "Nucleus" && feature.get("parent_cell_id")) {
        cellIds.add(String(feature.get("parent_cell_id")));
      } else standaloneIds.add(id);
    }
    return profileSource.getFeatures().filter((feature) => {
      const id = featureIdentifier(feature);
      return standaloneIds.has(id) || cellIds.has(id) || (
        feature.get("annotation_kind") === "Nucleus" && cellIds.has(String(feature.get("parent_cell_id") ?? ""))
      );
    });
  }

  function setSelectedFeatures(features: VectorFeature[], focused?: VectorFeature | null): void {
    const selection = selectRef.current?.getFeatures();
    if (!selection) return;
    selection.clear();
    selection.extend(profileUnitFeatures(features));
    focusedFeatureRef.current = focused && selection.getArray().includes(focused) ? focused : null;
    emitSelection();
  }

  // Coordinates of the editable cells, nuclei and empty regions in `source` that overlap the subject.
  function overlappingBoundaries(
    source: VectorSource,
    subject: VectorFeature,
    subjectCoordinates: polygonClipping.MultiPolygon,
    counts: (feature: VectorFeature) => boolean,
    kinds: ReadonlySet<string> = PROFILE_BOUNDARY_KINDS
  ): polygonClipping.MultiPolygon[] {
    const extent = subject.getGeometry()?.getExtent();
    if (!extent) return [];
    return source.getFeaturesInExtent(extent).flatMap((feature) => {
      if (feature === subject || !kinds.has(String(feature.get("annotation_kind"))) || !counts(feature)) return [];
      const geometry = feature.getGeometry();
      const coordinates = geometry ? polygonCoordinates(geometry) : null;
      if (!geometry || !coordinates || !intersects(extent, geometry.getExtent())) return [];
      try {
        return clipPolygons("intersection", subjectCoordinates, coordinates).length > 0 ? [coordinates] : [];
      } catch {
        return [];
      }
    });
  }

  // A new outline gives way to what is already annotated. A new cell keeps unpaired nuclei it encloses, and a
  // new nucleus may sit inside a cell; pieces cut off from the main body are dropped.
  /**
   * Cuts a new or grown boundary back where it overlaps other cells, nuclei or empty regions. A cell
   * keeps its own nuclei and those of the cells it absorbed (`absorbedCellIds`). A single outline
   * keeps only its largest piece; a shape that was already in several parts keeps every piece.
   */
  function trimNewBoundary(source: VectorSource, feature: VectorFeature, absorbedCellIds: string[] = []): void {
    const kind = String(feature.get("annotation_kind"));
    const geometry = feature.getGeometry();
    const coordinates = geometry ? polygonCoordinates(geometry) : null;
    if (!PROFILE_BOUNDARY_KINDS.has(kind) || !coordinates) return;
    const ownCells = new Set([featureIdentifier(feature), ...absorbedCellIds]);
    const overlaps = overlappingBoundaries(source, feature, coordinates, (other) => {
      const otherKind = String(other.get("annotation_kind"));
      const parent = other.get("parent_cell_id");
      if (kind === "Cell") return otherKind !== "Nucleus" || (Boolean(parent) && !ownCells.has(String(parent)));
      if (kind === "Nucleus") return otherKind !== "Cell";
      return true;
    });
    if (overlaps.length === 0) return;
    try {
      const pieces = combinePolygonCoordinates(coordinates, overlaps, "difference");
      if (coordinates.length > 1 && pieces.length > 1) {
        feature.setGeometry(new OlMultiPolygon(pieces as number[][][][]));
        return;
      }
      const largest = largestPolygon(pieces);
      if (largest) feature.setGeometry(new OlPolygon(largest));
    } catch {
      // An outline the clipping library cannot resolve is kept as drawn; Trim (X) reports why.
    }
  }

  function trackSketch(draw: Draw): void {
    draw.on("drawstart", () => { sketchingRef.current = true; });
    draw.on(["drawend", "drawabort"], () => { sketchingRef.current = false; });
  }

  /** The share of a nucleus that lies inside a cell, from 0 to 1. */
  function nucleusShareIn(cell: VectorFeature, nucleus: VectorFeature): number {
    const cellGeometry = cell.getGeometry();
    const nucleusGeometry = nucleus.getGeometry();
    if (!cellGeometry || !nucleusGeometry) return 0;
    return nucleusCellOverlap(
      geojsonFormat.writeGeometryObject(cellGeometry) as GeoJsonGeometry,
      geojsonFormat.writeGeometryObject(nucleusGeometry) as GeoJsonGeometry
    );
  }

  function growOver(cell: VectorFeature, nuclei: VectorFeature[]): void {
    const geometry = cell.getGeometry();
    const coordinates = geometry ? polygonCoordinates(geometry) : null;
    const nucleusCoordinates = nuclei.flatMap((nucleus) => {
      const nucleusGeometry = nucleus.getGeometry();
      const polygons = nucleusGeometry ? polygonCoordinates(nucleusGeometry) : null;
      return polygons ? [polygons] : [];
    });
    if (!coordinates || nucleusCoordinates.length === 0) return;
    try {
      const result = combinePolygonCoordinates(coordinates, nucleusCoordinates, "union");
      cell.setGeometry(result.length === 1
        ? new OlPolygon(result[0] as number[][][])
        : new OlMultiPolygon(result as number[][][][]));
    } catch {
      // A cell the clipping library cannot grow is left as it is; Include reports why.
    }
  }

  /**
   * Auto-include: a new or grown cell grows over the nuclei lying at least the chosen share inside
   * it that are standalone or its own (or those of the cells it absorbed), and a new nucleus is
   * taken in by the cell it lies most inside, so no nucleus is left sticking out of its cell.
   */
  function includeOverlappingNuclei(
    source: VectorSource,
    feature: VectorFeature,
    absorbedCellIds: string[],
    takeFromOtherCells = false
  ): void {
    const { autoInclude, includeShare } = profileDrawingRef.current;
    const geometry = feature.getGeometry();
    if (!autoInclude || !geometry) return;
    const nearby = source.getFeaturesInExtent(geometry.getExtent()) as VectorFeature[];
    if (feature.get("annotation_kind") === "Cell") {
      const own = new Set([featureIdentifier(feature), ...absorbedCellIds]);
      growOver(feature, nearby.filter((nucleus) => {
        const parent = nucleus.get("parent_cell_id");
        if (nucleus.get("annotation_kind") !== "Nucleus" || (parent && !own.has(String(parent)) && !takeFromOtherCells)) return false;
        const share = nucleusShareIn(feature, nucleus);
        return share >= includeShare && share < 1;
      }));
    } else if (feature.get("annotation_kind") === "Nucleus") {
      const [best] = nearby
        .filter((cell) => cell.get("annotation_kind") === "Cell")
        .map((cell) => ({ cell, share: nucleusShareIn(cell, feature) }))
        .filter(({ share }) => share >= includeShare)
        .sort((left, right) => right.share - left.share);
      if (!best || best.share >= 1) return;
      growOver(best.cell, [feature]);
      if (profileDrawingRef.current.autoTrim) trimNewBoundary(source, best.cell);
    }
  }

  /**
   * Eat: the boundary takes the area it covers from the cells, nuclei and empty regions it overlaps,
   * instead of being cut back by them. A new nucleus only takes from other nuclei, since nuclei lie
   * over cells; a cell keeps its own nuclei and every nucleus it now covers whole. Shapes left with
   * nothing are removed, and a shape cut in two keeps its largest piece.
   */
  function eatOverlaps(source: VectorSource, feature: VectorFeature, absorbedCellIds: string[]): void {
    const kind = String(feature.get("annotation_kind"));
    const geometry = feature.getGeometry();
    const coordinates = geometry ? polygonCoordinates(geometry) : null;
    if (!PROFILE_BOUNDARY_KINDS.has(kind) || !geometry || !coordinates) return;
    const own = new Set([featureIdentifier(feature), ...absorbedCellIds]);
    for (const other of source.getFeaturesInExtent(geometry.getExtent()) as VectorFeature[]) {
      const otherKind = String(other.get("annotation_kind"));
      if (other === feature || !PROFILE_BOUNDARY_KINDS.has(otherKind)) continue;
      if (kind === "Nucleus" && otherKind !== "Nucleus") continue;
      if (kind === "Cell" && otherKind === "Nucleus" && (
        own.has(String(other.get("parent_cell_id") ?? "")) || nucleusShareIn(feature, other) >= 0.999
      )) continue;
      const otherGeometry = other.getGeometry();
      const otherCoordinates = otherGeometry ? polygonCoordinates(otherGeometry) : null;
      if (!otherGeometry || !otherCoordinates || !intersects(otherGeometry.getExtent(), geometry.getExtent())) continue;
      try {
        if (clipPolygons("intersection", otherCoordinates, coordinates).length === 0) continue;
        const rest = clipPolygons("difference", otherCoordinates, coordinates);
        if (rest.length === 0) {
          source.removeFeature(other);
        } else if (otherCoordinates.length > 1 && rest.length > 1) {
          other.setGeometry(new OlMultiPolygon(rest as number[][][][]));
        } else {
          const largest = largestPolygon(rest);
          if (largest) other.setGeometry(new OlPolygon(largest));
        }
      } catch {
        // A shape the clipping library cannot cut keeps its outline; Trim (X) reports why.
      }
    }
  }

  /**
   * A group without a profile keeps its polygons apart, as its saved file has them: a new or
   * grown polygon is cut back where it overlaps the group's others, or with ``eat`` cuts them back
   * instead (those it covers entirely go). False when nothing of the new polygon would be left.
   */
  function settleInGroup(source: VectorSource, feature: VectorFeature, eat: boolean): boolean {
    const geometry = feature.getGeometry();
    const coordinates = geometry ? polygonCoordinates(geometry) : null;
    if (!geometry || !coordinates) return true;
    const others = (source.getFeaturesInExtent(geometry.getExtent()) as VectorFeature[]).flatMap((other) => {
      const otherGeometry = other.getGeometry();
      const otherCoordinates = other !== feature && otherGeometry ? polygonCoordinates(otherGeometry) : null;
      if (!otherGeometry || !otherCoordinates || !intersects(otherGeometry.getExtent(), geometry.getExtent())) return [];
      try {
        return clipPolygons("intersection", otherCoordinates, coordinates).length > 0 ? [{ other, otherCoordinates }] : [];
      } catch {
        return [];
      }
    });
    if (others.length === 0) return true;
    try {
      if (eat) {
        for (const { other, otherCoordinates } of others) {
          const rest = clipPolygons("difference", otherCoordinates, coordinates);
          if (rest.length === 0) source.removeFeature(other);
          else {
            const largest = largestPolygon(rest);
            if (largest) other.setGeometry(new OlPolygon(largest));
          }
        }
        return true;
      }
      const largest = largestPolygon(combinePolygonCoordinates(coordinates, others.map((item) => item.otherCoordinates), "difference"));
      if (!largest) return false;
      feature.setGeometry(new OlPolygon(largest));
    } catch {
      // A shape the clipping library cannot cut keeps its outline; saving keeps the group apart.
    }
    return true;
  }

  /**
   * The clean-up every new or grown boundary gets: nuclei included, then overlaps trimmed, or with
   * `eat` the overlapped shapes cut back instead. Eating also takes in nuclei of other cells.
   */
  function finishBoundary(source: VectorSource, feature: VectorFeature, absorbedCellIds: string[] = [], eat = false): void {
    const trim = profileDrawingRef.current.autoTrim;
    const settle = (absorbed: string[]) => {
      if (eat) eatOverlaps(source, feature, absorbed);
      else if (trim) trimNewBoundary(source, feature, absorbed);
    };
    // A nucleus takes its final shape before a cell grows over it; a cell first grows, then settles with its neighbours.
    if (feature.get("annotation_kind") === "Nucleus") settle([]);
    includeOverlappingNuclei(source, feature, absorbedCellIds, eat);
    if (feature.get("annotation_kind") !== "Nucleus") settle(absorbedCellIds);
  }

  function snapshotProfileSource(groupId: string): void {
    if (groupId !== profileGroupId) return;
    const snapshot = reconcileSnapshotRef.current;
    snapshot.clear();
    for (const feature of sourcesRef.current.get(groupId)?.getFeatures() ?? []) {
      snapshot.set(feature, reconcileEntry(feature));
    }
  }

  // Re-pairs nuclei with cells only around the features that changed since the last call; `full` re-pairs everything.
  function reconcileProfileSource(groupId: string, full = false): void {
    if (groupId !== profileGroupId) return;
    const source = sourcesRef.current.get(groupId);
    if (!source) return;
    const snapshot = reconcileSnapshotRef.current;
    const diagnostics = profileDiagnosticsRef.current;
    const features = source.getFeatures();
    const touched = new Set<VectorFeature>();
    if (full) {
      snapshot.clear();
      diagnostics.clear();
      for (const feature of features) touched.add(feature);
    } else {
      const present = new Set(features);
      const regions: Extent[] = [];
      const changedCellIds = new Set<string>();
      for (const [feature, entry] of snapshot) {
        if (present.has(feature)) continue;
        snapshot.delete(feature);
        diagnostics.delete(entry.id);
        regions.push(entry.extent);
        if (entry.kind === "Cell") changedCellIds.add(entry.id);
      }
      for (const feature of features) {
        const previous = snapshot.get(feature);
        const next = reconcileEntry(feature);
        if (previous?.signature === next.signature) continue;
        touched.add(feature);
        regions.push(next.extent);
        if (next.kind === "Cell") changedCellIds.add(next.id);
        if (previous) {
          regions.push(previous.extent);
          if (previous.kind === "Cell") changedCellIds.add(previous.id);
          if (previous.id !== next.id) diagnostics.delete(previous.id);
        }
      }
      for (const extent of regions) {
        for (const feature of source.getFeaturesInExtent(extent)) {
          if (feature.get("annotation_kind") === "Nucleus") touched.add(feature);
        }
      }
      if (changedCellIds.size > 0) {
        for (const feature of features) {
          if (
            feature.get("annotation_kind") === "Nucleus" &&
            changedCellIds.has(String(feature.get("parent_cell_id") ?? ""))
          ) touched.add(feature);
        }
      }
    }
    for (const feature of touched) {
      const kind = feature.get("annotation_kind");
      const id = featureIdentifier(feature);
      diagnostics.delete(id);
      if (kind === "Cell" || kind === "Type region") {
        feature.set("parent_cell_id", null, true);
        feature.set("empty_region_type", null, true);
        const candidates = Array.isArray(feature.get("cell_type_candidates"))
          ? [...new Set(feature.get("cell_type_candidates") as string[])]
          : [];
        feature.set(
          "cell_type_candidates",
          candidates.filter((candidate) => candidate !== feature.get("cell_type")),
          true
        );
      } else if (kind === "Nucleus") {
        const geometry = feature.getGeometry();
        const inner = geometry
          ? geojsonFormat.writeGeometryObject(geometry) as GeoJsonGeometry
          : null;
        const nearbyCells = geometry
          ? source.getFeaturesInExtent(geometry.getExtent()).filter((cell) => cell.get("annotation_kind") === "Cell")
          : [];
        const containing = nearbyCells.flatMap((cell) => {
          const cellGeometry = cell.getGeometry();
          if (!inner || !cellGeometry) return [];
          const outer = geojsonFormat.writeGeometryObject(cellGeometry) as GeoJsonGeometry;
          const overlap = nucleusCellOverlap(outer, inner);
          return overlap >= MIN_NUCLEUS_CELL_OVERLAP ? [{ cell, overlap }] : [];
        }).sort((left, right) => {
          const leftGeometry = left.cell.getGeometry();
          const rightGeometry = right.cell.getGeometry();
          const leftArea = leftGeometry instanceof OlPolygon || leftGeometry instanceof OlMultiPolygon ? leftGeometry.getArea() : Infinity;
          const rightArea = rightGeometry instanceof OlPolygon || rightGeometry instanceof OlMultiPolygon ? rightGeometry.getArea() : Infinity;
          const leftId = featureIdentifier(left.cell);
          const rightId = featureIdentifier(right.cell);
          return right.overlap - left.overlap || leftArea - rightArea || (leftId < rightId ? -1 : leftId > rightId ? 1 : 0);
        });
        const parent = containing[0]?.cell;
        feature.set("parent_cell_id", parent ? featureIdentifier(parent) : null, true);
        if (parent) {
          feature.set("cell_type", parent.get("cell_type") ?? null, true);
          feature.set(
            "cell_type_candidates",
            Array.isArray(parent.get("cell_type_candidates"))
              ? structuredClone(parent.get("cell_type_candidates"))
              : [],
            true
          );
        } else {
          const candidates = Array.isArray(feature.get("cell_type_candidates"))
            ? [...new Set(feature.get("cell_type_candidates") as string[])]
            : [];
          feature.set(
            "cell_type_candidates",
            candidates.filter((candidate) => candidate !== feature.get("cell_type")),
            true
          );
        }
        if (parent && containing.length > 1) {
          diagnostics.set(id, {
            code: "multiple_containing_cells",
            nucleus_id: id,
            parent_cell_id: featureIdentifier(parent),
            containing_cell_ids: containing.map(({ cell }) => featureIdentifier(cell))
          });
        }
      } else if (kind === null || kind === undefined) {
        feature.set("parent_cell_id", null, true);
        const primary = feature.get("cell_type");
        const candidates = Array.isArray(feature.get("cell_type_candidates"))
          ? [...new Set(feature.get("cell_type_candidates") as string[])]
          : [];
        feature.set(
          "cell_type_candidates",
          candidates.filter((candidate) => candidate !== primary),
          true
        );
      } else {
        feature.set("parent_cell_id", null, true);
        feature.set("cell_type", null, true);
        feature.set("cell_type_candidates", [], true);
      }
      feature.set("_bruegel_diagnostic", diagnostics.has(id), true);
      feature.changed();
    }
    for (const feature of touched) snapshot.set(feature, reconcileEntry(feature));
  }

  function selectionFor(feature: VectorFeature, includeGeometry: boolean): SelectedAnnotation | null {
    const groupId = String(feature.get("_bruegel_group") ?? "");
    const canonicalProjection = canonicalProjectionRef.current;
    const mapProjection = mapProjectionRef.current;
    const geometry = feature.getGeometry();
    if (!groupId || !geometry || !canonicalProjection || !mapProjection) return null;
    const serialized = includeGeometry
      ? geojsonFormat.writeFeatureObject(cleanClone(feature), {
          dataProjection: canonicalProjection,
          featureProjection: mapProjection
        }) as GeoJsonFeature
      : {
          type: "Feature" as const,
          geometry: null,
          properties: normalizeProperties(feature)
        };
    return {
      groupId,
      id: featureIdentifier(feature),
      geometryType: geometry.getType(),
      properties: normalizeProperties(feature),
      feature: serialized
    };
  }

  function selectedFeatures(): VectorFeature[] {
    return (selectRef.current?.getFeatures().getArray() as VectorFeature[] | undefined) ?? [];
  }

  function updateModifySelection(): void {
    const features = selectedFeatures();
    const modifyFeatures = modifyFeaturesRef.current;
    modifyFeatures.clear();
    const focused = focusedFeatureRef.current;
    if (profileGroupId && focused && features.includes(focused)) {
      const groupId = String(focused.get("_bruegel_group") ?? "");
      if (groupIsEditable(groupId)) modifyFeatures.push(focused);
    } else if (features.length === 1) {
      const groupId = String(features[0].get("_bruegel_group") ?? "");
      if (groupIsEditable(groupId)) modifyFeatures.push(features[0]);
    }
  }

  useEffect(updateModifySelection, [lockedGroupIdsKey]);

  useEffect(() => {
    modifyRef.current?.setActive(vertexMode !== null);
    vertexLayerRef.current?.setVisible(vertexMode !== null);
    vertexLayerRef.current?.changed();
  }, [vertexMode, vertexPull]);

  function emitSelection(): void {
    const features = selectedFeatures();
    const focused = focusedFeatureRef.current;
    updateModifySelection();
    onSelectionChangeRef.current(
      features.flatMap((feature) => {
        const selection = selectionFor(feature, feature === focused || features.length === 1);
        if (selection) selection.focused = feature === focused || features.length === 1;
        return selection ? [selection] : [];
      })
    );
  }

  function emitGroup(groupId: string, normalizeFocusedUnit = false): void {
    reconcileProfileSource(groupId);
    if (groupId === profileGroupId && normalizeFocusedUnit) {
      const selection = selectRef.current?.getFeatures();
      const selected = selectedFeatures();
      const seed = focusedFeatureRef.current && selected.includes(focusedFeatureRef.current)
        ? [focusedFeatureRef.current]
        : selected;
      const normalized = profileUnitFeatures(seed);
      selection?.clear();
      selection?.extend(normalized);
    }
    onGroupChangeRef.current(
      groupId,
      serializeSource(groupId),
      groupId === profileGroupId ? [...profileDiagnosticsRef.current.values()] : undefined
    );
    if (selectedFeatures().some((feature) => feature.get("_bruegel_group") === groupId)) {
      emitSelection();
    }
  }

  function readGroupFeatures(groupId: string, geojson: FeatureCollection): VectorFeature[] {
    const canonicalProjection = canonicalProjectionRef.current;
    const mapProjection = mapProjectionRef.current;
    if (!canonicalProjection || !mapProjection) return [];
    const features = geojsonFormat.readFeatures(geojson, {
      dataProjection: canonicalProjection,
      featureProjection: mapProjection
    }) as VectorFeature[];
    const rawIds = features.map((feature) => feature.getId() ?? feature.get("instance_id"));
    const idCounts = new globalThis.Map<string, number>();
    for (const value of rawIds) {
      if (value !== null && value !== undefined) {
        const id = String(value);
        idCounts.set(id, (idCounts.get(id) ?? 0) + 1);
      }
    }
    for (const [index, feature] of features.entries()) {
      feature.set("_bruegel_group", groupId, true);
      const rawId = rawIds[index];
      if (rawId === null || rawId === undefined || idCounts.get(String(rawId)) !== 1) {
        feature.set("_bruegel_selection_id", `__bruegel_row__:${groupId}:${index}`, true);
      } else if (feature.getId() === undefined) {
        feature.setId(String(feature.get("instance_id")));
      }
    }
    return features;
  }

  function applySelectedProfileClassification(
    action: { type: "primary"; value: string | null } | { type: "candidate"; value: string } | { type: "clear_candidates" }
  ): void {
    if (!profileGroupId || !groupIsEditable(profileGroupId)) return;
    const selected = profileUnitFeatures(selectedFeatures());
    const targets = selected.filter(
      (feature) => feature.get("_bruegel_group") === profileGroupId && (
        feature.get("annotation_kind") === "Cell" ||
        feature.get("annotation_kind") === "Type region" ||
        (feature.get("annotation_kind") === "Nucleus" && !feature.get("parent_cell_id"))
      )
    );
    if (targets.length === 0) return;
    for (const target of targets) {
      const candidates = Array.isArray(target.get("cell_type_candidates"))
        ? [...new Set(target.get("cell_type_candidates") as string[])]
        : [];
      if (action.type === "primary") {
        target.set("cell_type", action.value);
        target.set("cell_type_candidates", action.value
          ? candidates.filter((candidate) => candidate !== action.value)
          : candidates);
      } else if (action.type === "candidate") {
        continue;
      } else target.set("cell_type_candidates", []);
    }
    if (action.type === "candidate") {
      const eligible = targets.filter((target) => target.get("cell_type") !== action.value);
      const remove = eligible.length > 0 && eligible.every((target) =>
        Array.isArray(target.get("cell_type_candidates")) &&
        (target.get("cell_type_candidates") as string[]).includes(action.value)
      );
      for (const target of eligible) {
        const candidates = Array.isArray(target.get("cell_type_candidates"))
          ? [...new Set(target.get("cell_type_candidates") as string[])]
          : [];
        target.set(
          "cell_type_candidates",
          remove
            ? candidates.filter((candidate) => candidate !== action.value)
            : candidates.includes(action.value) ? candidates : [...candidates, action.value]
        );
      }
    }
    emitGroup(profileGroupId);
  }

  /**
   * The cell absorbs the operand cells, keeping its identity and type, and grows over operand
   * standalone nuclei, which stay nuclei and become its own; or it has them all cut away.
   */
  function combineIntoCell(subject: VectorFeature, operands: VectorFeature[], operation: "union" | "difference"): void {
    const groupId = String(subject.get("_bruegel_group") ?? "");
    const source = sourcesRef.current.get(groupId);
    if (!source) return;
    const subjectGeometry = subject.getGeometry();
    const subjectCoordinates = subjectGeometry ? polygonCoordinates(subjectGeometry) : null;
    const operandCoordinates = operands.flatMap((feature) => {
      const geometry = feature.getGeometry();
      const coordinates = geometry ? polygonCoordinates(geometry) : null;
      return coordinates ? [coordinates] : [];
    });
    if (!subjectCoordinates || operandCoordinates.length !== operands.length) {
      onOperationErrorRef.current("All cells and nuclei to combine must have polygon geometry.");
      return;
    }
    try {
      const result = combinePolygonCoordinates(subjectCoordinates, operandCoordinates, operation);
      if (result.length === 0) {
        onOperationErrorRef.current("Subtracting those shapes would remove the focused cell completely.");
        return;
      }
      subject.setGeometry(
        result.length === 1
          ? new OlPolygon(result[0] as number[][][])
          : new OlMultiPolygon(result as number[][][][])
      );
      if (operation === "union") {
        const absorbed = operands.filter((operand) => operand.get("annotation_kind") === "Cell");
        for (const operand of absorbed) source.removeFeature(operand);
        // The grown cell is cleaned up as a new outline is.
        finishBoundary(source, subject, absorbed.map(featureIdentifier));
      }
      focusedFeatureRef.current = subject;
      onOperationErrorRef.current(null);
      emitGroup(groupId, true);
    } catch (error) {
      onOperationErrorRef.current(
        error instanceof Error ? error.message : "The selected cell operation failed."
      );
    }
  }

  function focusedProfileCell(): VectorFeature | null {
    if (!profileGroupId) return null;
    const source = sourcesRef.current.get(profileGroupId);
    const focused = focusedFeatureRef.current;
    if (!source || !focused || focused.get("_bruegel_group") !== profileGroupId) return null;
    if (focused.get("annotation_kind") === "Cell") return focused;
    const parentId = focused.get("annotation_kind") === "Nucleus"
      ? focused.get("parent_cell_id")
      : null;
    return parentId
      ? source.getFeatures().find((feature) =>
          feature.get("annotation_kind") === "Cell" && featureIdentifier(feature) === String(parentId)
        ) ?? null
      : null;
  }

  function focusedProfileBoundary(): VectorFeature | null {
    if (!profileGroupId) return null;
    const focused = focusedFeatureRef.current;
    if (
      !focused ||
      focused.get("_bruegel_group") !== profileGroupId ||
      !["Cell", "Nucleus", "Empty", "Type region"].includes(String(focused.get("annotation_kind")))
    ) return null;
    return focused;
  }

  useImperativeHandle(ref, () => ({
    isModifyingGroup(groupId) {
      return modifyingGroupIdsRef.current.has(groupId);
    },
    undoLastSplitCut() {
      const cuts = splitCutsRef.current;
      const latest = cuts?.getFeatures().at(-1);
      if (latest) cuts?.removeFeature(latest);
    },
    applySplitCuts() {
      applySplitCutsRef.current?.();
    },
    finishDrawing() {
      activeDrawRef.current?.finishDrawing();
    },
    removeLastDrawPoint() {
      if (!sketchingRef.current || !activeDrawRef.current) return false;
      activeDrawRef.current.removeLastPoint();
      return true;
    },
    combineSelectedCells(operation) {
      if (!profileGroupId || !groupIsEditable(profileGroupId)) return;
      const selected = [...new Set(selectedFeatures().filter((feature) =>
        feature.get("_bruegel_group") === profileGroupId
      ))];
      const selectedCells = selected.filter((feature) => feature.get("annotation_kind") === "Cell");
      // The cell also grows over selected standalone nuclei, which stay nuclei and become its own.
      const standaloneNuclei = selected.filter((feature) =>
        feature.get("annotation_kind") === "Nucleus" && !feature.get("parent_cell_id")
      );
      // The focused cell keeps its identity and type; without one, the first selected cell does.
      const focused = focusedProfileCell();
      const subject = focused && selectedCells.includes(focused) ? focused : selectedCells[0];
      const operands = [...selectedCells, ...standaloneNuclei].filter((feature) => feature !== subject);
      if (!subject || operands.length === 0) {
        onOperationErrorRef.current("Select a cell and at least one other cell or standalone nucleus.");
        return;
      }
      combineIntoCell(subject, operands, operation);
    },
    splitFocusedNucleusByCells() {
      if (!profileGroupId || !groupIsEditable(profileGroupId)) return;
      const groupId = profileGroupId;
      const source = sourcesRef.current.get(groupId);
      const nucleus = focusedFeatureRef.current;
      const geometry = nucleus?.getGeometry();
      const nucleusCoordinates = geometry ? polygonCoordinates(geometry) : null;
      if (
        !source ||
        !nucleus ||
        !geometry ||
        !nucleusCoordinates ||
        nucleus.get("_bruegel_group") !== groupId ||
        nucleus.get("annotation_kind") !== "Nucleus"
      ) {
        onOperationErrorRef.current("Focus an editable nucleus that lies across several cells.");
        return;
      }
      try {
        // One piece per overlapping cell; any part outside every cell belongs to no cell and is dropped.
        const pieces = source.getFeatures().flatMap((cell) => {
          const cellGeometry = cell.getGeometry();
          if (
            cell.get("annotation_kind") !== "Cell" ||
            !cellGeometry ||
            !intersects(cellGeometry.getExtent(), geometry.getExtent())
          ) return [];
          const cellCoordinates = polygonCoordinates(cellGeometry);
          const piece = cellCoordinates ? clipPolygons("intersection", nucleusCoordinates, cellCoordinates) : [];
          return piece.length > 0 ? [piece] : [];
        });
        if (pieces.length < 2) {
          onOperationErrorRef.current("This nucleus does not lie across two or more cells.");
          return;
        }
        const properties = normalizeProperties(nucleus);
        source.removeFeature(nucleus);
        const replacements = pieces.map((piece) => {
          const identifier = `annotation-${crypto.randomUUID().replaceAll("-", "")}`;
          const replacement = new OlFeature<Geometry>({
            geometry: piece.length === 1
              ? new OlPolygon(piece[0] as number[][][])
              : new OlMultiPolygon(piece as number[][][][])
          });
          replacement.setProperties({ ...structuredClone(properties), instance_id: identifier });
          replacement.setId(identifier);
          replacement.set("_bruegel_group", groupId, true);
          return replacement;
        });
        source.addFeatures(replacements);
        emitGroup(groupId);
        setSelectedFeatures(replacements, replacements[0]);
        onOperationErrorRef.current(null);
      } catch (error) {
        onOperationErrorRef.current(
          error instanceof Error ? error.message : "The nucleus could not be split by cells."
        );
      }
    },
    createCellFromFocusedNucleus() {
      if (!profileGroupId || !groupIsEditable(profileGroupId)) return;
      const source = sourcesRef.current.get(profileGroupId);
      const spec = groupSpecsRef.current.get(profileGroupId);
      const nucleus = focusedFeatureRef.current;
      const geometry = nucleus?.getGeometry();
      if (
        !source ||
        !spec ||
        !nucleus ||
        nucleus.get("_bruegel_group") !== profileGroupId ||
        nucleus.get("annotation_kind") !== "Nucleus" ||
        nucleus.get("parent_cell_id") ||
        !(geometry instanceof OlPolygon || geometry instanceof OlMultiPolygon)
      ) {
        onOperationErrorRef.current("Focus a standalone editable nucleus before creating a cell.");
        return;
      }
      const identifier = `annotation-${crypto.randomUUID().replaceAll("-", "")}`;
      const defaults = Object.fromEntries(
        spec.fields.map((field) => [field.name, structuredClone(field.default ?? (field.multiple ? [] : null))])
      );
      const cell = new OlFeature({
        ...defaults,
        ...spec.fixed_properties,
        geometry: geometry.clone(),
        annotation_kind: "Cell",
        cell_type: nucleus.get("cell_type") ?? null,
        cell_type_candidates: Array.isArray(nucleus.get("cell_type_candidates"))
          ? structuredClone(nucleus.get("cell_type_candidates"))
          : [],
        parent_cell_id: null,
        empty_region_type: null,
        instance_id: identifier
      });
      cell.setId(identifier);
      cell.set("_bruegel_group", profileGroupId, true);
      source.addFeature(cell);
      reconcileProfileSource(profileGroupId);
      setSelectedFeatures([cell], cell);
      onOperationErrorRef.current(null);
      emitGroup(profileGroupId, true);
    },
    includeSelectedNuclei() {
      if (!profileGroupId || !groupIsEditable(profileGroupId)) return;
      const source = sourcesRef.current.get(profileGroupId);
      if (!source) return;
      const selected = selectedFeatures().filter((feature) =>
        feature.get("_bruegel_group") === profileGroupId
      );
      const cells = selected.filter((feature) => feature.get("annotation_kind") === "Cell");
      if (cells.length !== 1) {
        onOperationErrorRef.current("Select exactly one cell and one or more adjacent editable nuclei.");
        return;
      }
      const subject = cells[0];
      const nuclei = selected.filter((feature) =>
        feature.get("annotation_kind") === "Nucleus"
      );
      if (nuclei.length === 0) {
        onOperationErrorRef.current("Select the cell with at least one editable nucleus to include.");
        return;
      }
      const subjectGeometry = subject.getGeometry();
      const subjectCoordinates = subjectGeometry ? polygonCoordinates(subjectGeometry) : null;
      const nucleusCoordinates = nuclei.flatMap((feature) => {
        const geometry = feature.getGeometry();
        const coordinates = geometry ? polygonCoordinates(geometry) : null;
        return coordinates ? [coordinates] : [];
      });
      if (!subjectCoordinates || nucleusCoordinates.length !== nuclei.length) {
        onOperationErrorRef.current("The selected cell and nuclei must have polygon geometry.");
        return;
      }
      try {
        const result = combinePolygonCoordinates(subjectCoordinates, nucleusCoordinates, "union");
        if (result.length !== 1) {
          onOperationErrorRef.current("The nucleus must touch or overlap the cell before it can be included.");
          return;
        }
        subject.setGeometry(new OlPolygon(result[0] as number[][][]));
        focusedFeatureRef.current = subject;
        onOperationErrorRef.current(null);
        emitGroup(profileGroupId, true);
      } catch (error) {
        onOperationErrorRef.current(
          error instanceof Error ? error.message : "The nucleus could not be included in the cell."
        );
      }
    },
    expandFocusedCell() {
      if (!profileGroupId || !groupIsEditable(profileGroupId)) return;
      const source = sourcesRef.current.get(profileGroupId);
      const subject = focusedProfileCell();
      const subjectGeometry = subject?.getGeometry();
      const subjectCoordinates = subjectGeometry ? polygonCoordinates(subjectGeometry) : null;
      if (!source || !subject || !subjectCoordinates) {
        onOperationErrorRef.current("Focus an editable cell before expanding it.");
        return;
      }
      const obstacles = source.getFeatures().flatMap((feature) => {
        if (
          feature === subject ||
          !["Cell", "Empty"].includes(String(feature.get("annotation_kind")))
        ) return [];
        const geometry = feature.getGeometry();
        const coordinates = geometry ? polygonCoordinates(geometry) : null;
        return coordinates ? [coordinates] : [];
      });
      const [xmin, ymin, xmax, ymax] = project.coordinate_extent;
      try {
        const result = growPolygonCoordinates(
          subjectCoordinates,
          obstacles,
          [xmin, -ymax, xmax, -ymin],
          5
        );
        if (result.length === 0) {
          onOperationErrorRef.current("The cell could not be expanded within the project boundary.");
          return;
        }
        subject.setGeometry(
          result.length === 1
            ? new OlPolygon(result[0] as number[][][])
            : new OlMultiPolygon(result as number[][][][])
        );
        focusedFeatureRef.current = subject;
        onOperationErrorRef.current(null);
        emitGroup(profileGroupId, true);
      } catch (error) {
        onOperationErrorRef.current(
          error instanceof Error ? error.message : "The cell could not be expanded."
        );
      }
    },
    removeFocusedOverlaps() {
      if (!profileGroupId || !groupIsEditable(profileGroupId)) return;
      const source = sourcesRef.current.get(profileGroupId);
      const subject = focusedProfileBoundary();
      const subjectGeometry = subject?.getGeometry();
      const subjectCoordinates = subjectGeometry ? polygonCoordinates(subjectGeometry) : null;
      if (!source || !subject || !subjectGeometry || !subjectCoordinates) {
        onOperationErrorRef.current("Focus an editable cell, nucleus, empty region, or type region before removing overlaps.");
        return;
      }
      const subjectId = featureIdentifier(subject);
      const subjectKind = String(subject.get("annotation_kind"));
      const parentCellId = String(subject.get("parent_cell_id") ?? "");
      const overlaps = overlappingBoundaries(source, subject, subjectCoordinates, (feature) =>
        !(subjectKind === "Cell" && feature.get("annotation_kind") === "Nucleus" && String(feature.get("parent_cell_id") ?? "") === subjectId) &&
        !(subjectKind === "Nucleus" && feature.get("annotation_kind") === "Cell" && featureIdentifier(feature) === parentCellId),
        subjectKind === "Type region" || subjectKind === "Empty" ? AREA_TRIM_KINDS : PROFILE_BOUNDARY_KINDS
      );
      // A nucleus belongs inside its cell: trimming a nucleus also cuts off what sticks out of its
      // cell, and trimming a cell does so for its own nuclei, even where nothing else lies.
      const parentCell = subjectKind === "Nucleus" && parentCellId
        ? source.getFeatures().find((feature) => feature.get("annotation_kind") === "Cell" && featureIdentifier(feature) === parentCellId)
        : undefined;
      const parentGeometry = parentCell?.getGeometry();
      const parentCoordinates = parentGeometry ? polygonCoordinates(parentGeometry) : null;
      const area = (coordinates: polygonClipping.MultiPolygon) =>
        geometryArea({ type: "MultiPolygon", coordinates: coordinates as number[][][][] });
      // Clipping slightly reshapes edges it does not cut; only a real loss of area counts as trimmed.
      const shrank = (before: polygonClipping.MultiPolygon, after: polygonClipping.MultiPolygon) =>
        area(after) < area(before) * (1 - 1e-6);
      const asGeometry = (coordinates: polygonClipping.MultiPolygon) => coordinates.length === 1
        ? new OlPolygon(coordinates[0] as number[][][])
        : new OlMultiPolygon(coordinates as number[][][][]);
      try {
        let trimmed = subjectCoordinates;
        if (overlaps.length > 0) trimmed = combinePolygonCoordinates(trimmed, overlaps, "difference");
        if (parentCoordinates) trimmed = clipPolygons("intersection", trimmed, parentCoordinates);
        if (trimmed.length === 0) {
          onOperationErrorRef.current("Removing all overlaps would erase the focused boundary.");
          return;
        }
        let changed = false;
        if (shrank(subjectCoordinates, trimmed)) {
          subject.setGeometry(asGeometry(trimmed));
          changed = true;
        }
        if (subjectKind === "Cell") {
          for (const nucleus of source.getFeatures()) {
            if (nucleus.get("annotation_kind") !== "Nucleus" || String(nucleus.get("parent_cell_id") ?? "") !== subjectId) continue;
            const nucleusGeometry = nucleus.getGeometry();
            const nucleusCoordinates = nucleusGeometry ? polygonCoordinates(nucleusGeometry) : null;
            if (!nucleusCoordinates) continue;
            const inside = clipPolygons("intersection", nucleusCoordinates, trimmed);
            if (inside.length > 0 && shrank(nucleusCoordinates, inside)) {
              nucleus.setGeometry(asGeometry(inside));
              changed = true;
            }
          }
        }
        if (!changed) {
          onOperationErrorRef.current(subjectKind === "Empty"
            ? "This empty region does not overlap another editable cell, nucleus, empty region, or type region."
            : subjectKind === "Type region"
            ? "This type region does not overlap another editable cell, nucleus, empty region, or type region."
            : "Nothing to trim: this boundary overlaps no other editable cell, nucleus, or empty region, and no nucleus sticks out of its cell.");
          return;
        }
        focusedFeatureRef.current = subject;
        onOperationErrorRef.current(null);
        emitGroup(profileGroupId, true);
      } catch (error) {
        onOperationErrorRef.current(
          error instanceof Error ? error.message : "The overlaps could not be removed."
        );
      }
    },
    deleteSelected() {
      const changedGroups = new Set<string>();
      for (const feature of selectedFeatures()) {
        const groupId = String(feature.get("_bruegel_group") ?? "");
        if (!groupIsEditable(groupId)) continue;
        sourcesRef.current.get(groupId)?.removeFeature(feature);
        changedGroups.add(groupId);
      }
      selectRef.current?.getFeatures().clear();
      focusedFeatureRef.current = null;
      emitSelection();
      for (const groupId of changedGroups) emitGroup(groupId);
    },
    deleteFeature(groupId, featureId) {
      const source = sourcesRef.current.get(groupId);
      const feature = source?.getFeatures().find((candidate) => featureIdentifier(candidate) === featureId);
      if (!source || !feature || !groupIsEditable(groupId)) return;
      selectRef.current?.getFeatures().remove(feature);
      if (focusedFeatureRef.current === feature) focusedFeatureRef.current = null;
      source.removeFeature(feature);
      emitSelection();
      emitGroup(groupId);
    },
    updateSelectedProperty(name, value, targetGroupId) {
      if (
        profileGroupId &&
        (!targetGroupId || targetGroupId === profileGroupId) &&
        (name === "cell_type" || name === "cell_type_candidates")
      ) {
        if (name === "cell_type") applySelectedProfileClassification({ type: "primary", value: typeof value === "string" ? value : null });
        else {
          const values = Array.isArray(value) ? value.filter((item): item is string => typeof item === "string") : [];
          const selectedTargets = profileUnitFeatures(selectedFeatures()).filter((feature) =>
            feature.get("annotation_kind") === "Cell" ||
            feature.get("annotation_kind") === "Type region" ||
            (feature.get("annotation_kind") === "Nucleus" && !feature.get("parent_cell_id"))
          );
          for (const target of selectedTargets) target.set("cell_type_candidates", values.filter((item) => item !== target.get("cell_type")));
          if (selectedTargets.length > 0) emitGroup(profileGroupId);
        }
        return;
      }
      const changedGroups = new Set<string>();
      for (const feature of selectedFeatures()) {
        const groupId = String(feature.get("_bruegel_group") ?? "");
        const spec = groupSpecsRef.current.get(groupId);
        if (targetGroupId && groupId !== targetGroupId) continue;
        if (!groupIsEditable(groupId) || !spec?.fields.some((field) => field.name === name)) continue;
        if (name === "cell_type" && feature.get("annotation_kind") === "Nucleus") continue;
        if (JSON.stringify(feature.get(name)) === JSON.stringify(value)) continue;
        feature.set(name, structuredClone(value));
        changedGroups.add(groupId);
      }
      for (const groupId of changedGroups) emitGroup(groupId);
    },
    updateSelectedProperties(properties, targetGroupId) {
      const changedGroups = new Set<string>();
      for (const feature of selectedFeatures()) {
        const groupId = String(feature.get("_bruegel_group") ?? "");
        const spec = groupSpecsRef.current.get(groupId);
        if (targetGroupId && groupId !== targetGroupId) continue;
        if (!groupIsEditable(groupId) || !spec) continue;
        const allowed = Object.fromEntries(
          Object.entries(properties).filter(([name]) => {
            if (!spec.fields.some((field) => field.name === name)) return false;
            const resultingKind = properties.annotation_kind ?? feature.get("annotation_kind");
            return (
              (name !== "cell_type" || resultingKind !== "Nucleus") &&
              JSON.stringify(feature.get(name)) !== JSON.stringify(properties[name])
            );
          })
        );
        if (Object.keys(allowed).length === 0) continue;
        feature.setProperties(allowed);
        changedGroups.add(groupId);
      }
      for (const groupId of changedGroups) emitGroup(groupId);
    },
    classifySelected(value) {
      applySelectedProfileClassification({ type: "primary", value });
    },
    toggleSelectedCandidate(value) {
      applySelectedProfileClassification({ type: "candidate", value });
    },
    clearSelectedCandidates() {
      applySelectedProfileClassification({ type: "clear_candidates" });
    },
    setFocusedProfileKind(kind, emptyRegionType) {
      const selected = selectedFeatures().filter(
        (feature) => feature.get("_bruegel_group") === profileGroupId
      );
      const focused = focusedFeatureRef.current ?? (selected.length === 1 ? selected[0] : null);
      if (
        !focused ||
        !profileGroupId ||
        focused.get("_bruegel_group") !== profileGroupId ||
        !groupIsEditable(profileGroupId)
      ) return;
      if (kind === "Empty" && !emptyRegionType) return;
      focused.setProperties({
        annotation_kind: kind,
        empty_region_type: kind === "Empty" ? emptyRegionType : null
      });
      emitGroup(profileGroupId, true);
      if (kind === "Type region") setSelectedFeatures([focused], focused);
    },
    replaceGroup(groupId, geojson) {
      const source = sourcesRef.current.get(groupId);
      if (!source) return;
      const selection = selectRef.current?.getFeatures();
      const selectedIds = selection?.getArray()
        .filter((feature) => feature.get("_bruegel_group") === groupId)
        .map(featureIdentifier) ?? [];
      const focusedId = focusedFeatureRef.current?.get("_bruegel_group") === groupId
        ? featureIdentifier(focusedFeatureRef.current)
        : null;
      if (selection) for (const feature of [...selection.getArray()]) {
        if (feature.get("_bruegel_group") === groupId) selection.remove(feature);
      }
      source.clear(true);
      source.addFeatures(readGroupFeatures(groupId, geojson));
      reconcileProfileSource(groupId, true);
      const restored = source.getFeatures().filter((feature) => selectedIds.includes(featureIdentifier(feature)));
      selection?.extend(restored);
      focusedFeatureRef.current = source.getFeatures().find((feature) => featureIdentifier(feature) === focusedId) ?? null;
      emitSelection();
    },
    selectFeature(groupId, featureId) {
      const source = sourcesRef.current.get(groupId);
      const feature = source
        ?.getFeatures()
        .find((candidate) => featureIdentifier(candidate) === featureId);
      if (!feature) return;
      setSelectedFeatures([feature], feature);
      const geometry = feature.getGeometry();
      if (geometry) {
        mapRef.current?.getView().fit(geometry.getExtent(), {
          padding: [90, 90, 90, 90],
          duration: 220,
          maxZoom: locateMaxZoom(project)
        });
      }
    },
    selectFeatures(groupId, featureIds, mode) {
      const source = sourcesRef.current.get(groupId);
      const selection = selectRef.current?.getFeatures();
      if (!source || !selection) return;
      const requested = new Set(featureIds);
      const features = source
        .getFeatures()
        .filter((feature) => requested.has(featureIdentifier(feature)));
      if (groupId === profileGroupId) {
        if (mode === "replace") {
          selection.clear();
          selection.extend(profileUnitFeatures(features));
        } else {
          for (const feature of features) {
            const unit = profileUnitFeatures([feature]);
            const selected = unit.some((item) => selection.getArray().includes(item));
            if (mode === "toggle" && selected) {
              for (const item of unit) selection.remove(item);
            } else {
              for (const item of unit) if (!selection.getArray().includes(item)) selection.push(item);
            }
          }
        }
        const focused = features.at(-1) ?? null;
        focusedFeatureRef.current = focused && selection.getArray().includes(focused) ? focused : null;
        emitSelection();
        return;
      }
      if (mode === "replace") selection.clear();
      for (const feature of features) {
        const selected = selection.getArray().includes(feature);
        if (mode === "toggle" && selected) selection.remove(feature);
        else if (!selected) selection.push(feature);
      }
      emitSelection();
    },
    clearSelection() {
      selectRef.current?.getFeatures().clear();
      focusedFeatureRef.current = null;
      emitSelection();
    },
    zoomToSelected() {
      const geometries = selectedFeatures().flatMap((feature) => {
        const geometry = feature.getGeometry();
        return geometry ? [geometry] : [];
      });
      if (geometries.length > 0) {
        const selectionExtent = createEmpty();
        for (const geometry of geometries) extend(selectionExtent, geometry.getExtent());
        mapRef.current?.getView().fit(selectionExtent, {
          padding: [90, 90, 90, 90],
          duration: 220,
          maxZoom: locateMaxZoom(project)
        });
      }
    },
    getVisibleExtent() {
      const map = mapRef.current;
      const size = map?.getSize();
      if (!map || !size) return null;
      const [xmin, mapYmin, xmax, mapYmax] = map.getView().calculateExtent(size);
      const [projectXmin, projectYmin, projectXmax, projectYmax] = project.coordinate_extent;
      const visible: [number, number, number, number] = [
        Math.max(projectXmin, xmin),
        Math.max(projectYmin, -mapYmax),
        Math.min(projectXmax, xmax),
        Math.min(projectYmax, -mapYmin)
      ];
      return visible[0] < visible[2] && visible[1] < visible[3] ? visible : null;
    },
    zoomBy(factor) {
      const view = mapRef.current?.getView();
      const resolution = view?.getResolution();
      if (!view || !resolution) return;
      view.animate({ resolution: view.getConstrainedResolution(resolution / factor), duration: 180 });
    },
    fitAll() {
      const [xmin, ymin, xmax, ymax] = project.coordinate_extent;
      mapRef.current?.getView().fit([xmin, -ymax, xmax, -ymin], { padding: [24, 24, 24, 24], duration: 220 });
    },
    fitBox([x0, y0, x1, y1]) {
      const pad = Math.max(x1 - x0, y1 - y0, 60) * 0.15;
      mapRef.current?.getView().fit([x0 - pad, -(y1 + pad), x1 + pad, -(y0 - pad)], { padding: [24, 24, 24, 24], duration: 260 });
    },
  }));

  useEffect(() => {
    if (!targetRef.current) return;
    const [xmin, ymin, xmax, ymax] = project.coordinate_extent;
    const extent: [number, number, number, number] = [xmin, -ymax, xmax, -ymin];
    const overscrollX = Math.min(64, (xmax - xmin) * .08);
    const overscrollY = Math.min(64, (ymax - ymin) * .08);
    const viewExtent: [number, number, number, number] = [
      xmin - overscrollX,
      -ymax - overscrollY,
      xmax + overscrollX,
      -ymin + overscrollY
    ];
    const mapProjection = new Projection({
      code: `BRUEGEL-MAP:${project.project_id}`,
      units: "pixels",
      extent
    });
    const canonicalProjection = new Projection({
      code: `BRUEGEL-XY:${project.project_id}`,
      units: "pixels",
      extent: project.coordinate_extent
    });
    addCoordinateTransforms(
      canonicalProjection,
      mapProjection,
      ([x, y]) => [x, -y],
      ([x, y]) => [x, -y]
    );
    mapProjectionRef.current = mapProjection;
    canonicalProjectionRef.current = canonicalProjection;

    const allLayers: Array<ViewerTileLayer | BruegelVectorLayer> = [];
    const maximumLevels = Math.max(1, ...project.rasters.map((raster) => raster.level_count));
    const overlayRaster = project.rasters.find((raster) => raster.available);
    const overlayLevels = overlayLevelCount(project);
    const defaultTileSize = overlayRaster?.tile_size ?? 256;

    for (const raster of project.rasters) {
      if (!raster.available) continue;
      const tileGrid = new TileGrid({
        extent,
        origin: [xmin, -ymin],
        resolutions: resolutions(raster.level_count),
        tileSize: raster.tile_size
      });
      const layer = createViewerTileLayer({
        source: new ViewerTileSource({
          projection: mapProjection,
          tileGrid,
          tileUrlFunction: (coordinate) =>
            rasterTileUrl(raster, rasterChannelsRef.current[raster.raster_id], coordinate),
          interpolate: true,
          wrapX: false,
          transition: 0
        }),
        preload: 1,
        visible: raster.visible,
        opacity: raster.opacity,
        zIndex: layerZRef.current[rasterKey(raster.raster_id)] ?? 0
      });
      layersRef.current.set(rasterKey(raster.raster_id), layer);
      allLayers.push(layer);
    }

    for (const overlay of project.overlays) {
      if (!overlay.available) continue;
      const tileGrid = new TileGrid({
        extent,
        origin: [xmin, -ymin],
        resolutions: viewResolutions(overlayLevels),
        tileSize: defaultTileSize
      });
      const layer = createViewerTileLayer({
        source: new ViewerTileSource({
          projection: mapProjection,
          tileGrid,
          key: overlayTileStateKey(
            overlay,
            overlayViewStates[overlay.overlay_id],
            overlayLevels
          ),
          tileUrlFunction: (coordinate) =>
            overlayTileUrl(
              overlay,
              overlayViewStates[overlay.overlay_id],
              overlayLevels,
              coordinate
            ),
          transition: 0,
          wrapX: false
        }),
        preload: 1,
        visible: overlay.visible,
        opacity: overlay.opacity,
        zIndex: layerZRef.current[overlayKey(overlay.overlay_id)] ?? 18
      });
      layersRef.current.set(overlayKey(overlay.overlay_id), layer);
      allLayers.push(layer);
    }

    for (const group of groups) allLayers.push(createGroupLayer(group));

    const map = new OlMap({
      target: targetRef.current,
      layers: allLayers,
      controls: defaultControls({ rotate: false }),
      interactions: defaultInteractions({ altShiftDragRotate: false, pinchRotate: false }),
      view: new View({
        projection: mapProjection,
        center: [(xmin + xmax) / 2, -(ymin + ymax) / 2],
        extent: viewExtent,
        resolutions: viewResolutions(maximumLevels),
        constrainResolution: false,
        showFullExtent: true
      })
    });
    map.getView().fit(extent, { padding: [24, 24, 24, 24] });
    // where this browser last was in this project (a region a link names wins: it is fitted
    // after this)
    const place = loadMapPlace(project.project_id);
    if (place) {
      map.getView().setCenter(place.center);
      map.getView().setResolution(place.resolution);
    }

    const coarsePointer = window.matchMedia("(pointer: coarse)").matches;
    const hover = new Select({
      condition: pointerMove,
      layers: (layer) => Boolean(layer.get("bruegelGroupId")),
      filter: (feature) => ["Cell", "Nucleus"].includes(String(feature.get("annotation_kind"))),
      hitTolerance: 4,
      style: null
    });
    hover.on("select", (event) => {
      for (const feature of event.deselected) {
        feature.unset("_bruegel_hover", true);
        feature.changed();
      }
      for (const feature of event.selected) {
        feature.set("_bruegel_hover", true, true);
        feature.changed();
      }
    });
    // Zones fill large areas; they would otherwise catch every click meant for a cell.
    const selectable = (layer: { get: (key: string) => unknown } | null | undefined) =>
      Boolean(layer?.get("bruegelGroupId")) &&
      (layer?.get("bruegelGroupId") !== zoneGroupIdRef.current || activeGroupRef.current === zoneGroupIdRef.current);
    const selectTolerance = coarsePointer ? 14 : 7;
    const select = new Select({
      layers: (layer) => Boolean(layer.get("bruegelGroupId")),
      filter: (_feature, layer) => selectable(layer),
      hitTolerance: selectTolerance,
      toggleCondition: (event) => shiftKeyOnly(event) || bulkSelectModeRef.current || longPressRef.current,
      style: profileGroupId ? profileSelectStyle() : undefined
    });
    let longPressTimer = 0;
    let pressStart: [number, number] | null = null;
    const startLongPress = (event: PointerEvent) => {
      longPressRef.current = false;
      window.clearTimeout(longPressTimer);
      const drawing = map.getInteractions().getArray().some((interaction) => interaction instanceof Draw && interaction.getActive());
      if (event.pointerType !== "touch" || !select.getActive() || drawing) return;
      pressStart = [event.clientX, event.clientY];
      longPressTimer = window.setTimeout(() => {
        longPressRef.current = true;
        navigator.vibrate?.(15);
      }, 450);
    };
    const moveLongPress = (event: PointerEvent) => {
      if (pressStart && Math.hypot(event.clientX - pressStart[0], event.clientY - pressStart[1]) > 8) {
        window.clearTimeout(longPressTimer);
        pressStart = null;
      }
    };
    const endLongPress = () => {
      window.clearTimeout(longPressTimer);
      pressStart = null;
    };
    const viewport = map.getViewport();
    viewport.addEventListener("pointerdown", startLongPress);
    viewport.addEventListener("pointermove", moveLongPress);
    viewport.addEventListener("pointerup", endLongPress);
    viewport.addEventListener("pointercancel", endLongPress);
    const preventTouchMenu = (event: Event) => event.preventDefault();
    viewport.addEventListener("contextmenu", preventTouchMenu);
    const modifyStyle = new Style({
      image: new CircleStyle({
        radius: coarsePointer ? 9 : 6,
        fill: new Fill({ color: "#ffffff" }),
        stroke: new Stroke({ color: "#e88922", width: 3 })
      })
    });
    const deleteVertexStyle = new Style({
      image: new CircleStyle({
        radius: coarsePointer ? 10 : 7,
        fill: new Fill({ color: "#ff5a36" }),
        stroke: new Stroke({ color: "#ffffff", width: 3 })
      })
    });
    const modify = new Modify({
      features: modifyFeaturesRef.current,
      pixelTolerance: coarsePointer ? 22 : 10,
      condition: (event) => {
        const feature = modifyFeaturesRef.current.item(0);
        const groupId = String(feature?.get("_bruegel_group") ?? "");
        return vertexModeRef.current !== null && groupIsEditable(groupId) && primaryAction(event);
      },
      deleteCondition: (event) =>
        singleClick(event) && (vertexModeRef.current === "delete" || altKeyOnly(event)),
      insertVertexCondition: () => vertexModeRef.current !== "delete",
      style: () => (vertexModeRef.current === "delete" ? deleteVertexStyle : modifyStyle)
    });
    // Vertices can only be dragged inside the vertex tool, so clicking a cell elsewhere never moves one.
    modify.setActive(vertexModeRef.current !== null);
    const handleStyle = (fill: string, stroke: string) => new Style({
      image: new CircleStyle({
        radius: coarsePointer ? 6 : 4,
        fill: new Fill({ color: fill }),
        stroke: new Stroke({ color: stroke, width: 2 })
      })
    });
    const moveHandleStyle = handleStyle("#ffffff", "#e88922");
    const deleteHandleStyle = handleStyle("#ff5a36", "#ffffff");
    // A stand-in feature: Select styles the selected feature itself, so it cannot be drawn as handles directly.
    const handleFeature = new OlFeature<Geometry>();
    const handleSource = new VectorSource<VectorFeature>();
    const syncHandles = () => {
      const geometry = modifyFeaturesRef.current.item(0)?.getGeometry();
      const vertices = geometry instanceof OlPolygon
        ? geometry.getCoordinates().flat()
        : geometry instanceof OlMultiPolygon ? geometry.getCoordinates().flat(2) : null;
      if (!vertices) {
        if (handleSource.hasFeature(handleFeature)) handleSource.removeFeature(handleFeature);
        return;
      }
      handleFeature.setGeometry(new OlMultiPoint(vertices));
      if (!handleSource.hasFeature(handleFeature)) handleSource.addFeature(handleFeature);
    };
    let handleTargetKey: EventsKey | null = null;
    const followHandleTarget = () => {
      if (handleTargetKey) unByKey(handleTargetKey);
      handleTargetKey = modifyFeaturesRef.current.item(0)?.on("change", syncHandles) ?? null;
      syncHandles();
    };
    const handleCollectionKeys = [
      modifyFeaturesRef.current.on("add", followHandleTarget),
      modifyFeaturesRef.current.on("remove", followHandleTarget)
    ];
    followHandleTarget();
    // The reach of a vertex drag, centred on the pointer.
    const pullCursor = new OlFeature<Geometry>();
    const pullCursorStyles = new globalThis.Map<number, Style>();
    const pullCursorStyle = () => {
      const radius = vertexPullRef.current;
      if (vertexModeRef.current !== "edit" || radius <= 0) return undefined;
      let style = pullCursorStyles.get(radius);
      if (!style) {
        style = new Style({
          image: new CircleStyle({
            radius,
            fill: new Fill({ color: "rgba(232,137,34,.06)" }),
            stroke: new Stroke({ color: "rgba(232,137,34,.7)", width: 1.5, lineDash: [4, 4] })
          })
        });
        pullCursorStyles.set(radius, style);
      }
      return style;
    };
    const vertexLayer = new VectorLayer({
      source: handleSource,
      style: (feature) => feature === pullCursor
        ? pullCursorStyle()
        : vertexModeRef.current === "delete" ? deleteHandleStyle : moveHandleStyle,
      visible: vertexModeRef.current !== null,
      zIndex: 40,
      // Its own canvas: it is drawn above WebGL overlays, whose canvas a 2D layer cannot share.
      className: "bruegel-vertex-handles"
    });
    // Clicking the focused shape again selects the next shape down under the pointer, wrapping back
    // to the top, so a nucleus under a cell or a cell under a neighbour's edge can always be reached.
    // Listeners run before interactions, so Select is kept out of this one click.
    map.on("singleclick", (event) => {
      const focused = focusedFeatureRef.current;
      if (!select.getActive() || !focused || shiftKeyOnly(event) || bulkSelectModeRef.current) return;
      const hits = map.getFeaturesAtPixel(event.pixel, { layerFilter: selectable, hitTolerance: selectTolerance }) as VectorFeature[];
      const index = hits.indexOf(focused);
      if (index < 0 || hits.length < 2) return;
      const next = hits[(index + 1) % hits.length];
      select.setActive(false);
      queueMicrotask(() => select.setActive(true));
      setSelectedFeatures([next], next);
    });
    select.on("select", (event) => {
      const focused = (event.selected.at(-1) as VectorFeature | undefined) ?? null;
      if (profileGroupId && (event.selected.length > 0 || event.deselected.length > 0)) {
        const collection = select.getFeatures();
        const selectedUnits = profileUnitFeatures(event.selected as VectorFeature[]);
        const deselectedUnits = new Set(profileUnitFeatures(event.deselected as VectorFeature[]));
        const next = collection.getArray().filter((feature) => !deselectedUnits.has(feature));
        for (const feature of selectedUnits) if (!next.includes(feature)) next.push(feature);
        collection.clear();
        collection.extend(next);
      }
      focusedFeatureRef.current = focused;
      emitSelection();
    });
    modify.on("modifystart", (event) => {
      for (const feature of event.features.getArray()) {
        const groupId = String(feature.get("_bruegel_group") ?? "");
        if (groupId) modifyingGroupIdsRef.current.add(groupId);
      }
    });
    modify.on("modifyend", (event) => {
      const groupIds = new Set(
        event.features
          .getArray()
          .map((feature) => String(feature.get("_bruegel_group") ?? ""))
          .filter(Boolean)
      );
      for (const groupId of groupIds) {
        modifyingGroupIdsRef.current.delete(groupId);
        emitGroup(groupId, true);
      }
    });
    // With a pull radius, dragging a vertex (or an edge, which first adds one there) also moves the
    // vertices of the same ring within that distance along the outline, each by a falling share of
    // the pointer's movement. Without one, or to delete a vertex, Modify handles the pointer.
    let pull: {
      feature: VectorFeature;
      groupId: string;
      polygons: Coordinate[][][];
      polygonIndex: number;
      ringIndex: number;
      weights: number[];
      start: Coordinate;
      changed: boolean;
    } | null = null;
    const moveCursor = (coordinate: Coordinate | null) => {
      if (!coordinate) {
        if (handleSource.hasFeature(pullCursor)) handleSource.removeFeature(pullCursor);
        return;
      }
      pullCursor.setGeometry(new OlPoint(coordinate));
      if (!handleSource.hasFeature(pullCursor)) handleSource.addFeature(pullCursor);
    };
    // The nearest vertex of the shape within reach of the pointer, else the nearest edge, as Modify chooses.
    type RingHit = { polygonIndex: number; ringIndex: number; index: number; distance: number; point?: Coordinate };
    const ringHitAt = (feature: VectorFeature, pixel: number[], coordinate: Coordinate) => {
      const geometry = feature.getGeometry();
      const polygons = geometry instanceof OlPolygon
        ? [geometry.getCoordinates()]
        : geometry instanceof OlMultiPolygon ? geometry.getCoordinates() : null;
      if (!polygons) return null;
      const tolerance = coarsePointer ? 22 : 10;
      const pixelDistance = (point: Coordinate) => {
        const [x, y] = map.getPixelFromCoordinate(point);
        return Math.hypot(x - pixel[0], y - pixel[1]);
      };
      let vertex: RingHit | null = null;
      let edge: RingHit | null = null;
      for (const [polygonIndex, rings] of polygons.entries()) {
        for (const [ringIndex, ring] of rings.entries()) {
          for (let index = 0; index < ring.length - 1; index += 1) {
            const distance = pixelDistance(ring[index]);
            if (distance <= tolerance && (!vertex || distance < vertex.distance)) {
              vertex = { polygonIndex, ringIndex, index, distance };
            }
            const point = closestOnSegment(coordinate, [ring[index], ring[index + 1]]);
            const edgeDistance = pixelDistance(point);
            if (edgeDistance <= tolerance && (!edge || edgeDistance < edge.distance)) {
              edge = { polygonIndex, ringIndex, index, distance: edgeDistance, point };
            }
          }
        }
      }
      return vertex || edge ? { polygons, vertex, edge } : null;
    };
    // Tells the cursor whether the pointer is over a vertex or an edge of the shape being edited.
    const showVertexHit = (event: { pixel: number[]; coordinate: Coordinate } | null) => {
      const feature = modifyFeaturesRef.current.item(0);
      const hit = event && feature && vertexModeRef.current ? ringHitAt(feature, event.pixel, event.coordinate) : null;
      const kind = hit?.vertex ? "vertex" : hit?.edge ? "edge" : "";
      const element = map.getTargetElement();
      if (element.dataset.hit !== kind) element.dataset.hit = kind;
    };
    const pullDrag = new PointerInteraction({
      handleDownEvent: (event) => {
        const feature = modifyFeaturesRef.current.item(0);
        const groupId = String(feature?.get("_bruegel_group") ?? "");
        const radius = vertexPullRef.current;
        if (
          !feature || vertexModeRef.current !== "edit" || radius <= 0 ||
          !groupIsEditable(groupId) || !primaryAction(event) || altKeyOnly(event)
        ) return false;
        const hit = ringHitAt(feature, event.pixel, event.coordinate);
        if (!hit) return false;
        const { polygons, vertex, edge } = hit;
        const target = vertex ?? edge;
        if (!target) return false;
        const ring = polygons[target.polygonIndex][target.ringIndex];
        let dragged = target.index;
        if (!vertex && target.point) {
          dragged += 1;
          ring.splice(dragged, 0, target.point);
        }
        const resolution = map.getView().getResolution() ?? 1;
        pull = {
          feature,
          groupId,
          polygons,
          polygonIndex: target.polygonIndex,
          ringIndex: target.ringIndex,
          weights: ringPullWeights(ring, dragged, radius * resolution),
          start: ring[dragged],
          changed: false
        };
        modifyingGroupIdsRef.current.add(groupId);
        // Modify would otherwise keep showing its hover marker where the drag began.
        modify.setActive(false);
        return true;
      },
      handleDragEvent: (event) => {
        if (!pull) return;
        moveCursor(event.coordinate);
        const dx = event.coordinate[0] - pull.start[0];
        const dy = event.coordinate[1] - pull.start[1];
        const { polygonIndex, ringIndex, weights } = pull;
        const polygons = pull.polygons.map((rings, polygon) => polygon !== polygonIndex ? rings : rings.map(
          (ring, index) => index !== ringIndex ? ring : ring.map(([x, y], vertex) => [x + weights[vertex] * dx, y + weights[vertex] * dy])
        ));
        const geometry = pull.feature.getGeometry();
        if (geometry instanceof OlPolygon) geometry.setCoordinates(polygons[0]);
        else if (geometry instanceof OlMultiPolygon) geometry.setCoordinates(polygons);
        pull.changed = true;
      },
      handleUpEvent: () => {
        if (pull) {
          const { groupId, changed } = pull;
          pull = null;
          modify.setActive(vertexModeRef.current !== null);
          modifyingGroupIdsRef.current.delete(groupId);
          if (changed) emitGroup(groupId, true);
        }
        return false;
      },
      handleMoveEvent: (event) => {
        moveCursor(vertexModeRef.current === "edit" ? event.coordinate : null);
        showVertexHit(event);
      }
    });
    map.addInteraction(hover);
    map.addInteraction(select);
    map.addInteraction(modify);
    map.addInteraction(pullDrag);
    map.addLayer(vertexLayer);
    modifyRef.current = modify;
    vertexLayerRef.current = vertexLayer;
    map.on("pointermove", (event) => {
      const [x, y] = event.coordinate;
      onCoordinateChangeRef.current(`x ${x.toFixed(1)}  y ${(-y).toFixed(1)}`);
    });
    const clearPointerState = () => {
      moveCursor(null);
      showVertexHit(null);
      for (const feature of hover.getFeatures().getArray()) {
        feature.unset("_bruegel_hover", true);
        feature.changed();
      }
      hover.getFeatures().clear();
      onCoordinateChangeRef.current("x --  y --");
    };
    map.getViewport().addEventListener("mouseleave", clearPointerState);
    const restoreRendering = () => map.render();
    map.getViewport().addEventListener("webglcontextrestored", restoreRendering, true);

    mapRef.current = map;
    let placeTimer: number | undefined;
    map.on("moveend", () => {
      const center = map.getView().getCenter();
      if (center) onViewCenterChangeRef.current?.([center[0], -center[1]]);
      const resolution = map.getView().getResolution();
      window.clearTimeout(placeTimer);
      if (center && resolution) {
        placeTimer = window.setTimeout(
          () => saveMapPlace(project.project_id, { center: [center[0], center[1]], resolution }),
          400
        );
      }
    });
    map.on("loadstart", () => onDepthLoadingChange?.(true));
    map.on("loadend", () => onDepthLoadingChange?.(false));
    selectRef.current = select;
    return () => {
      select.getFeatures().clear();
      clearPointerState();
      map.getViewport().removeEventListener("mouseleave", clearPointerState);
      map.getViewport().removeEventListener("webglcontextrestored", restoreRendering, true);
      window.clearTimeout(longPressTimer);
      viewport.removeEventListener("pointerdown", startLongPress);
      viewport.removeEventListener("pointermove", moveLongPress);
      viewport.removeEventListener("pointerup", endLongPress);
      viewport.removeEventListener("pointercancel", endLongPress);
      viewport.removeEventListener("contextmenu", preventTouchMenu);
      focusedFeatureRef.current = null;
      emitSelection();
      map.setTarget(undefined);
      for (const layer of layersRef.current.values()) layer.dispose();
      map.dispose();
      mapRef.current = null;
      selectRef.current = null;
      modifyRef.current = null;
      vertexLayerRef.current = null;
      unByKey(handleCollectionKeys);
      if (handleTargetKey) unByKey(handleTargetKey);
      vertexLayer.dispose();
      modifyFeaturesRef.current.clear();
      modifyingGroupIdsRef.current.clear();
      layersRef.current.clear();
      expressionSourcesRef.current.clear();
      sourcesRef.current.clear();
      groupSpecsRef.current.clear();
    };
  }, [project.project_id]);

  // a fluorescence raster's channels changed: its tiles are asked for again with them
  useEffect(() => {
    rasterChannelsRef.current = rasterChannelStates;
    for (const raster of project.rasters) {
      if (!(raster.channel_display ?? []).length) continue;
      const source = layersRef.current.get(rasterKey(raster.raster_id))?.getSource();
      if (source instanceof ViewerTileSource) {
        const state = rasterChannelStates[raster.raster_id];
        source.setTileUrlFunction(
          (coordinate) => rasterTileUrl(raster, state, coordinate),
          `${raster.tile_url}#${rasterChannelQuery(state) ?? "none"}`
        );
      }
    }
  }, [rasterChannelStates, project]);

  useEffect(() => {
    for (const raster of project.rasters) {
      if (!raster.depth) continue;
      const source = layersRef.current.get(rasterKey(raster.raster_id))?.getSource();
      if (source instanceof ViewerTileSource) {
        source.setTileUrlFunction(coordinate => tileUrl(raster.tile_url, raster.level_count, coordinate), raster.tile_url);
      }
    }
  }, [project]);

  function createGroupLayer(group: LoadedGroup): BruegelVectorLayer {
    const groupId = group.spec.group_id;
    groupSpecsRef.current.set(groupId, group.spec);
    const source = new VectorSource<VectorFeature>({ wrapX: false });
    sourcesRef.current.set(groupId, source);
    source.addFeatures(readGroupFeatures(groupId, group.payload.geojson));
    const diagnosticIds = new Set(group.payload.diagnostics?.map((item) => item.nucleus_id) ?? []);
    for (const feature of source.getFeatures()) {
      feature.set("_bruegel_diagnostic", diagnosticIds.has(featureIdentifier(feature)), true);
    }
    if (groupId === profileGroupId) {
      profileDiagnosticsRef.current = new globalThis.Map(
        (group.payload.diagnostics ?? []).map((item) => [item.nucleus_id, item])
      );
      snapshotProfileSource(groupId);
    }
    const setting = layerSettings[groupKey(groupId)];
    const focusOpacity = emphasizedGroupId && groupId !== emphasizedGroupId ? .16 : 1;
    const layer = new VectorLayer({
      source,
      visible: setting?.visible ?? group.spec.visible,
      opacity: (setting?.opacity ?? group.spec.opacity) * focusOpacity,
      zIndex: layerZRef.current[groupKey(groupId)] ?? (group.spec.editable ? 17 : 16),
      properties: { bruegelGroupId: groupId }
    });
    layersRef.current.set(groupKey(groupId), layer);
    return layer;
  }

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !typeAgreementOverlay) return;
    const features = geojsonFormat.readFeatures(typeAgreementOverlay, {
      dataProjection: canonicalProjectionRef.current!, featureProjection: mapProjectionRef.current!
    });
    const source = new VectorSource({features, wrapX:false});
    const layer = new VectorLayer({source, zIndex:30, style:feature => {
      const color = feature.get("color") as string;
      const status = feature.get("status") as import("./types").ComparisonStatus;
      return new Style({fill:new Fill({color:status === "agreement" ? `${color}cc` : comparisonFill(status,color,feature.get("reference_color") as string | undefined)}),
        stroke:new Stroke({color:`${color}bb`,width:0.7})});
    }});
    map.addLayer(layer);
    return () => {map.removeLayer(layer); layer.dispose(); source.dispose();};
  }, [project.project_id, typeAgreementOverlay]);

  const appliedStyleInputsRef = useRef(new globalThis.Map<string, unknown[]>());
  useEffect(() => {
    for (const group of groups) {
      let layer = layersRef.current.get(groupKey(group.spec.group_id));
      if (!layer && mapRef.current) {
        layer = createGroupLayer(group);
        mapRef.current.addLayer(layer);
      }
      // Edits replace `groups` without changing any style input; restyling would redraw every shape.
      const inputs = [
        layer, group.spec, profileGroupId, profileDisplayMode, profileLineWeight, emphasizedGroupId,
        cellViewColorBy, cellViewDensityRevision, cellViewDensityMaximum, comparisonStyles?.[group.spec.group_id],
        zoneGroupId, profileClassView
      ];
      const applied = appliedStyleInputsRef.current.get(group.spec.group_id);
      if (applied && applied.length === inputs.length && applied.every((value, index) => value === inputs[index])) continue;
      appliedStyleInputsRef.current.set(group.spec.group_id, inputs);
      if (layer instanceof VectorLayer) {
        layer.setStyle(vectorStyle(
          group.spec,
          group.spec.group_id === profileGroupId,
          profileDisplayMode,
          profileLineWeight,
          group.spec.group_id === emphasizedGroupId,
          cellViewColorBy,
          cellViewDensities,
          cellViewDensityMaximum,
          comparisonStyles?.[group.spec.group_id],
          group.spec.group_id === zoneGroupId,
          group.spec.group_id === profileGroupId ? profileClassView : undefined
        ));
      }
    }
  }, [cellViewColorBy, cellViewDensityRevision, emphasizedGroupId, groups, profileDisplayMode, profileGroupId, profileLineWeight, comparisonStyles, zoneGroupId, profileClassView]);

  useEffect(() => {
    if (profileGroupId) selectedFeatures().forEach((feature) => feature.changed());
  }, [cellViewDensityRevision, emphasizedGroupId, profileDisplayMode, profileGroupId, profileLineWeight, comparisonStyles]);

  // The slide's capture area (Visium HD): where the bins can be, a faint dashed line, so the
  // straight edges of the data read as the slide's and not as missing tissue.
  const outlineKey = JSON.stringify(project.expressions.map((expression) => expression.outline ?? null));
  useEffect(() => {
    const map = mapRef.current;
    const outlines = project.expressions.flatMap((expression) => (expression.outline ? [expression.outline] : []));
    if (!map || outlines.length === 0) return;
    const features = outlines.map((corners) => {
      const ring = [...corners, corners[0]].map(([x, y]) => [x, -y]);
      return new OlFeature(new OlPolygon([ring]));
    });
    const source = new VectorSource({ features, wrapX: false });
    const layer = new VectorLayer({
      source,
      zIndex: 35,
      style: [
        new Style({ stroke: new Stroke({ color: "rgba(255, 255, 255, 0.55)", width: 3 }) }),
        new Style({ stroke: new Stroke({ color: "rgba(40, 44, 52, 0.55)", width: 1, lineDash: [8, 6] }) })
      ]
    });
    map.addLayer(layer);
    return () => {
      map.removeLayer(layer);
      layer.dispose();
      source.dispose();
    };
  }, [outlineKey]);

  const reviewKey = JSON.stringify(reviewRegions ?? []);
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !reviewRegions?.length) return;
    // Field pixels have y pointing down; the map's y points up.
    const features = reviewRegions.map(([x0, y0, x1, y1], index) => {
      const feature = new OlFeature(new OlPolygon([[[x0, -y0], [x1, -y0], [x1, -y1], [x0, -y1], [x0, -y0]]]));
      feature.set("active", index === activeReviewRegion);
      return feature;
    });
    const source = new VectorSource({ features, wrapX: false });
    const activeStyle = new Style({ stroke: new Stroke({ color: "#ffd400", width: 3, lineDash: [10, 6] }) });
    const otherStyle = new Style({ stroke: new Stroke({ color: "rgba(255, 212, 0, 0.55)", width: 1.5, lineDash: [6, 6] }) });
    const layer = new VectorLayer({ source, zIndex: 40, style: (feature) => feature.get("active") ? activeStyle : otherStyle });
    map.addLayer(layer);
    return () => {
      map.removeLayer(layer);
      layer.dispose();
      source.dispose();
    };
  }, [reviewKey, activeReviewRegion]);

  useEffect(() => {
    const region = activeReviewRegion === undefined ? undefined : reviewRegions?.[activeReviewRegion];
    if (!region) return;
    const [x0, y0, x1, y1] = region;
    mapRef.current?.getView().fit([x0, -y1, x1, -y0], {
      padding: [80, 80, 80, 80],
      duration: 250,
      maxZoom: locateMaxZoom(project)
    });
  }, [reviewKey, activeReviewRegion]);

  // OpenLayers moves the label element into its overlay container, so React renders into it by portal.
  const [labelElement] = useState(() => {
    const element = document.createElement("div");
    element.className = "cell-suggestion";
    element.setAttribute("role", "status");
    // The overlay stops events before they reach React's root listener, so picks are handled natively.
    element.addEventListener("click", (event) => {
      const cellType = (event.target as Element).closest<HTMLElement>("[data-cell-type]")?.dataset.cellType;
      if (cellType) onSuggestionPickRef.current?.(cellType);
    });
    return element;
  });
  useEffect(() => {
    const map = mapRef.current;
    const geometry = suggestionLabel
      ? sourcesRef.current.get(suggestionLabel.groupId)?.getFeatureById(suggestionLabel.featureId)?.getGeometry()
      : null;
    if (!map || !geometry) return;
    const overlay = new Overlay({ element: labelElement, positioning: "center-left", offset: [14, 0], stopEvent: true });
    const place = () => {
      const [minX, minY, maxX, maxY] = geometry.getExtent();
      const [width, height] = [labelElement.offsetWidth, labelElement.offsetHeight];
      const viewWidth = map.getSize()?.[0] ?? Infinity;
      const middleY = (minY + maxY) / 2;
      const right = map.getPixelFromCoordinate([maxX, middleY]);
      const left = map.getPixelFromCoordinate([minX, middleY]);
      // Beside the cell when there is room, otherwise above it, otherwise below it.
      const [topY, bottomY] = [maxY, minY]
        .map((y) => [y, map.getPixelFromCoordinate([minX, y])?.[1] ?? 0] as const)
        .sort((a, b) => a[1] - b[1]);
      if (!right || right[0] + 14 + width <= viewWidth) {
        overlay.setPositioning("center-left");
        overlay.setOffset([14, 0]);
        overlay.setPosition([maxX, middleY]);
      } else if (left && left[0] - 14 - width >= 0) {
        overlay.setPositioning("center-right");
        overlay.setOffset([-14, 0]);
        overlay.setPosition([minX, middleY]);
      } else if (topY[1] - 12 - height >= 0) {
        overlay.setPositioning("bottom-center");
        overlay.setOffset([0, -12]);
        overlay.setPosition([(minX + maxX) / 2, topY[0]]);
      } else {
        overlay.setPositioning("top-center");
        overlay.setOffset([0, 12]);
        overlay.setPosition([(minX + maxX) / 2, bottomY[0]]);
      }
    };
    map.addOverlay(overlay);
    // The label has no width until its first placement makes it visible.
    place();
    place();
    const listeners = [geometry.on("change", place), map.on("moveend", place)];
    return () => {
      unByKey(listeners);
      map.removeOverlay(overlay);
    };
  }, [suggestionLabel?.groupId, suggestionLabel?.featureId]);

  useEffect(() => {
    const map = mapRef.current;
    const feature = suggestionHighlight
      ? sourcesRef.current.get(suggestionHighlight.groupId)?.getFeatureById(suggestionHighlight.featureId)
      : null;
    const geometry = feature?.getGeometry();
    if (!map || !suggestionHighlight || !geometry) return;
    // Share the cell's geometry so the blink follows the outline while it is edited.
    const source = new VectorSource({ features: [new OlFeature(geometry)], wrapX: false });
    const layer = new VectorLayer({
      source,
      zIndex: 25,
      style: new Style({
        fill: new Fill({ color: `${suggestionHighlight.color}cc` }),
        stroke: new Stroke({ color: suggestionHighlight.color, width: 5 })
      })
    });
    map.addLayer(layer);
    const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
    // Each opacity change redraws the whole map, so a slow pulse steps at about 12 frames per second.
    let timer = 0;
    function blink(): void {
      layer.setOpacity(motionPreference.matches ? .75 : .15 + .85 * (.5 + .5 * Math.cos(performance.now() / 900 * 2 * Math.PI)));
      if (!motionPreference.matches) timer = window.setTimeout(blink, 80);
    }
    blink();
    return () => {
      window.clearTimeout(timer);
      map.removeLayer(layer);
      layer.dispose();
      source.dispose();
    };
  }, [suggestionHighlight?.groupId, suggestionHighlight?.featureId, suggestionHighlight?.color]);

  useEffect(() => {
    const pulsingLayers = new Map(pulsingOverlayGroups.flatMap(({ overlayId, groupId }) =>
      PULSE_RING_RADII.map((_, ringIndex) => [
        pulsingOverlayKey(overlayId, groupId, ringIndex),
        { settingKey: overlayKey(overlayId), ringIndex }
      ] as const)
    ));
    const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
    const hasVisiblePulse = pulsingOverlayGroups.some(({ overlayId, groupId }) => {
      const group = overlayViewStates[overlayId]?.groups.find((item) => item.id === groupId);
      return layerSettings[overlayKey(overlayId)]?.visible && group?.enabled &&
        group.genes.some((gene) => gene.enabled);
    });
    let animationFrame = 0;
    for (const [key, setting] of Object.entries(layerSettings)) {
      const layer = layersRef.current.get(key);
      layer?.setVisible(setting.visible);
      if (layer) {
        const focusOpacity = emphasizedGroupId && key !== groupKey(emphasizedGroupId) ? .16 : 1;
        layer.setOpacity(setting.opacity * focusOpacity);
      }
    }
    for (const { overlayId, groupId } of pulsingOverlayGroups) {
      const group = overlayViewStates[overlayId]?.groups.find((item) => item.id === groupId);
      for (const [ringIndex] of PULSE_RING_RADII.entries()) {
        layersRef.current.get(pulsingOverlayKey(overlayId, groupId, ringIndex))?.setVisible(Boolean(
          layerSettings[overlayKey(overlayId)]?.visible &&
          group?.enabled &&
          group.genes.some((gene) => gene.enabled)
        ));
      }
    }
    function applyOpacities(timestamp: number): void {
      const pulsePosition = (timestamp % 1800) / 1800 * (PULSE_RING_RADII.length + 1) - 1;
      for (const [key, { settingKey, ringIndex }] of pulsingLayers) {
        const layer = layersRef.current.get(key);
        const setting = layerSettings[settingKey];
        if (layer && setting) {
          const focusOpacity = emphasizedGroupId ? .16 : 1;
          const pulseOpacity = motionPreference.matches
            ? ringIndex === 1 ? .65 : 0
            : Math.max(0, 1 - Math.abs(ringIndex - pulsePosition));
          layer.setOpacity(setting.opacity * focusOpacity * pulseOpacity);
        }
      }
      if (!motionPreference.matches && hasVisiblePulse && !document.hidden) {
        animationFrame = window.requestAnimationFrame(applyOpacities);
      }
    }
    const restart = () => {
      window.cancelAnimationFrame(animationFrame);
      applyOpacities(performance.now());
    };
    restart();
    document.addEventListener("visibilitychange", restart);
    motionPreference.addEventListener("change", restart);
    return () => {
      window.cancelAnimationFrame(animationFrame);
      document.removeEventListener("visibilitychange", restart);
      motionPreference.removeEventListener("change", restart);
    };
  }, [emphasizedGroupId, layerSettings, overlayViewStates, pulsingOverlayGroupsKey]);

  useEffect(() => {
    const map = mapRef.current;
    const mapProjection = mapProjectionRef.current;
    if (!map || !mapProjection) return;
    const [xmin, ymin, xmax, ymax] = project.coordinate_extent;
    const extent: [number, number, number, number] = [xmin, -ymax, xmax, -ymin];
    const overlayRaster = project.rasters.find((raster) => raster.available);
    const levelCount = overlayLevelCount(project);
    const tileSize = overlayRaster?.tile_size ?? 256;
    const desiredPulseKeys = new Set<string>();
    const pulsingByOverlay = new Map<string, Set<string>>();
    for (const { overlayId, groupId } of pulsingOverlayGroups) {
      const groupIds = pulsingByOverlay.get(overlayId) ?? new Set<string>();
      groupIds.add(groupId);
      pulsingByOverlay.set(overlayId, groupIds);
    }
    for (const overlay of project.overlays) {
      const layer = layersRef.current.get(overlayKey(overlay.overlay_id));
      const source = layer?.getSource();
      if (!(source instanceof ViewerTileSource)) continue;
      const state = overlayViewStates[overlay.overlay_id];
      const pulsingGroupIds = pulsingByOverlay.get(overlay.overlay_id) ?? new Set<string>();
      source.setTileUrlFunction(
        (coordinate) => overlayTileUrl(overlay, state, levelCount, coordinate),
        overlayTileStateKey(overlay, state, levelCount)
      );
      if (!overlay.category_tile_url) continue;
      for (const groupId of pulsingGroupIds) {
        const group = state?.groups.find((item) => item.id === groupId);
        if (!group) continue;
        for (const [ringIndex, ringRadius] of PULSE_RING_RADII.entries()) {
          const key = pulsingOverlayKey(overlay.overlay_id, groupId, ringIndex);
          desiredPulseKeys.add(key);
          let pulseLayer = layersRef.current.get(key);
          if (!pulseLayer) {
            pulseLayer = createViewerTileLayer({
              source: new ViewerTileSource({
                projection: mapProjection,
                tileGrid: new TileGrid({
                  extent,
                  origin: [xmin, -ymin],
                  resolutions: viewResolutions(levelCount),
                  tileSize
                }),
                transition: 0,
                wrapX: false
              }),
              opacity: window.matchMedia("(prefers-reduced-motion: reduce)").matches && ringIndex === 1
                ? (layerSettings[overlayKey(overlay.overlay_id)]?.opacity ?? 1) * (emphasizedGroupId ? .16 : 1) * .65
                : 0,
              zIndex: 30 + ringIndex
            });
            layersRef.current.set(key, pulseLayer);
            map.addLayer(pulseLayer);
          }
          const pulseSource = pulseLayer.getSource();
          const pulseState = { groups: [group] };
          if (!(pulseSource instanceof ViewerTileSource)) continue;
          pulseSource.setTileUrlFunction(
            (coordinate) => overlayTileUrl(overlay, pulseState, levelCount, coordinate, ringRadius),
            overlayTileStateKey(overlay, pulseState, levelCount, ringRadius)
          );
          pulseLayer.setVisible(Boolean(
            layerSettings[overlayKey(overlay.overlay_id)]?.visible &&
            group.enabled &&
            group.genes.some((gene) => gene.enabled)
          ));
        }
      }
    }
    for (const [key, layer] of layersRef.current) {
      if (!key.startsWith("overlay-pulse:") || desiredPulseKeys.has(key)) continue;
      map.removeLayer(layer);
      layer.dispose();
      layersRef.current.delete(key);
    }
  }, [overlayViewStates, project, pulsingOverlayGroupsKey]);

  // segmentations: one WebGL layer each, outlines zoomed in and dots zoomed out
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const made: CellsLayer[] = [];
    for (const spec of project.cells ?? []) {
      if (!spec.available) continue;
      const key = `cells:${spec.layer_id}`;
      if (layersRef.current.has(key)) continue;
      const setting = layerSettingsRef.current[key];
      const layer = new CellsLayer({ spec, zIndex: layerZRef.current[key] ?? 11, visible: setting?.visible ?? spec.visible, opacity: setting?.opacity ?? spec.opacity });
      layersRef.current.set(key, layer);
      map.addLayer(layer);
      made.push(layer);
    }
    // the cell pointed at, once the pointer rests: its id and its type in each table
    const tip = document.createElement("div");
    tip.className = "puncta-tip cells-tip";
    tip.hidden = true;
    map.getViewport().appendChild(tip);
    let timer = 0;
    let asked = 0;
    const key = map.on("pointermove", (event) => {
      window.clearTimeout(timer);
      tip.hidden = true;
      const specs = (project.cells ?? []).filter((spec) => {
        const layer = layersRef.current.get(`cells:${spec.layer_id}`);
        return spec.available && layer instanceof CellsLayer && layer.getVisible();
      });
      if (!specs.length || event.dragging) return;
      const [x, y] = [event.coordinate[0], -event.coordinate[1]];
      const pixel = event.pixel;
      timer = window.setTimeout(async () => {
        const mine = ++asked;
        const lines: string[] = [];
        for (const spec of specs) {
          const url = new URL(spec.at_url, window.location.href);
          url.searchParams.set("x", x.toFixed(1));
          url.searchParams.set("y", y.toFixed(1));
          try {
            const got = (await (await fetch(url)).json()) as { cell: string | null; types?: Record<string, string | null> };
            if (!got.cell) continue;
            const types = Object.entries(got.types ?? {}).map(([id, v]) => `${spec.types.find((t) => t.types_id === id)?.label ?? id}: ${v ?? "none"}`);
            lines.push([`${spec.label} · cell ${got.cell}`, ...types].join(" · "));
          } catch {
            // no cell under the pointer that could be read
          }
        }
        if (mine !== asked || !lines.length) return;
        tip.textContent = lines.join("\n");
        // below a dot's tip, when one is shown
        tip.style.left = `${pixel[0] + 12}px`;
        tip.style.top = `${pixel[1] + 36}px`;
        tip.hidden = false;
      }, 180);
    });
    return () => {
      window.clearTimeout(timer);
      unByKey(key);
      tip.remove();
      for (const layer of made) {
        map.removeLayer(layer);
        layer.dispose();
        for (const [k, l] of layersRef.current) if (l === layer) layersRef.current.delete(k);
      }
    };
  }, [project]);

  useEffect(() => {
    for (const spec of project.cells ?? []) {
      const layer = layersRef.current.get(`cells:${spec.layer_id}`);
      const state = cellViewStates[spec.layer_id];
      if (!(layer instanceof CellsLayer) || !state) continue;
      const by = state.color_by;
      const data = by ? cellTypes[`${spec.layer_id}/${by}`] ?? null : null;
      const hidden = new Set(by ? state.hidden[by] ?? [] : []);
      layer.setStyle({
        color: state.color,
        fill: state.fill,
        dotSize: 3,
        selected: cellSelection?.layerId === spec.layer_id ? cellSelection.cells : null,
        gene: state.gene ? cellGenes[`${spec.layer_id}/${state.gene}`] ?? null : null,
        types: by && data ? { data, colors: typeColors(spec, by, data, state), hidden: data.categories.map((c) => hidden.has(c)), noneColor: NO_TYPE_COLOR, noneHidden: hidden.has("") } : null
      });
    }
  }, [cellViewStates, cellTypes, project, cellSelection, cellGenes]);

  // the cell pointed at (here or in an embedding): a ring at its centre
  const hoverLayerRef = useRef<VectorLayer<VectorSource<VectorFeature>> | null>(null);
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const source = new VectorSource<VectorFeature>({ wrapX: false });
    const layer = new VectorLayer({
      source,
      zIndex: 60,
      style: new Style({ image: new CircleStyle({ radius: 9, stroke: new Stroke({ color: "#ffffff", width: 2.5 }) }) })
    });
    map.addLayer(layer);
    hoverLayerRef.current = layer;
    return () => {
      map.removeLayer(layer);
      hoverLayerRef.current = null;
    };
  }, [project]);
  useEffect(() => {
    const source = hoverLayerRef.current?.getSource();
    if (!source) return;
    source.clear();
    const centres = hoverCell ? cellCentres[hoverCell.layerId] : null;
    if (!hoverCell || !centres) return;
    const x = centres.x[hoverCell.n];
    const y = centres.y[hoverCell.n];
    if (!Number.isNaN(x)) source.addFeature(new OlFeature(new OlPoint([x, -y])));
  }, [hoverCell, cellCentres]);

  // choosing cells on the map: the cell nearest a click (Explore, off any shape), the cells
  // whose centre is inside an outline drawn around them; the cell pointed at
  const gridsRef = useRef(new globalThis.Map<CellPoints, PointGrid>());
  const gridOf = (points: CellPoints): PointGrid => {
    let grid = gridsRef.current.get(points);
    if (!grid) {
      grid = new PointGrid(points, 512);
      gridsRef.current.set(points, grid);
    }
    return grid;
  };
  const shownCellLayers = (): CellLayerSpec[] => (project.cells ?? []).filter((spec) => {
    const layer = layersRef.current.get(`cells:${spec.layer_id}`);
    return spec.available && layer instanceof CellsLayer && layer.getVisible() && cellCentres[spec.layer_id];
  });
  const cellHandlersRef = useRef({ onCellHover, onCellChoose, shownCellLayers, gridOf, cellPicking, cellCentres });
  cellHandlersRef.current = { onCellHover, onCellChoose, shownCellLayers, gridOf, cellPicking, cellCentres };
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const nearest = (coordinate: number[], pixels: number) => {
      const resolution = map.getView().getResolution() ?? 1;
      for (const spec of cellHandlersRef.current.shownCellLayers()) {
        const grid = cellHandlersRef.current.gridOf(cellCentres[spec.layer_id]!);
        const n = grid.nearest(coordinate[0], -coordinate[1], pixels * resolution);
        if (n !== null) return { layerId: spec.layer_id, n };
      }
      return null;
    };
    let last: string | null = null;
    const move = map.on("pointermove", (event) => {
      const h = cellHandlersRef.current;
      if (event.dragging || !h.onCellHover) return;
      const resolution = map.getView().getResolution() ?? 1;
      // the cell at the pointer: its centre within about a cell's reach
      const found = nearest(event.coordinate, Math.max(8, 6 / resolution));
      const key = found ? `${found.layerId}/${found.n}` : null;
      if (key === last) return;
      last = key;
      for (const spec of h.shownCellLayers()) if (spec.layer_id !== found?.layerId) h.onCellHover(spec.layer_id, null);
      if (found) h.onCellHover(found.layerId, found.n);
    });
    const click = map.on("singleclick", (event) => {
      const h = cellHandlersRef.current;
      if (!h.cellPicking || !h.onCellChoose) return;
      const onShape = map.forEachFeatureAtPixel(event.pixel, () => true, { layerFilter: (l) => l instanceof VectorLayer && l !== hoverLayerRef.current, hitTolerance: 3 });
      if (onShape) return;
      const resolution = map.getView().getResolution() ?? 1;
      const found = nearest(event.coordinate, Math.max(8, 6 / resolution));
      const add = event.originalEvent.shiftKey || event.originalEvent.ctrlKey || event.originalEvent.metaKey;
      if (found) h.onCellChoose(found.layerId, [found.n], add ? "add" : "replace");
      else if (!add) for (const spec of h.shownCellLayers()) h.onCellChoose(spec.layer_id, [], "replace");
    });
    return () => {
      unByKey(move);
      unByKey(click);
    };
  }, [project, cellCentres]);
  // the lasso stays while it is on: made again mid-drag (each render, when it followed the
  // centres), it lost the outline being drawn and only clicks chose cells
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !cellLasso) return;
    const draw = new Draw({ type: "Polygon", freehand: true, style: LASSO_STYLE });
    const keys = trackModifiers(map.getTargetElement());
    draw.on("drawend", (event) => {
      const geometry = event.feature.getGeometry();
      if (!(geometry instanceof OlPolygon)) return;
      const outline = geometry.getCoordinates()[0].map(([x, y]) => [x, -y] as [number, number]);
      const h = cellHandlersRef.current;
      const how = keys.alt() ? "remove" : keys.shift() ? "add" : "replace";
      for (const spec of h.shownCellLayers()) {
        const inside = h.gridOf(h.cellCentres[spec.layer_id]!).inside(outline);
        h.onCellChoose?.(spec.layer_id, inside, how);
      }
    });
    map.addInteraction(draw);
    return () => {
      map.removeInteraction(draw);
      keys.dispose();
    };
  }, [cellLasso]);

  // the map follows its frame's size (an embedding opened beside it takes room)
  useEffect(() => {
    const target = targetRef.current;
    if (!target) return;
    const observer = new ResizeObserver(() => mapRef.current?.updateSize());
    observer.observe(target);
    return () => observer.disconnect();
  }, []);

  // transcripts as puncta: one WebGL layer each, drawn in the browser from the transcripts
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const made: PunctaLayer[] = [];
    for (const spec of project.transcripts ?? []) {
      if (!spec.available) continue;
      const key = `transcripts:${spec.layer_id}`;
      if (layersRef.current.has(key)) continue;
      const setting = layerSettingsRef.current[key];
      const layer = new PunctaLayer({
        spec,
        zIndex: layerZRef.current[key] ?? 12,
        visible: setting?.visible ?? spec.visible,
        opacity: setting?.opacity ?? spec.opacity,
        onStatus: (status) => onTranscriptStatusRef.current?.(spec.layer_id, status)
      });
      layersRef.current.set(key, layer);
      map.addLayer(layer);
      made.push(layer);
    }
    // a dot pointed at: its gene, plane and place
    const tip = document.createElement("div");
    tip.className = "puncta-tip";
    tip.hidden = true;
    map.getViewport().appendChild(tip);
    const names = new globalThis.Map<string, string[]>();
    for (const spec of project.transcripts ?? []) {
      if (!spec.available || !spec.names_url) continue;
      void fetch(new URL(spec.names_url, window.location.href))
        .then((r) => r.json())
        .then((n: string[]) => names.set(spec.layer_id, n))
        .catch(() => undefined);
    }
    const key = map.on("pointermove", (event) => {
      let shown = false;
      for (const spec of project.transcripts ?? []) {
        const layer = layersRef.current.get(`transcripts:${spec.layer_id}`);
        if (!(layer instanceof PunctaLayer) || !layer.getVisible()) continue;
        const resolution = map.getView().getResolution() ?? 1;
        const hit = layer.pick(event.coordinate, 6 * resolution);
        if (!hit) continue;
        const name = names.get(spec.layer_id)?.[hit.gene] ?? `gene ${hit.gene}`;
        tip.textContent = `${name} · plane ${hit.z} · x ${hit.x.toFixed(0)}, y ${hit.y.toFixed(0)}`;
        tip.style.left = `${event.pixel[0] + 12}px`;
        tip.style.top = `${event.pixel[1] + 12}px`;
        shown = true;
        break;
      }
      tip.hidden = !shown;
    });
    return () => {
      unByKey(key);
      tip.remove();
      for (const layer of made) {
        map.removeLayer(layer);
        layer.dispose();
        for (const [k, l] of layersRef.current) if (l === layer) layersRef.current.delete(k);
      }
    };
  }, [project]);

  useEffect(() => {
    for (const spec of project.transcripts ?? []) {
      const layer = layersRef.current.get(`transcripts:${spec.layer_id}`);
      const state = transcriptViewStates[spec.layer_id];
      if (!(layer instanceof PunctaLayer) || !state) continue;
      layer.setStyle({
        genes: state.genes.filter((g) => !g.hidden).map((g) => ({ index: g.gene.index, color: g.color, size: g.size })),
        all: state.all,
        planes: state.planes,
        scoreMin: state.score_min ?? null
      });
    }
  }, [transcriptViewStates, project]);

  // the expression layers: made when added, removed when taken out, each its own genes
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const [xmin, ymin, xmax, ymax] = project.coordinate_extent;
    const levels = overlayLevelCount(project);
    const tileSize = project.rasters.find((raster) => raster.available)?.tile_size ?? 256;
    const wanted = new Set(expressionLayers.map((item) => item.layerId));
    for (const [layerId] of expressionSourcesRef.current) {
      if (wanted.has(layerId)) continue;
      const layer = layersRef.current.get(expressionKey(layerId));
      if (layer) {
        map.removeLayer(layer);
        layer.dispose();
      }
      layersRef.current.delete(expressionKey(layerId));
      expressionSourcesRef.current.delete(layerId);
    }
    for (const { layerId, expression } of expressionLayers) {
      if (expressionSourcesRef.current.has(layerId)) continue;
      const source = new ViewerTileSource({
        projection: mapProjectionRef.current!,
        tileGrid: new TileGrid({
          extent: [xmin, -ymax, xmax, -ymin],
          origin: [xmin, -ymin],
          resolutions: viewResolutions(levels),
          tileSize
        }),
        tileUrlFunction: () => undefined,
        wrapX: false
      });
      const setting = layerSettingsRef.current[expressionKey(layerId)];
      const layer = createViewerTileLayer({
        source,
        visible: expression.available && (setting?.visible ?? expression.visible),
        opacity: setting?.opacity ?? expression.opacity,
        zIndex: layerZRef.current[expressionKey(layerId)] ?? 10
      });
      expressionSourcesRef.current.set(layerId, source);
      layersRef.current.set(expressionKey(layerId), layer);
      map.addLayer(layer);
    }
  }, [expressionLayers, project]);

  useEffect(() => {
    for (const { layerId, expression } of expressionLayers) {
      const source = expressionSourcesRef.current.get(layerId);
      if (!source) continue;
      const state = expressionViewStates[layerId];
      source.setTileUrlFunction((coordinate) =>
        expressionTileUrl(expression, state, overlayLevelCount(project), coordinate)
      );
      source.refresh();
    }
  }, [expressionViewStates, expressionLayers, project]);

  useEffect(() => {
    for (const [key, z] of Object.entries(layerZ)) layersRef.current.get(key)?.setZIndex(z);
  }, [layerZ]);

  useEffect(() => {
    const map = mapRef.current;
    const groupId = activeGroupId;
    if (!map || !groupId || !drawMode) return;
    const spec = groupSpecsRef.current.get(groupId);
    const source = sourcesRef.current.get(groupId);
    if (!spec || !groupIsEditable(groupId) || !source || !spec.geometry_types.includes(drawMode)) return;
    const olType = drawMode === "polygon" ? "Polygon" : drawMode === "point" ? "Point" : "LineString";
    const profileOutline = groupId === profileGroupId && olType === "Polygon";
    // Freehand traces the outlines of every polygon group, not only a profile's cells.
    const freehand = olType === "Polygon" && profileDrawing.freehand;
    const space = holdSpaceToPan(map.getTargetElement());
    const shift = trackShift(map.getTargetElement());
    const tracing = freehandTracing(freehand, space, sketchingRef);
    const draw = new Draw({
      source,
      type: olType,
      stopClick: true,
      condition: tracing.clickCondition,
      freehandCondition: tracing.condition
    });
    draw.on("drawstart", tracing.drawStarted);
    // Snapping pulls a traced outline onto every neighbouring edge it passes; only clicks snap.
    const snap = freehand ? null : new Snap({ source });
    draw.on("drawend", (event) => {
      const geometry = event.feature.getGeometry();
      const resolution = map.getView().getResolution();
      // A profile's outlines are always cleaned up; another group's when they were traced.
      if ((profileOutline || tracing.traced()) && geometry instanceof OlPolygon && resolution) {
        const { trimWidth, smoothing } = profileDrawingRef.current;
        try {
          const cleaned = cleanDrawnOutline(geometry.getCoordinates()[0], trimWidth * resolution, smoothing * resolution);
          if (cleaned) event.feature.setGeometry(new OlPolygon(cleaned));
        } catch {
          // An outline the clipping library cannot resolve is kept as drawn.
        }
      }
      const identifier = `annotation-${crypto.randomUUID().replaceAll("-", "")}`;
      const defaults = Object.fromEntries(
        spec.fields.map((field) => [field.name, structuredClone(field.default ?? (field.multiple ? [] : null))])
      );
      event.feature.setProperties({
        ...defaults,
        ...spec.fixed_properties,
        ...drawPropertiesRef.current,
        instance_id: identifier
      });
      event.feature.setId(identifier);
      event.feature.set("_bruegel_group", groupId, true);
      if (profileOutline) finishBoundary(source, event.feature, [], shift.held());
      else if (olType === "Polygon" && !settleInGroup(source, event.feature, shift.held())) {
        onOperationErrorRef.current(`The new outline lies inside other shapes of ${spec.label}; hold Shift while finishing it to cut it out of them instead.`);
        queueMicrotask(() => source.removeFeature(event.feature));
        return;
      }
      queueMicrotask(() => {
        setSelectedFeatures([event.feature], event.feature);
        emitGroup(groupId);
      });
    });
    map.addInteraction(draw);
    if (snap) map.addInteraction(snap);
    activeDrawRef.current = draw;
    trackSketch(draw);
    return () => {
      if (activeDrawRef.current === draw) {
        activeDrawRef.current = null;
        sketchingRef.current = false;
      }
      map.removeInteraction(draw);
      if (snap) map.removeInteraction(snap);
      space.dispose();
      shift.dispose();
    };
  }, [activeGroupId, drawMode, lockedGroupIdsKey, profileGroupId, profileDrawing.freehand]);

  useEffect(() => {
    const map = mapRef.current;
    // The profile's cells; without a profile, the shapes of the group being edited.
    const lassoGroupId = profileGroupId ?? activeGroupId;
    const source = lassoGroupId ? sourcesRef.current.get(lassoGroupId) : null;
    if (!map || !source || !lassoGroupId || !lassoMode) return;
    const draw = new Draw({ type: "Polygon", freehand: true });
    draw.on("drawend", (event) => {
      const lasso = event.feature.getGeometry();
      if (!lasso) return;
      const lassoCoordinates = polygonCoordinates(lasso);
      if (!lassoCoordinates) return;
      const cells = source.getFeatures().filter((feature) => {
        if (profileGroupId && feature.get("annotation_kind") !== "Cell") return false;
        const geometry = feature.getGeometry();
        if (geometry instanceof OlPoint) return lasso.intersectsCoordinate(geometry.getCoordinates());
        if (geometry instanceof OlLineString) return geometry.getCoordinates().every((point) => lasso.intersectsCoordinate(point));
        const coordinates = geometry ? polygonCoordinates(geometry) : null;
        if (!coordinates) return false;
        try {
          return clipPolygons("difference", coordinates, lassoCoordinates).length === 0;
        } catch {
          return false;
        }
      });
      setSelectedFeatures(cells, cells.length === 1 ? cells[0] : null);
    });
    map.addInteraction(draw);
    return () => {
      map.removeInteraction(draw);
    };
  }, [lassoMode, profileGroupId, activeGroupId]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !polygonOperation) return;
    const selected = profileGroupId
      ? focusedFeatureRef.current ?? (selectedFeatures().length === 1 ? selectedFeatures()[0] : null)
      : selectedFeatures().length === 1 ? selectedFeatures()[0] : null;
    const groupId = String(selected?.get("_bruegel_group") ?? "");
    const source = sourcesRef.current.get(groupId);
    const subject = selected?.getGeometry();
    if (!selected || !source || !groupIsEditable(groupId) || !subject) return;
    if (!polygonCoordinates(subject)) return;

    // Areas are traced like new outlines: freehand when that is on, and cleaned up the same way.
    const freehand = profileDrawing.freehand;
    const space = holdSpaceToPan(map.getTargetElement());
    const shift = trackShift(map.getTargetElement());
    const tracing = freehandTracing(freehand, space, sketchingRef);
    const draw = new Draw({ type: "Polygon", condition: tracing.clickCondition, freehandCondition: tracing.condition });
    draw.on("drawstart", tracing.drawStarted);
    const snap = freehand ? null : new Snap({ source });
    draw.on("drawstart", () => onOperationErrorRef.current(null));
    draw.on("drawend", (event) => {
      const currentSubject = selected.getGeometry();
      let operand = event.feature.getGeometry();
      const resolution = map.getView().getResolution();
      if (freehand && operand instanceof OlPolygon && resolution) {
        const { trimWidth, smoothing } = profileDrawingRef.current;
        try {
          const cleaned = cleanDrawnOutline(operand.getCoordinates()[0], trimWidth * resolution, smoothing * resolution);
          if (cleaned) operand = new OlPolygon(cleaned);
        } catch {
          // An outline the clipping library cannot resolve is used as drawn.
        }
      }
      if (!currentSubject || !operand) return;
      const subjectCoordinates = polygonCoordinates(currentSubject);
      const operandCoordinates = polygonCoordinates(operand);
      if (!subjectCoordinates || !operandCoordinates) return;
      try {
        const result = polygonClipping[polygonOperation](subjectCoordinates, operandCoordinates);
        if (result.length === 0) {
          onOperationErrorRef.current(
            "The polygon operation produced no geometry. Use Delete to remove a feature."
          );
          return;
        }
        selected.setGeometry(
          result.length === 1
            ? new OlPolygon(result[0] as number[][][])
            : new OlMultiPolygon(result as number[][][][])
        );
        // A shape grown by an added area is cleaned up as a new outline is.
        if (polygonOperation === "union" && groupId === profileGroupId) finishBoundary(source, selected, [], shift.held());
        else if (polygonOperation === "union") settleInGroup(source, selected, shift.held());
        emitGroup(groupId, true);
      } catch (error) {
        onOperationErrorRef.current(
          error instanceof Error ? error.message : "The polygon operation failed."
        );
      }
    });
    map.addInteraction(draw);
    if (snap) map.addInteraction(snap);
    activeDrawRef.current = draw;
    trackSketch(draw);
    return () => {
      if (activeDrawRef.current === draw) {
        activeDrawRef.current = null;
        sketchingRef.current = false;
      }
      map.removeInteraction(draw);
      if (snap) map.removeInteraction(snap);
      space.dispose();
      shift.dispose();
    };
  }, [polygonOperation, lockedGroupIdsKey, profileDrawing.freehand]);

  useEffect(() => {
    const map = mapRef.current;
    const selected = focusedFeatureRef.current ?? (selectedFeatures().length === 1 ? selectedFeatures()[0] : null);
    const groupId = String(selected?.get("_bruegel_group") ?? "");
    const source = sourcesRef.current.get(groupId);
    const subject = selected?.getGeometry();
    if (
      !map ||
      !splitNucleusMode ||
      !selected ||
      // in the profile's group only cells and nuclei split; in any other group every polygon does
      (groupId === profileGroupId && !["Cell", "Nucleus"].includes(String(selected.get("annotation_kind")))) ||
      !source ||
      !groupIsEditable(groupId) ||
      !subject ||
      !polygonCoordinates(subject)
    ) return;
    const splitSubject = selected;
    const splitSource = source;

    const cuts = new VectorSource<VectorFeature>({ wrapX: false });
    splitCutsRef.current = cuts;
    const cutLayer = new VectorLayer({
      source: cuts,
      style: new Style({
        stroke: new Stroke({ color: "#ffffff", width: 4, lineDash: [8, 5] })
      }),
      zIndex: 50
    });
    const draw = new Draw({ source: cuts, type: "LineString" });
    onOperationErrorRef.current(null);
    map.addLayer(cutLayer);
    map.addInteraction(draw);

    function handleCutKeys(event: KeyboardEvent): void {
      if ((event.key === "Backspace" || event.key === "Delete") && cuts.getFeatures().length > 0) {
        const target = event.target as HTMLElement | null;
        if (target?.closest("input, select, textarea, button, [contenteditable='true']")) return;
        event.preventDefault();
        cuts.removeFeature(cuts.getFeatures().at(-1)!);
        onOperationErrorRef.current(null);
        return;
      }
      if (event.key !== "Enter") return;
      const target = event.target as HTMLElement | null;
      if (target?.closest("input, select, textarea, button, [contenteditable='true']")) return;
      event.preventDefault();
      applyCuts();
    }

    function applyCuts(): void {
      const currentSubject = splitSubject.getGeometry();
      const subjectCoordinates = currentSubject ? polygonCoordinates(currentSubject) : null;
      const lines = cuts.getFeatures().flatMap((feature) => {
        const geometry = feature.getGeometry();
        return geometry instanceof OlLineString ? [geometry.getCoordinates()] : [];
      });
      if (!subjectCoordinates || lines.length === 0) {
        onOperationErrorRef.current("Draw at least one cut path across the focused boundary.");
        return;
      }
      try {
        const result = splitPolygonCoordinates(subjectCoordinates, lines);
        if (result.length < 2) {
          onOperationErrorRef.current("The cut paths must cross the boundary and divide it into at least two pieces.");
          return;
        }
        const properties = normalizeProperties(splitSubject);
        splitSource.removeFeature(splitSubject);
        const replacements = result.map((polygon) => {
          const identifier = `annotation-${crypto.randomUUID().replaceAll("-", "")}`;
          const replacement = new OlFeature<Geometry>({
            geometry: new OlPolygon(polygon as number[][][])
          });
          replacement.setProperties({ ...structuredClone(properties), instance_id: identifier });
          replacement.setId(identifier);
          replacement.set("_bruegel_group", groupId, true);
          return replacement;
        });
        splitSource.addFeatures(replacements);
        emitGroup(groupId);
        setSelectedFeatures(replacements, replacements[0]);
        onOperationErrorRef.current(null);
        onSplitCompleteRef.current();
      } catch (error) {
        onOperationErrorRef.current(
          error instanceof Error ? error.message : "The boundary split failed."
        );
      }
    }

    applySplitCutsRef.current = applyCuts;
    window.addEventListener("keydown", handleCutKeys);
    return () => {
      if (applySplitCutsRef.current === applyCuts) applySplitCutsRef.current = null;
      window.removeEventListener("keydown", handleCutKeys);
      map.removeInteraction(draw);
      map.removeLayer(cutLayer);
      if (splitCutsRef.current === cuts) splitCutsRef.current = null;
    };
  }, [splitNucleusMode, lockedGroupIdsKey]);

  useEffect(() => {
    const map = mapRef.current;
    const source = profileGroupId ? sourcesRef.current.get(profileGroupId) : null;
    const subject = focusedProfileCell();
    const subjectGeometry = subject?.getGeometry();
    const subjectCoordinates = subjectGeometry ? polygonCoordinates(subjectGeometry) : null;
    if (
      !map ||
      !source ||
      !profileGroupId ||
      !expandToGapMode ||
      !subject ||
      !subjectCoordinates ||
      !groupIsEditable(profileGroupId)
    ) return;
    onOperationErrorRef.current(null);

    function expandToGap(event: { coordinate: number[] }): void {
      const occupied = source!.getFeatures().flatMap((feature) => {
        if (!["Cell", "Empty"].includes(String(feature.get("annotation_kind") ?? ""))) return [];
        const geometry = feature.getGeometry();
        const coordinates = geometry ? polygonCoordinates(geometry) : null;
        return coordinates ? [coordinates] : [];
      });
      const [xmin, ymin, xmax, ymax] = project.coordinate_extent;
      try {
        const result = expandPolygonToEnclosedRegion(
          subjectCoordinates!,
          occupied,
          event.coordinate,
          [xmin, -ymax, xmax, -ymin]
        );
        if (!result) {
          onOperationErrorRef.current("Click an enclosed gap that touches the focused cell.");
          return;
        }
        subject!.setGeometry(
          result.length === 1
            ? new OlPolygon(result[0] as number[][][])
            : new OlMultiPolygon(result as number[][][][])
        );
        focusedFeatureRef.current = subject!;
        onOperationErrorRef.current(null);
        emitGroup(profileGroupId!, true);
        onExpandToCompleteRef.current();
      } catch (error) {
        onOperationErrorRef.current(
          error instanceof Error ? error.message : "The cell could not be expanded into that gap."
        );
      }
    }

    map.on("singleclick", expandToGap);
    return () => {
      map.un("singleclick", expandToGap);
    };
  }, [expandToGapMode, lockedGroupIdsKey]);

  // Each click unites or subtracts the cell or standalone nucleus under it with the focused cell straight away.
  useEffect(() => {
    const map = mapRef.current;
    const groupId = profileGroupId;
    if (!map || !groupId || !combineWithMode || !groupIsEditable(groupId)) return;
    const operation = combineWithMode;
    onOperationErrorRef.current(null);

    function combineAt(event: { pixel: number[] }): void {
      const subject = focusedProfileCell();
      if (!subject) {
        onOperationErrorRef.current("Select the cell to combine with first.");
        return;
      }
      const hits: VectorFeature[] = [];
      map!.forEachFeatureAtPixel(event.pixel, (feature) => {
        hits.push(feature as VectorFeature);
      }, { layerFilter: (layer) => layer.get("bruegelGroupId") === groupId, hitTolerance: 2 });
      // A standalone nucleus lies on top of whatever cell it sits in, so it wins the click.
      const operand =
        hits.find((feature) => feature.get("annotation_kind") === "Nucleus" && !feature.get("parent_cell_id")) ??
        hits.find((feature) => feature.get("annotation_kind") === "Cell" && feature !== subject);
      if (!operand) {
        onOperationErrorRef.current("Click another cell or a standalone nucleus to combine it with the focused cell.");
        return;
      }
      combineIntoCell(subject, [operand], operation);
    }

    map.on("singleclick", combineAt);
    return () => {
      map.un("singleclick", combineAt);
    };
  }, [combineWithMode, lockedGroupIdsKey]);

  useEffect(() => {
    const map = mapRef.current;
    const groupId = profileGroupId ?? "";
    const source = sourcesRef.current.get(groupId);
    if (
      !map ||
      !fillEmptyRegionType ||
      !source ||
      !groupIsEditable(groupId)
    ) return;
    onOperationErrorRef.current(null);

    function fillRegion(event: { coordinate: number[] }): void {
      const occupied = source!.getFeatures().flatMap((feature) => {
        if (!["Cell", "Empty"].includes(String(feature.get("annotation_kind") ?? ""))) return [];
        const geometry = feature.getGeometry();
        const coordinates = geometry ? polygonCoordinates(geometry) : null;
        return coordinates ? [coordinates] : [];
      });
      const [xmin, ymin, xmax, ymax] = project.coordinate_extent;
      try {
        const region = enclosedRegionAtPoint(
          occupied,
          event.coordinate,
          [xmin, -ymax, xmax, -ymin]
        );
        if (!region) {
          onOperationErrorRef.current(
            "That point is not inside a gap completely enclosed by cell or empty-region polygons."
          );
          return;
        }
        const identifier = `annotation-${crypto.randomUUID().replaceAll("-", "")}`;
        const feature = new OlFeature<Geometry>({ geometry: new OlPolygon(region as number[][][]) });
        feature.setProperties({
          annotation_kind: "Empty",
          empty_region_type: fillEmptyRegionType,
          cell_type: null,
          cell_type_candidates: [],
          parent_cell_id: null
        });
        feature.setId(identifier);
        feature.set("instance_id", identifier);
        feature.set("_bruegel_group", groupId, true);
        source!.addFeature(feature);
        emitGroup(groupId);
        setSelectedFeatures([feature], feature);
        onOperationErrorRef.current(null);
      } catch (error) {
        onOperationErrorRef.current(
          error instanceof Error ? error.message : "The enclosed region could not be filled."
        );
      }
    }

    map.on("singleclick", fillRegion);
    return () => {
      map.un("singleclick", fillRegion);
    };
  }, [fillEmptyRegionType, lockedGroupIdsKey, profileGroupId, project.coordinate_extent]);

  // While a tool takes clicks, a click never also selects the shape under it.
  const toolTakesClicks = Boolean(
    drawMode || lassoMode || polygonOperation || splitNucleusMode || fillEmptyRegionType || expandToGapMode || combineWithMode
  );
  useEffect(() => {
    selectRef.current?.setActive(!toolTakesClicks);
  }, [toolTakesClicks]);
  const cursorTool = combineWithMode
    ? `combine-${combineWithMode}`
    : fillEmptyRegionType || expandToGapMode
      ? "fill"
      : drawMode || lassoMode || polygonOperation || splitNucleusMode
        ? "draw"
        : vertexMode ? `vertex-${vertexMode}` : cellLasso ? "cell-lasso" : undefined;

  return (
    <>
      <div
        ref={targetRef}
        className="map-target"
        data-tool={cursorTool}
        aria-label="Annotation image map"
        tabIndex={0}
      />
      {suggestionLabel && createPortal(suggestionLabel.content, labelElement)}
    </>
  );
});
