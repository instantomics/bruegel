import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import type { Feature as GeoJsonFeature, FeatureCollection } from "geojson";
import Collection from "ol/Collection";
import OlFeature, { type FeatureLike } from "ol/Feature";
import GeoJSON from "ol/format/GeoJSON";
import OlMultiPolygon from "ol/geom/MultiPolygon";
import OlPolygon from "ol/geom/Polygon";
import OlMap from "ol/Map";
import View from "ol/View";
import { defaults as defaultControls } from "ol/control";
import { defaults as defaultInteractions, Draw, Modify, Select, Snap } from "ol/interaction";
import { altKeyOnly, primaryAction, shiftKeyOnly, singleClick } from "ol/events/condition";
import { createEmpty, extend } from "ol/extent";
import TileLayer from "ol/layer/Tile";
import VectorLayer from "ol/layer/Vector";
import Projection from "ol/proj/Projection";
import { addCoordinateTransforms } from "ol/proj";
import TileImage from "ol/source/TileImage";
import VectorSource from "ol/source/Vector";
import { Circle as CircleStyle, Fill, Stroke, Style } from "ol/style";
import TileGrid from "ol/tilegrid/TileGrid";
import type Geometry from "ol/geom/Geometry";
import * as polygonClipping from "polygon-clipping";
import { annotationColor, missingRequiredFields } from "./displayColors";
import type {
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
  ProjectDetail,
  SelectedAnnotation,
  VectorGroupSpec
} from "./types";

export interface LoadedGroup {
  spec: VectorGroupSpec;
  payload: GroupPayload;
}

interface MapEditorProps {
  project: ProjectDetail;
  groups: LoadedGroup[];
  layerSettings: LayerSettings;
  expressionViewStates: ExpressionViewStates;
  overlayViewStates: OverlayViewStates;
  activeGroupId: string | null;
  drawMode: GeometryKind | null;
  drawProperties: Record<string, string | number | boolean | null>;
  polygonOperation: PolygonOperation | null;
  vertexDeleteMode: boolean;
  bulkSelectMode: boolean;
  lockedGroupIds: string[];
  onGroupChange: (groupId: string, geojson: FeatureCollection) => void;
  onSelectionChange: (selection: SelectedAnnotation[]) => void;
  onCoordinateChange: (coordinate: string) => void;
  onOperationError: (message: string | null) => void;
}

export interface MapEditorHandle {
  deleteSelected: () => void;
  updateSelectedProperty: (
    name: string,
    value: string | number | boolean | null,
    groupId?: string
  ) => void;
  updateSelectedProperties: (
    properties: Record<string, string | number | boolean | null>,
    groupId?: string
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
}

type VectorFeature = OlFeature<Geometry>;
type BruegelVectorLayer = VectorLayer<VectorSource<VectorFeature>>;

const geojsonFormat = new GeoJSON();

function rasterKey(id: string): string {
  return `raster:${id}`;
}

function overlayKey(id: string): string {
  return `overlay:${id}`;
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

function expressionTileUrl(
  expression: ExpressionLayerSpec,
  state: ExpressionViewState | undefined,
  levelCount: number,
  tileCoordinate: number[] | null
): string | undefined {
  const vmin = Number(state?.vmin);
  const vmax = Number(state?.vmax);
  if (
    !expression.available ||
    !state?.feature ||
    state.vmin.trim() === "" ||
    state.vmax.trim() === "" ||
    !Number.isFinite(vmin) ||
    !Number.isFinite(vmax) ||
    vmax <= vmin
  ) {
    return undefined;
  }
  const path = tileUrl(expression.tile_url, levelCount, tileCoordinate)?.replaceAll(
    "{feature_index}",
    String(state.feature.feature_index)
  );
  if (!path) return undefined;
  const separator = path.includes("?") ? "&" : "?";
  return `${path}${separator}vmin=${encodeURIComponent(state.vmin)}&vmax=${encodeURIComponent(state.vmax)}`;
}

function overlayTileUrl(
  overlay: OverlayLayerSpec,
  state: OverlayViewState | undefined,
  levelCount: number,
  tileCoordinate: number[] | null
): string | undefined {
  const categories = (state?.groups ?? []).flatMap((group) =>
    group.genes.map((gene) => ({ ...gene, color: group.color, size: group.size }))
  );
  if (overlay.category_tile_url && categories.length === 0) return undefined;
  const template = categories.length > 0 ? overlay.category_tile_url : overlay.tile_url;
  if (!template) return undefined;
  const path = tileUrl(template, levelCount, tileCoordinate);
  if (!path || categories.length === 0) return path;
  const requestUrl = new URL(path, window.location.href);
  for (const category of categories) {
    requestUrl.searchParams.append("gene", category.name);
    requestUrl.searchParams.append("color", category.color);
    requestUrl.searchParams.append("size", String(category.size));
  }
  return requestUrl.toString();
}

function vectorStyle(spec: VectorGroupSpec): (feature: FeatureLike) => Style | Style[] {
  const styles = new globalThis.Map<string, Style>();
  const incompleteStyle = new Style({
    stroke: new Stroke({ color: "#ff5a36", width: 5, lineDash: [4, 4] }),
    image: new CircleStyle({
      radius: 8,
      fill: new Fill({ color: "#ff5a36" }),
      stroke: new Stroke({ color: "#ffffff", width: 2 })
    })
  });
  return (feature) => {
    const color = annotationColor(
      spec,
      feature.get("annotation_kind"),
      feature.get("cell_type")
    );
    let style = styles.get(color);
    if (!style) {
      style = new Style({
        stroke: new Stroke({
          color,
          width: spec.editable ? 2.2 : 1.7,
          lineDash: spec.editable ? undefined : [7, 5]
        }),
        fill: new Fill({ color: `${color}24` }),
        image: new CircleStyle({
          radius: spec.editable ? 5 : 4,
          fill: new Fill({ color }),
          stroke: new Stroke({ color: "#ffffff", width: 1.5 })
        })
      });
      styles.set(color, style);
    }
    const properties = Object.fromEntries(
      Object.entries(feature.getProperties()).filter(([name]) => !name.startsWith("_bruegel_"))
    );
    return missingRequiredFields(spec, properties).length > 0
      ? [incompleteStyle, style]
      : style;
  };
}

function cleanClone(feature: VectorFeature): VectorFeature {
  const clone = feature.clone();
  clone.setId(feature.getId());
  clone.unset("_bruegel_group", true);
  clone.unset("_bruegel_selection_id", true);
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

function normalizeProperties(feature: VectorFeature): Record<string, string | number | boolean | null> {
  const properties: Record<string, string | number | boolean | null> = {};
  for (const [name, value] of Object.entries(feature.getProperties())) {
    if (name === feature.getGeometryName() || name.startsWith("_bruegel_")) continue;
    if (value === null || ["string", "number", "boolean"].includes(typeof value)) {
      properties[name] = value as string | number | boolean | null;
    }
  }
  return properties;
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
    expressionViewStates,
    overlayViewStates,
    activeGroupId,
    drawMode,
    drawProperties,
    polygonOperation,
    vertexDeleteMode,
    bulkSelectMode,
    lockedGroupIds,
    onGroupChange,
    onSelectionChange,
    onCoordinateChange,
    onOperationError
  },
  ref
) {
  const targetRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<OlMap | null>(null);
  const mapProjectionRef = useRef<Projection | null>(null);
  const canonicalProjectionRef = useRef<Projection | null>(null);
  const layersRef = useRef(new globalThis.Map<string, TileLayer<TileImage> | BruegelVectorLayer>());
  const expressionSourcesRef = useRef(new globalThis.Map<string, TileImage>());
  const sourcesRef = useRef(new globalThis.Map<string, VectorSource<VectorFeature>>());
  const groupSpecsRef = useRef(new globalThis.Map(groups.map((group) => [group.spec.group_id, group.spec])));
  const lockedGroupIdsRef = useRef(new Set(lockedGroupIds));
  const selectRef = useRef<Select | null>(null);
  const modifyFeaturesRef = useRef(new Collection<VectorFeature>());
  const activeGroupRef = useRef(activeGroupId);
  const drawPropertiesRef = useRef(drawProperties);
  const onGroupChangeRef = useRef(onGroupChange);
  const onSelectionChangeRef = useRef(onSelectionChange);
  const onCoordinateChangeRef = useRef(onCoordinateChange);
  const onOperationErrorRef = useRef(onOperationError);
  const vertexDeleteModeRef = useRef(vertexDeleteMode);
  const bulkSelectModeRef = useRef(bulkSelectMode);

  activeGroupRef.current = activeGroupId;
  drawPropertiesRef.current = drawProperties;
  onGroupChangeRef.current = onGroupChange;
  onSelectionChangeRef.current = onSelectionChange;
  onCoordinateChangeRef.current = onCoordinateChange;
  onOperationErrorRef.current = onOperationError;
  vertexDeleteModeRef.current = vertexDeleteMode;
  bulkSelectModeRef.current = bulkSelectMode;
  lockedGroupIdsRef.current = new Set(lockedGroupIds);
  const lockedGroupIdsKey = lockedGroupIds.join("\0");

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

  function emitSelection(): void {
    const features = selectedFeatures();
    const modifyFeatures = modifyFeaturesRef.current;
    modifyFeatures.clear();
    if (features.length === 1) {
      const groupId = String(features[0].get("_bruegel_group") ?? "");
      if (groupIsEditable(groupId)) modifyFeatures.push(features[0]);
    }
    onSelectionChangeRef.current(
      features.flatMap((feature) => {
        const selection = selectionFor(feature, features.length === 1);
        return selection ? [selection] : [];
      })
    );
  }

  function emitGroup(groupId: string): void {
    onGroupChangeRef.current(groupId, serializeSource(groupId));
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

  useImperativeHandle(ref, () => ({
    deleteSelected() {
      const changedGroups = new Set<string>();
      for (const feature of selectedFeatures()) {
        const groupId = String(feature.get("_bruegel_group") ?? "");
        if (!groupIsEditable(groupId)) continue;
        sourcesRef.current.get(groupId)?.removeFeature(feature);
        changedGroups.add(groupId);
      }
      selectRef.current?.getFeatures().clear();
      emitSelection();
      for (const groupId of changedGroups) emitGroup(groupId);
    },
    updateSelectedProperty(name, value, targetGroupId) {
      const changedGroups = new Set<string>();
      for (const feature of selectedFeatures()) {
        const groupId = String(feature.get("_bruegel_group") ?? "");
        const spec = groupSpecsRef.current.get(groupId);
        if (targetGroupId && groupId !== targetGroupId) continue;
        if (!groupIsEditable(groupId) || !spec?.fields.some((field) => field.name === name)) continue;
        if (name === "cell_type" && feature.get("annotation_kind") === "Nucleus") continue;
        if (Object.is(feature.get(name), value)) continue;
        feature.set(name, value);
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
              !Object.is(feature.get(name), properties[name])
            );
          })
        );
        if (Object.keys(allowed).length === 0) continue;
        feature.setProperties(allowed);
        changedGroups.add(groupId);
      }
      for (const groupId of changedGroups) emitGroup(groupId);
    },
    replaceGroup(groupId, geojson) {
      const source = sourcesRef.current.get(groupId);
      if (!source) return;
      const selection = selectRef.current?.getFeatures();
      if (selection) {
        for (const feature of [...selection.getArray()]) {
          if (feature.get("_bruegel_group") === groupId) selection.remove(feature);
        }
        emitSelection();
      }
      source.clear(true);
      source.addFeatures(readGroupFeatures(groupId, geojson));
    },
    selectFeature(groupId, featureId) {
      const source = sourcesRef.current.get(groupId);
      const feature = source
        ?.getFeatures()
        .find((candidate) => featureIdentifier(candidate) === featureId);
      if (!feature) return;
      selectRef.current?.getFeatures().clear();
      selectRef.current?.getFeatures().push(feature);
      emitSelection();
      const geometry = feature.getGeometry();
      if (geometry) {
        mapRef.current?.getView().fit(geometry.getExtent(), {
          padding: [90, 90, 90, 90],
          duration: 220,
          maxZoom: 8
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
          maxZoom: 8
        });
      }
    }
  }));

  useEffect(() => {
    if (!targetRef.current) return;
    const [xmin, ymin, xmax, ymax] = project.coordinate_extent;
    const extent: [number, number, number, number] = [xmin, -ymax, xmax, -ymin];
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

    const allLayers: Array<TileLayer<TileImage> | BruegelVectorLayer> = [];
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
      const layer = new TileLayer({
        source: new TileImage({
          projection: mapProjection,
          tileGrid,
          tileUrlFunction: (coordinate) => tileUrl(raster.tile_url, raster.level_count, coordinate),
          wrapX: false,
          transition: 0
        }),
        preload: 1,
        visible: raster.visible,
        opacity: raster.opacity
      });
      layersRef.current.set(rasterKey(raster.raster_id), layer);
      allLayers.push(layer);
    }

    for (const overlay of project.overlays) {
      if (!overlay.available) continue;
      const tileGrid = new TileGrid({
        extent,
        origin: [xmin, -ymin],
        resolutions: resolutions(overlayLevels),
        tileSize: defaultTileSize
      });
      const layer = new TileLayer({
        source: new TileImage({
          projection: mapProjection,
          tileGrid,
          tileUrlFunction: (coordinate) =>
            overlayTileUrl(
              overlay,
              overlayViewStates[overlay.overlay_id],
              overlayLevels,
              coordinate
            ),
          wrapX: false
        }),
        visible: overlay.visible,
        opacity: overlay.opacity
      });
      layersRef.current.set(overlayKey(overlay.overlay_id), layer);
      allLayers.push(layer);
    }

    for (const expression of project.expressions) {
      const tileGrid = new TileGrid({
        extent,
        origin: [xmin, -ymin],
        resolutions: resolutions(overlayLevels),
        tileSize: defaultTileSize
      });
      const source = new TileImage({
        projection: mapProjection,
        tileGrid,
        tileUrlFunction: (coordinate) => expressionTileUrl(
          expression,
          expressionViewStates[expression.expression_id],
          overlayLevels,
          coordinate
        ),
        wrapX: false
      });
      const layer = new TileLayer({
        source,
        visible: expression.available && expression.visible,
        opacity: expression.opacity
      });
      expressionSourcesRef.current.set(expression.expression_id, source);
      layersRef.current.set(expressionKey(expression.expression_id), layer);
      allLayers.push(layer);
    }

    for (const group of groups) {
      const source = new VectorSource<VectorFeature>({ wrapX: false });
      sourcesRef.current.set(group.spec.group_id, source);
      source.addFeatures(readGroupFeatures(group.spec.group_id, group.payload.geojson));
      const layer = new VectorLayer({
        source,
        style: vectorStyle(group.spec),
        visible: group.spec.visible,
        opacity: group.spec.opacity,
        properties: { bruegelGroupId: group.spec.group_id }
      });
      layersRef.current.set(groupKey(group.spec.group_id), layer);
      allLayers.push(layer);
    }

    const map = new OlMap({
      target: targetRef.current,
      layers: allLayers,
      controls: defaultControls({ rotate: false }),
      interactions: defaultInteractions({ altShiftDragRotate: false, pinchRotate: false }),
      view: new View({
        projection: mapProjection,
        center: [(xmin + xmax) / 2, -(ymin + ymax) / 2],
        extent,
        resolutions: resolutions(maximumLevels),
        constrainResolution: false,
        showFullExtent: true
      })
    });
    map.getView().fit(extent, { padding: [24, 24, 24, 24] });

    const coarsePointer = window.matchMedia("(pointer: coarse)").matches;
    const select = new Select({
      layers: (layer) => Boolean(layer.get("bruegelGroupId")),
      hitTolerance: coarsePointer ? 14 : 7,
      toggleCondition: (event) => shiftKeyOnly(event) || bulkSelectModeRef.current
    });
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
        return groupIsEditable(groupId) && primaryAction(event);
      },
      deleteCondition: (event) =>
        singleClick(event) && (vertexDeleteModeRef.current || altKeyOnly(event)),
      insertVertexCondition: () => !vertexDeleteModeRef.current,
      style: () => (vertexDeleteModeRef.current ? deleteVertexStyle : modifyStyle)
    });
    select.on("select", () => {
      emitSelection();
    });
    modify.on("modifyend", (event) => {
      const groupIds = new Set(
        event.features
          .getArray()
          .map((feature) => String(feature.get("_bruegel_group") ?? ""))
          .filter(Boolean)
      );
      for (const groupId of groupIds) emitGroup(groupId);
    });
    map.addInteraction(select);
    map.addInteraction(modify);
    map.on("pointermove", (event) => {
      const [x, y] = event.coordinate;
      onCoordinateChangeRef.current(`x ${x.toFixed(1)}  y ${(-y).toFixed(1)}`);
    });
    map.getViewport().addEventListener("mouseleave", () => onCoordinateChangeRef.current("x --  y --"));

    mapRef.current = map;
    selectRef.current = select;
    return () => {
      select.getFeatures().clear();
      emitSelection();
      map.setTarget(undefined);
      mapRef.current = null;
      selectRef.current = null;
      modifyFeaturesRef.current.clear();
      layersRef.current.clear();
      expressionSourcesRef.current.clear();
      sourcesRef.current.clear();
    };
  }, [project.project_id]);

  useEffect(() => {
    for (const [key, setting] of Object.entries(layerSettings)) {
      const layer = layersRef.current.get(key);
      layer?.setVisible(setting.visible);
      layer?.setOpacity(setting.opacity);
    }
  }, [layerSettings]);

  useEffect(() => {
    for (const overlay of project.overlays) {
      const layer = layersRef.current.get(overlayKey(overlay.overlay_id));
      const source = layer instanceof TileLayer ? layer.getSource() : null;
      if (!source) continue;
      const state = overlayViewStates[overlay.overlay_id];
      source.setTileUrlFunction((coordinate) =>
        overlayTileUrl(overlay, state, overlayLevelCount(project), coordinate)
      );
      source.refresh();
    }
  }, [overlayViewStates, project]);

  useEffect(() => {
    for (const expression of project.expressions) {
      const source = expressionSourcesRef.current.get(expression.expression_id);
      if (!source) continue;
      const state = expressionViewStates[expression.expression_id];
      source.setTileUrlFunction((coordinate) =>
        expressionTileUrl(expression, state, overlayLevelCount(project), coordinate)
      );
      source.refresh();
    }
  }, [expressionViewStates, project]);

  useEffect(() => {
    const map = mapRef.current;
    const groupId = activeGroupId;
    if (!map || !groupId || !drawMode) return;
    const spec = groupSpecsRef.current.get(groupId);
    const source = sourcesRef.current.get(groupId);
    if (!spec || !groupIsEditable(groupId) || !source || !spec.geometry_types.includes(drawMode)) return;
    const olType = drawMode === "polygon" ? "Polygon" : drawMode === "point" ? "Point" : "LineString";
    const draw = new Draw({ source, type: olType });
    const snap = new Snap({ source });
    draw.on("drawend", (event) => {
      const identifier = `annotation-${crypto.randomUUID().replaceAll("-", "")}`;
      const defaults = Object.fromEntries(spec.fields.map((field) => [field.name, field.default ?? null]));
      event.feature.setProperties({
        ...defaults,
        ...spec.fixed_properties,
        ...drawPropertiesRef.current,
        instance_id: identifier
      });
      event.feature.setId(identifier);
      event.feature.set("_bruegel_group", groupId, true);
      queueMicrotask(() => {
        selectRef.current?.getFeatures().clear();
        selectRef.current?.getFeatures().push(event.feature);
        emitSelection();
        emitGroup(groupId);
      });
    });
    map.addInteraction(draw);
    map.addInteraction(snap);
    return () => {
      map.removeInteraction(draw);
      map.removeInteraction(snap);
    };
  }, [activeGroupId, drawMode, lockedGroupIdsKey]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !polygonOperation) return;
    const selected = selectedFeatures().length === 1 ? selectedFeatures()[0] : null;
    const groupId = String(selected?.get("_bruegel_group") ?? "");
    const source = sourcesRef.current.get(groupId);
    const subject = selected?.getGeometry();
    if (!selected || !source || !groupIsEditable(groupId) || !subject) return;
    if (!polygonCoordinates(subject)) return;

    const draw = new Draw({ type: "Polygon" });
    const snap = new Snap({ source });
    draw.on("drawstart", () => onOperationErrorRef.current(null));
    draw.on("drawend", (event) => {
      const currentSubject = selected.getGeometry();
      const operand = event.feature.getGeometry();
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
        emitSelection();
        emitGroup(groupId);
      } catch (error) {
        onOperationErrorRef.current(
          error instanceof Error ? error.message : "The polygon operation failed."
        );
      }
    });
    map.addInteraction(draw);
    map.addInteraction(snap);
    return () => {
      map.removeInteraction(draw);
      map.removeInteraction(snap);
    };
  }, [polygonOperation, lockedGroupIdsKey]);

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key !== "Delete" && event.key !== "Backspace") return;
      const target = event.target as HTMLElement | null;
      if (target?.closest("input, select, textarea, button")) return;
      const features = selectedFeatures();
      if (!features.some((feature) => {
        const groupId = String(feature.get("_bruegel_group") ?? "");
        return groupIsEditable(groupId);
      })) return;
      event.preventDefault();
      const changedGroups = new Set<string>();
      for (const feature of features) {
        const groupId = String(feature.get("_bruegel_group") ?? "");
        if (!groupIsEditable(groupId)) continue;
        sourcesRef.current.get(groupId)?.removeFeature(feature);
        changedGroups.add(groupId);
      }
      selectRef.current?.getFeatures().clear();
      emitSelection();
      for (const groupId of changedGroups) emitGroup(groupId);
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  return (
    <div
      ref={targetRef}
      className="map-target"
      aria-label="Annotation image map"
      tabIndex={0}
    />
  );
});
