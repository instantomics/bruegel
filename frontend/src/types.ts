import type { Feature, FeatureCollection, Geometry, GeoJsonProperties } from "geojson";

export type JsonPrimitive = string | number | boolean | null;

export interface ProjectSummary {
  project_id: string;
  title: string;
  description: string;
  raster_available: boolean;
  raster_count?: number;
  overlay_count?: number;
  group_count: number;
  href: string;
}

export interface ProjectIndex {
  projects: ProjectSummary[];
  csrf_token: string;
  restart_available: boolean;
}

export interface RasterLayerSpec {
  raster_id: string;
  label: string;
  available: boolean;
  level_count: number;
  tile_size: number;
  visible: boolean;
  opacity: number;
  tile_url: string;
}

export interface OverlayLayerSpec {
  overlay_id: string;
  label: string;
  available: boolean;
  n_points?: number;
  visible: boolean;
  opacity: number;
  tile_url: string;
  category_column?: string | null;
  category_search_url?: string | null;
  category_tile_url?: string | null;
}

export interface OverlayCategory {
  name: string;
  count: number;
}

export interface OverlayCategorySearchResponse {
  categories: OverlayCategory[];
}

export interface TranscriptColorGroup {
  id: string;
  color: string;
  size: number;
  genes: OverlayCategory[];
}

export interface OverlayViewState {
  groups: TranscriptColorGroup[];
}

export type OverlayViewStates = Record<string, OverlayViewState>;

export interface ExpressionLayerSpec {
  expression_id: string;
  label: string;
  available: boolean;
  diagnostics: string[];
  normalization: {
    method: "log1p_library_size";
    layer: string;
    target_sum: number;
  } | null;
  visible: boolean;
  opacity: number;
  search_url: string;
  tile_url: string;
}

export interface ExpressionFeature {
  feature_index: number;
  feature_id: string;
  feature_symbol: string | null;
  nonzero_count: number;
  default_vmin: number;
  default_vmax: number;
}

export interface ExpressionSearchResponse {
  features: ExpressionFeature[];
}

export interface ExpressionViewState {
  feature: ExpressionFeature | null;
  vmin: string;
  vmax: string;
}

export type ExpressionViewStates = Record<string, ExpressionViewState>;

export interface AnnotationField {
  name: string;
  label?: string;
  description?: string;
  value_type?: "str" | "int" | "float" | "bool";
  type?: "str" | "int" | "float" | "bool";
  choices?: JsonPrimitive[];
  default?: JsonPrimitive;
  required?: boolean;
  minimum?: number;
  maximum?: number;
  min?: number;
  max?: number;
  step?: number;
}

export type GeometryKind = "polygon" | "point" | "path";
export type PolygonOperation = "union" | "intersection" | "difference";

export interface VectorGroupSpec {
  group_id: string;
  label: string;
  editable: boolean;
  geometry_types: GeometryKind[];
  fields: AnnotationField[];
  fixed_properties: Record<string, JsonPrimitive>;
  color: string;
  visible: boolean;
  opacity: number;
  url: string;
  export_url: string | null;
  initial_available: boolean;
  initial_revision: string | null;
  draft_exists: boolean;
  import_initial_url: string | null;
}

export interface ProjectDetail {
  schema_version: number;
  project_id: string;
  title: string;
  description: string;
  coordinate_system: string;
  width: number;
  height: number;
  coordinate_extent: [number, number, number, number];
  axis_convention?: "x_y";
  units?: string;
  csrf_token: string;
  restart_available: boolean;
  rasters: RasterLayerSpec[];
  overlays: OverlayLayerSpec[];
  expressions: ExpressionLayerSpec[];
  groups: VectorGroupSpec[];
}

export interface GroupPayload {
  group_id: string;
  editable: boolean;
  origin: string;
  revision: string;
  initial_available: boolean;
  initial_revision: string | null;
  draft_exists: boolean;
  import_initial_url: string | null;
  geojson: FeatureCollection<Geometry, GeoJsonProperties>;
}

export interface SelectedAnnotation {
  groupId: string;
  id: string;
  geometryType: string;
  properties: Record<string, JsonPrimitive>;
  feature: Feature<Geometry | null, GeoJsonProperties>;
}

export interface LayerSetting {
  visible: boolean;
  opacity: number;
}

export type LayerSettings = Record<string, LayerSetting>;
