import type { Feature, FeatureCollection, Geometry, GeoJsonProperties } from "geojson";
import type { DepthAxis, DepthRange } from "./depth";

export type JsonPrimitive = string | number | boolean | null;
export type AnnotationValue = JsonPrimitive | JsonPrimitive[];

export interface AnnotationProgress {
  cells: number;
  typed_cells: number;
  nuclei: number;
  nuclei_without_cell: number;
  empty_regions: number;
  type_regions: number;
  area_fraction: number;
  proposals: number | null;
  proposals_in_cells: number | null;
  cell_types: string[];
  type_counts: Record<string, number>;
  edited_at: number | null;
}

export interface ProjectSummary {
  project_id: string;
  dataset_id: string;
  title: string;
  description: string;
  group_count: number;
  progress: AnnotationProgress | null;
  href: string;
}

export interface ProjectIndex {
  projects: ProjectSummary[];
  csrf_token: string;
  restart_available: boolean;
}

/** A channel of a fluorescence image: drawn in its colour from transparent at vmin to full at
 * vmax, the channels shown added up on black. */
export interface RasterChannelSpec {
  index: number;
  name: string;
  color: string;
  vmin: number;
  vmax: number;
  visible: boolean;
}

/** A channel as shown now (its range as typed). */
export interface RasterChannelState {
  index: number;
  name: string;
  color: string;
  vmin: string;
  vmax: string;
  visible: boolean;
}

export interface RasterChannelsState {
  channels: RasterChannelState[];
  /** the config's channels these began as: when the project names others, they start again */
  from: string;
}

export type RasterChannelStates = Record<string, RasterChannelsState>;

export interface TranscriptLayerGene {
  index: number;
  name: string;
  /** its transcripts in the whole section */
  total: number;
}

/** Transcripts as puncta (transcript_index.py): a tile's transcripts of the genes shown, each a
 * dot; zoomed out sampled per gene. */
export interface TranscriptLayerSpec {
  layer_id: string;
  label: string;
  available: boolean;
  visible: boolean;
  opacity: number;
  /** {level}/{x}/{y}, then ?genes=<i,j> or all=1, zmin, zmax */
  tile_url: string;
  search_url: string;
  resolve_url: string;
  names_url: string;
  tile_size: number;
  levels: number;
  transcripts: number;
  genes_count: number;
  planes: number[] | null;
  z_range: number[];
  gene_cap: number;
  all_cap: number;
  /** the certainties to choose from, the first all transcripts; empty without scores */
  certainty?: TranscriptCertainty[];
  genes: Array<{ gene: TranscriptLayerGene; color: string; size: number }>;
  diagnostics: string[];
}

/** A certainty to choose: transcripts at or above a score (null: all), the share of the genes'
 * transcripts that keeps, and of those the share likely misidentified (null without blanks). */
export interface TranscriptCertainty {
  score: number | null;
  kept: number;
  misidentified: number | null;
  /** a quality's step it is (Q ≥ 20), when the scores are a quality */
  label?: string | null;
}

/** A table of a segmentation's cells by type: each cell's type at ``url`` (binary). */
export interface CellTypesSpec {
  types_id: string;
  label: string;
  url: string;
  colors: Record<string, string>;
}

/** A segmentation's cells: outlines on the finest ``outline_levels`` levels, a dot a cell on
 * the coarser ones (cell_index.py). */
export interface CellLayerSpec {
  layer_id: string;
  label: string;
  available: boolean;
  visible: boolean;
  opacity: number;
  color: string;
  fill_opacity: number;
  tile_url: string;
  at_url: string;
  tile_size: number;
  levels: number;
  outline_levels: number;
  cells: number;
  repaired: number;
  dropped: number;
  plane: number | null;
  types: CellTypesSpec[];
  color_by: string | null;
  /** its embeddings (a UMAP, of all cells or a zoom of some), shown beside the map */
  embeddings: CellEmbeddingSpec[];
  /** each cell's centre, by the cell's number (binary) */
  centres_url: string;
  /** with counts by gene: genes by name (?q=), a gene's count in each cell (?name=) */
  gene_search_url?: string;
  gene_url?: string;
  diagnostics: string[];
}

export interface CellEmbeddingSpec {
  embedding_id: string;
  label: string;
  url: string;
}

/** A gene's count in each cell, by the cell's number, and how high it goes. */
export interface CellGeneData {
  gene: string;
  values: Float32Array;
  max: number;
  p99: number;
  nonzero: number;
}

/** Points of a segmentation's cells by the cell's number: x and y (NaN where none). */
export interface CellPoints {
  x: Float32Array;
  y: Float32Array;
  /** the points' extent, x0, y0, x1, y1 (null: none placed) */
  extent: [number, number, number, number] | null;
  placed: number;
}

/** Cells of one segmentation chosen together (on the map or in an embedding): a flag a cell. */
export interface CellSelection {
  layerId: string;
  cells: Uint8Array;
  count: number;
}

/** A table of types as read: the types, how many cells of each, each cell's type by its
 * number (``none``: no type). */
export interface CellTypesData {
  categories: string[];
  counts: number[];
  unmatched: number;
  codes: Uint16Array;
  none: number;
}

/** A cell layer as shown now: its colour, what colours it, how filled, the types hidden and
 * the colours changed, per table of types. */
export interface CellViewState {
  color: string;
  color_by: string | null;
  /** a gene colouring the cells by its count (instead of types; null: none) */
  gene?: string | null;
  fill: number;
  hidden: Record<string, string[]>;
  colors: Record<string, Record<string, string>>;
}

export type CellViewStates = Record<string, CellViewState>;

/** A puncta layer as shown now. */
export interface TranscriptViewState {
  genes: Array<{ gene: TranscriptLayerGene; color: string; size: number; hidden?: boolean }>;
  all: { enabled: boolean; color: string; size: number };
  planes: [number, number] | null;
  /** only transcripts at or above this score (certainty); null: all */
  score_min?: number | null;
  /** the start genes these began as: when the project names others, the layer starts again */
  from?: string;
}

export type TranscriptViewStates = Record<string, TranscriptViewState>;

export interface RasterLayerSpec {
  /** a fluorescence image's channels (none: a colour picture) */
  channel_display?: RasterChannelSpec[];
  /** a channel's histogram over the whole slide: {channel} */
  channel_histogram_url?: string;
  depth?: boolean;
  selected_depth?: DepthRange;
  raster_id: string;
  label: string;
  available: boolean;
  /** the image's channels: three for a colour picture (H&E) */
  channels?: number[];
  level_count: number;
  tile_size: number;
  visible: boolean;
  opacity: number;
  tile_url: string;
}

export interface OverlayLayerSpec {
  depth?: boolean;
  selected_depth?: DepthRange;
  overlay_id: string;
  label: string;
  available: boolean;
  n_points?: number;
  visible: boolean;
  opacity: number;
  tile_url: string;
  category_column?: string | null;
  category_scaling_required?: boolean;
  category_search_url?: string | null;
  category_tile_url?: string | null;
  // Registers a per-zone colour style for category tiles.
  category_style_url?: string | null;
  transcript_enrichment_url?: string | null;
  cell_density_url?: string | null;
}

export type TranscriptEnrichmentReferenceMode = "annotated_cells" | "field" | "annotation";

export interface AnnotationRegion {
  annotation_id: string;
  geometry: Geometry;
}

export interface TranscriptEnrichmentFeature {
  feature: string;
  target_count: number;
  reference_count: number;
  target_fraction: number;
  reference_fraction: number;
  log2_enrichment: number;
  p_value: number;
  adjusted_p_value: number;
}

export interface TranscriptEnrichmentResponse {
  depth?: DepthRange | null;
  overlay_id: string;
  target_annotation_id: string;
  reference_mode: TranscriptEnrichmentReferenceMode;
  reference_annotation_ids: string[];
  target_total: number;
  reference_total: number;
  tested_feature_count: number;
  features: TranscriptEnrichmentFeature[];
  warning: string;
}

export interface CellTranscriptDensityValue {
  annotation_id: string;
  count: number;
  area: number;
  density: number;
}

export interface CellTranscriptDensityResponse {
  depth?: DepthRange | null;
  overlay_id: string;
  feature: string;
  area_unit: string;
  area_scale: number;
  cells: CellTranscriptDensityValue[];
}

export type CellViewColorBy = "cell_type" | "gene_density";

export interface OverlayCategory {
  name: string;
  count: number;
  scaling_count?: number;
}

export interface OverlayCategorySearchResponse {
  categories: OverlayCategory[];
}

export interface TranscriptGene extends OverlayCategory {
  enabled: boolean;
  size: number;
}

export interface TranscriptColorGroup {
  id: string;
  name: string;
  color: string;
  size: number;
  enabled: boolean;
  genes: TranscriptGene[];
}

export interface OverlayViewState {
  groups: TranscriptColorGroup[];
  // A registered per-zone style that replaces the groups' colours in category tiles.
  style?: { digest: string; zonesRevision: string } | null;
}

export type OverlayViewStates = Record<string, OverlayViewState>;

export interface ExpressionLayerSpec {
  expression_id: string;
  label: string;
  available: boolean;
  diagnostics: string[];
  normalization: {
    /** log1p(count / library size * target_sum), or log1p(count) (bins of a few counts) */
    method: "log1p_library_size" | "log1p_count";
    layer: string;
    target_sum: number | null;
  } | null;
  visible: boolean;
  opacity: number;
  search_url: string;
  tile_url: string;
  /** Several genes at once: {z}/{x}/{y}, then ?gene=<index>:<rrggbb>:<low>:<high> per gene. */
  genes_tile_url?: string;
  /** A gene's histogram (values where it was counted): {feature_index}. */
  histogram_url?: string;
  /** A marker set's histogram: {features}, its genes' indices joined by "+". */
  set_histogram_url?: string;
  /** The genes named in a list: ?names=<a,b,c>. */
  resolve_url?: string;
  /** The slide's capture area, image pixels (x, y), clockwise. */
  outline?: number[][] | null;
  /** The genes the layer starts with (its project's config), the first on top. */
  genes?: ExpressionStartGene[];
}

export interface ExpressionStartGene {
  feature: ExpressionFeature;
  color: string;
  vmin: number;
  vmax: number;
  /** a marker set: its label and genes (``feature`` is its first) */
  set?: { name: string; features: ExpressionFeature[] } | null;
  /** its squares' size, times a bin's */
  size?: number | null;
  /** drawn when the layer opens (false: listed, switched on by its eye) */
  visible?: boolean;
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

/** One gene shown in the expression layer: its colour and the range from faint to full. */
export interface ExpressionGene {
  /** the gene; of a marker set its first gene */
  feature: ExpressionFeature;
  color: string;
  vmin: string;
  vmax: string;
  /** a marker set: its genes, drawn as one (their mean per bin) */
  set?: { name: string; features: ExpressionFeature[] };
  /** the squares' size, times a bin's (1 when not given) */
  size?: number;
  /** switched off: kept in the layer, not drawn */
  hidden?: boolean;
}

export interface ExpressionViewState {
  genes: ExpressionGene[];
  /** the start genes these began as (startGenesKey): when the project's config names others,
   * the layer starts from those again */
  from?: string;
}

export type ExpressionViewStates = Record<string, ExpressionViewState>;

export interface AnnotationField {
  name: string;
  label?: string;
  description?: string;
  value_type?: "str" | "int" | "float" | "bool";
  type?: "str" | "int" | "float" | "bool";
  choices?: JsonPrimitive[];
  default?: AnnotationValue;
  required?: boolean;
  multiple: boolean;
  minimum?: number;
  maximum?: number;
  min?: number;
  max?: number;
  step?: number;
}

export type GeometryKind = "polygon" | "point" | "path";
export type ProfileAnnotationKind = "Cell" | "Nucleus" | "Empty" | "Type region";
export type PolygonOperation = "union" | "intersection" | "difference";

export interface VectorGroupSpec {
  group_id: string;
  label: string;
  editable: boolean;
  geometry_types: GeometryKind[];
  fields: AnnotationField[];
  fixed_properties: Record<string, AnnotationValue>;
  color: string;
  visible: boolean;
  opacity: number;
  url: string;
  export_url: string | null;
  initial_available: boolean;
  initial_revision: string | null;
  draft_exists: boolean;
  import_initial_url: string | null;
  normalize_polygons_url: string | null;
  comparison?: {
    reference_group_id: string;
    type_mapping: Record<string, string[]>;
    provenance: Record<string, JsonPrimitive>;
  } | null;
  comparison_url?: string | null;
}

export type ComparisonStatus = "agreement" | "disagreement" | "untyped" | "unmatched_reference" | "unmatched_prediction";
export type ComparisonView = "predicted_types" | "manual_types" | "cell_matches" | "type_agreement";
export interface TypeAreaComparisonResult {
  reference_revision: string;
  prediction_revision: string;
  geojson: FeatureCollection;
  areas: Record<ComparisonStatus, number>;
  total_area: number;
}
export interface ComparisonFeatureStyle { color: string; status: ComparisonStatus; display?: "types" | "matches" }
export interface TypingComparisonRow {
  reference_id: string | null;
  prediction_id: string | null;
  reference_types: string[];
  accepted_types: string[];
  predicted_type: string | null;
  iou: number | null;
  probabilities: Record<string, number>;
  accepted_probability: number | null;
  status: ComparisonStatus;
}
export interface TypingComparisonResult {
  reference_group_id: string;
  prediction_group_id: string;
  reference_revision: string;
  prediction_revision: string;
  reference_count: number;
  prediction_count: number;
  matched_count: number;
  counts: Partial<Record<ComparisonStatus, number>>;
  rows: TypingComparisonRow[];
}

export interface ProjectDetail {
  depth_axis?: DepthAxis | null;
  /** The mode it opens in the first time, when the host says (ALN: exploration). */
  default_mode?: "annotation" | "exploration" | null;
  /** What the export button says, as the host words it. */
  export_label?: string | null;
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
  annotation_profile: {
    type: "cell_nucleus";
    group_id: string;
    nucleus_proposal_group_id: string | null;
    zone_group_id?: string | null;
    accept_nucleus_proposals_url: string | null;
  } | null;
  rasters: RasterLayerSpec[];
  /** transcripts as puncta, drawn in the browser */
  transcripts?: TranscriptLayerSpec[];
  cells?: CellLayerSpec[];
  overlays: OverlayLayerSpec[];
  expressions: ExpressionLayerSpec[];
  /** The layers' order its config gives, top first (raster:, overlay:, expression:, group: keys). */
  layer_order?: string[];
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
  diagnostics: AnnotationDiagnostic[];
}

export interface NucleusProposalAcceptResponse
  extends Pick<GroupPayload, "group_id" | "revision" | "geojson" | "diagnostics"> {
  added: number;
  skipped_occupied: number;
  skipped_overlap: number;
  skipped_empty: number;
  skipped_outside_viewport: number;
}

export interface PolygonNormalizationResponse
  extends Pick<GroupPayload, "group_id" | "revision" | "geojson" | "diagnostics"> {
  changed_feature_ids: string[];
}

export interface AnnotationDiagnostic {
  code: "multiple_containing_cells";
  nucleus_id: string;
  parent_cell_id: string;
  containing_cell_ids: string[];
}

export interface SelectedAnnotation {
  groupId: string;
  id: string;
  geometryType: string;
  properties: Record<string, AnnotationValue>;
  feature: Feature<Geometry | null, GeoJsonProperties>;
  focused?: boolean;
}

export interface LayerSetting {
  visible: boolean;
  opacity: number;
}

export type LayerSettings = Record<string, LayerSetting>;

export type ProfileDisplayMode = "type" | "uncertainty" | "uniform";
export type ProfileLineWeight = "standard" | "bold";
