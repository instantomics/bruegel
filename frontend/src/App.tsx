import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { FeatureCollection, Geometry } from "geojson";
import {
  ApiError,
  acceptNucleusProposals,
  basePath,
  calculateCellTranscriptDensity,
  calculateTranscriptEnrichment,
  deleteColorProfile,
  exportReviewed,
  getColorProfiles,
  getDirectView,
  getGroup,
  getProject,
  getTypingComparison,
  getTypeAreaComparison,
  importGeneratedInitial,
  normalizeGroupPolygons,
  putGroup,
  putColorProfile,
  restartServer,
  searchExpressionFeatures,
  searchOverlayCategories,
  waitForRestart
} from "./api";
import { MapEditor, type MapEditorHandle } from "./MapEditor";
import { ProjectDashboard } from "./ProjectDashboard";
import { AnnotationAssistance } from "./AnnotationAssistance";
import { suggestionPending, useCellSuggestion } from "./cellSuggestion";
import { FloatingDepthControl, LayerDepthControl } from "./DepthControl";
import { depthProject, loadDepthPreferences, depthUrl, depthLabel, type DepthPreferences, type DepthRange } from "./depth";
import { ExploreTranscriptControl } from "./ExploreTranscriptControl";
import { TypingComparison } from "./TypingComparison";
import { CellGenesModal } from "./CellGenes";
import { MAX_OVERLAY_GENES } from "./overlaySemantics";
import {
  ANNOTATION_PALETTE,
  alignMarkerGroupColors,
  cellTypeChoices,
  cellTypeColor,
  emptyRegionTypeChoices,
  missingRequiredFields
} from "./displayColors";
import { Badge, Button, Notice, PanelHeader } from "./ui";
import { advanceTypeCommand, reconcileCellNucleusGeoJson, type TypeCommand } from "./profileSemantics";
import {
  activateRasterPlane,
  inferRasterPresentation,
  rasterDisplayLabel,
  type RasterStack
} from "./rasterStacks";
import { savedGroupNeedsRehydration } from "./saveSemantics";
import { robustDensityMaximum } from "./cellViewSemantics";
import {
  loadProfileViewPreferences,
  loadOverlayViewStates,
  mergeRestoredOverlayCategories,
  refreshRestoredOverlayCategories,
  restoredGeneNames,
  saveProfileViewPreferences,
  saveOverlayViewStates,
  loadViewerPreferences,
  saveViewerPreferences,
  type WorkingMode,
  type DisplayView
} from "./viewPreferences";
import type {
  AnnotationValue,
  AnnotationRegion,
  AnnotationField,
  CellTranscriptDensityResponse,
  CellViewColorBy,
  ExpressionFeature,
  ExpressionLayerSpec,
  ExpressionViewState,
  ExpressionViewStates,
  GeometryKind,
  GroupPayload,
  LayerSettings,
  NucleusProposalAcceptResponse,
  OverlayCategory,
  OverlayLayerSpec,
  OverlayViewState,
  OverlayViewStates,
  PolygonOperation,
  ProfileDisplayMode,
  ProfileAnnotationKind,
  ProfileLineWeight,
  ProjectDetail,
  SavedColorProfile,
  SelectedAnnotation,
  TranscriptEnrichmentReferenceMode,
  TranscriptEnrichmentResponse,
  VectorGroupSpec,
  ComparisonStatus,
  ComparisonFeatureStyle,
  ComparisonView,
  TypeAreaComparisonResult,
  TypingComparisonResult
} from "./types";

type SaveStatus = "clean" | "dirty" | "saving" | "error" | "conflict";
type AnnotationMode = "cell" | "nucleus" | "body" | "empty" | "type_region";

interface GroupDocument {
  spec: VectorGroupSpec;
  payload: GroupPayload;
  status: SaveStatus;
  version: number;
  error?: string;
  conflict?: GroupPayload;
}

interface GroupHistory {
  undo: FeatureCollection[];
  redo: FeatureCollection[];
}

type GroupLoadState = { status: "loading" } | { status: "error"; error: string };

const HISTORY_LIMIT = 50;
const DIRECT_TYPE_KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "-"];

function routeProjectId(): string | null {
  const route = window.location.pathname.slice(basePath.length);
  const match = route.match(/^\/annotations\/([^/]+)\/?$/);
  return match ? decodeURIComponent(match[1]) : null;
}

function routeDirectDescriptor(): string | null {
  const route = window.location.pathname.slice(basePath.length);
  if (!/^\/view\/?$/.test(route)) return null;
  return new URLSearchParams(window.location.search).get("descriptor");
}

function messageFrom(error: unknown): string {
  return error instanceof Error ? error.message : "An unexpected request error occurred";
}

function proposalSkipSummary(result: NucleusProposalAcceptResponse): string {
  const reasons = [
    result.skipped_occupied && `${result.skipped_occupied} occupied ${result.skipped_occupied === 1 ? "cell" : "cells"}`,
    result.skipped_overlap && `${result.skipped_overlap} with ≥50% nucleus overlap`,
    result.skipped_empty && `${result.skipped_empty} intersecting empty regions`,
    result.skipped_outside_viewport && `${result.skipped_outside_viewport} outside the selected view`
  ].filter(Boolean);
  return reasons.length > 0 ? `; skipped ${reasons.join(", ")}` : "";
}

function apiErrorGroupId(error: ApiError): string | null {
  if (!error.payload || typeof error.payload !== "object" || !("error" in error.payload)) return null;
  const body = (error.payload as { error?: unknown }).error;
  if (!body || typeof body !== "object" || !("details" in body)) return null;
  const details = (body as { details?: unknown }).details;
  if (!details || typeof details !== "object" || !("group_id" in details)) return null;
  const groupId = (details as { group_id?: unknown }).group_id;
  return typeof groupId === "string" ? groupId : null;
}

function RestartButton({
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

function initialLayerSettings(
  project: ProjectDetail,
  overlayViewStates: OverlayViewStates = {}
): LayerSettings {
  return Object.fromEntries([
    ...project.rasters.map((layer) => [
      `raster:${layer.raster_id}`,
      { visible: layer.available && layer.visible, opacity: layer.opacity }
    ]),
    ...project.overlays.map((layer) => [
      `overlay:${layer.overlay_id}`,
      {
        visible:
          layer.available &&
          (layer.visible || (overlayViewStates[layer.overlay_id]?.groups.length ?? 0) > 0),
        opacity: layer.opacity
      }
    ]),
    ...project.expressions.map((layer) => [
      `expression:${layer.expression_id}`,
      { visible: layer.available && layer.visible, opacity: layer.opacity }
    ]),
    ...project.groups.map((layer) => [
      `group:${layer.group_id}`,
      { visible: layer.visible, opacity: layer.opacity }
    ])
  ]);
}

function initialExpressionViewStates(project: ProjectDetail): ExpressionViewStates {
  return Object.fromEntries(
    project.expressions.map((expression) => [
      expression.expression_id,
      { feature: null, vmin: "", vmax: "" }
    ])
  );
}

function cellTypeShortcut(index: number): string | null {
  if (index < 9) return String(index + 1);
  if (index === 9) return "0";
  return null;
}

function incompleteFeatureIds(document: GroupDocument): string[] {
  return document.payload.geojson.features.flatMap((feature) => {
    const properties = (feature.properties ?? {}) as Record<string, AnnotationValue>;
    if (missingRequiredFields(document.spec, properties).length === 0) return [];
    const id = feature.id ?? properties.instance_id;
    return id === null || id === undefined ? [] : [String(id)];
  });
}

export function App() {
  const projectId = routeProjectId();
  const descriptor = routeDirectDescriptor();
  if (descriptor) return <Workbench projectId="direct-view" descriptor={descriptor} />;
  return projectId ? <Workbench projectId={projectId} /> : <ProjectDashboard />;
}

function Workbench({ projectId, descriptor }: { projectId: string; descriptor?: string }) {
  const returnTo = new URLSearchParams(window.location.search).get("return_to");
  const returnHref = returnTo && /^\/(?![\/\\])/.test(returnTo) ? returnTo : null;
  const [rawProject, setProject] = useState<ProjectDetail | null>(null);
  const [depthPreferences, setDepthPreferences] = useState<DepthPreferences | null>(null);
  const [appliedDepth, setAppliedDepth] = useState<DepthPreferences | null>(null);
  const project = useMemo(() => depthProject(rawProject, appliedDepth), [rawProject, appliedDepth]);
  const [depthLoading, setDepthLoading] = useState(false);
  const [densityAllDepths, setDensityAllDepths] = useState(false);
  useEffect(() => {
    if (!depthPreferences || !rawProject) return;
    const timer = window.setTimeout(() => setAppliedDepth(depthPreferences), 100);
    try { localStorage.setItem(`bruegel.depth.v1:${rawProject.project_id}`, JSON.stringify(depthPreferences)); } catch { /* Optional preference storage. */ }
    return () => window.clearTimeout(timer);
  }, [depthPreferences, rawProject]);
  function setLayerDepth(key: string, range: DepthRange | undefined) {
    setDepthPreferences(current => {
      if (!current) return current;
      const overrides = { ...current.overrides };
      if (range) overrides[key] = range; else delete overrides[key];
      return { ...current, overrides };
    });
  }
  const [documents, setDocuments] = useState<GroupDocument[] | null>(null);
  const [groupLoads, setGroupLoads] = useState<Record<string, GroupLoadState>>({});
  const groupRequestsRef = useRef(new Map<string, AbortController>());
  const [layerSettings, setLayerSettings] = useState<LayerSettings>({});
  const [rasterPlane, setRasterPlane] = useState<number | null>(null);
  const [expressionViewStates, setExpressionViewStates] = useState<ExpressionViewStates>({});
  const [workingMode, setWorkingMode] = useState<WorkingMode>("annotation");
  const [comparisonGroupId, setComparisonGroupId] = useState<string | null>(null);
  const [comparisonResult, setComparisonResult] = useState<TypingComparisonResult | null>(null);
  const [comparisonPending, setComparisonPending] = useState(false);
  const [comparisonError, setComparisonError] = useState<string | null>(null);
  const [comparisonFilter, setComparisonFilter] = useState<ComparisonStatus | "all">("all");
  const [comparisonView, setComparisonView] = useState<ComparisonView>(() => {
    const view = new URLSearchParams(window.location.search).get("comparison_view");
    return view === "manual_types" || view === "cell_matches" || view === "type_agreement" ? view : "predicted_types";
  });
  const [typeAreaResult, setTypeAreaResult] = useState<TypeAreaComparisonResult | null>(null);
  const comparisonGroup = project?.groups.find((group) => group.group_id === comparisonGroupId);
  const comparisonReferenceId = comparisonGroup?.comparison?.reference_group_id;
  const comparisonReference = documents?.find((doc) => doc.spec.group_id === comparisonReferenceId);
  const comparisonPrediction = documents?.find((doc) => doc.spec.group_id === comparisonGroupId);
  const [displayView, setDisplayView] = useState<DisplayView>("standard");
  const [segmentationGroupId, setSegmentationGroupId] = useState<string | null>(null);
  const [annotationOverlayStates, setAnnotationOverlayStates] = useState<OverlayViewStates>({});
  const [explorationOverlayStates, setExplorationOverlayStates] = useState<OverlayViewStates>({});
  const annotationColorSpec = project?.groups.find(
    (group) => group.group_id === project.annotation_profile?.group_id
  );
  const alignedAnnotationOverlayStates = useMemo(() => {
    if (!annotationColorSpec) return annotationOverlayStates;
    return Object.fromEntries(
      Object.entries(annotationOverlayStates).map(([overlayId, state]) => [
        overlayId,
        { ...state, groups: alignMarkerGroupColors(annotationColorSpec, state.groups) }
      ])
    );
  }, [annotationColorSpec, annotationOverlayStates]);
  const overlayViewStates = workingMode === "annotation" ? alignedAnnotationOverlayStates : explorationOverlayStates;
  const setOverlayViewStates = workingMode === "annotation" ? setAnnotationOverlayStates : setExplorationOverlayStates;
  const [overlayPreferencesReady, setOverlayPreferencesReady] = useState(false);
  const [pendingOverlayScaling, setPendingOverlayScaling] = useState<Set<string>>(new Set());
  const [activeGroupId, setActiveGroupId] = useState<string | null>(null);
  const [drawMode, setDrawMode] = useState<GeometryKind | null>(null);
  const [lassoMode, setLassoMode] = useState(false);
  const [annotationMode, setAnnotationMode] = useState<AnnotationMode | null>(null);
  const [defaultCellType, setDefaultCellType] = useState<string | null>("Uncertain");
  const [profileDisplayMode, setProfileDisplayMode] = useState<ProfileDisplayMode>("type");
  const [profileLineWeight, setProfileLineWeight] = useState<ProfileLineWeight>("standard");
  const emphasizedGroupId = workingMode !== "comparison" && displayView === "segmentation" ? segmentationGroupId : null;
  const [cellViewColorBy, setCellViewColorBy] = useState<CellViewColorBy>("cell_type");
  const [cellViewGene, setCellViewGene] = useState<OverlayCategory | null>(null);
  const [cellDensityState, setCellDensityState] = useState<{
    pending: boolean;
    result: CellTranscriptDensityResponse | null;
    error: string | null;
  }>({ pending: false, result: null, error: null });
  const [pulsingTranscriptGroups, setPulsingTranscriptGroups] = useState<Array<{
    overlayId: string;
    groupId: string;
  }>>([]);
  const [typeCommand, setTypeCommand] = useState<TypeCommand | null>(null);
  const [polygonOperation, setPolygonOperation] = useState<PolygonOperation | null>(null);
  const [splitNucleusMode, setSplitNucleusMode] = useState(false);
  const [emptyRegionType, setEmptyRegionType] = useState<string | null>(null);
  const [fillEmptyRegionType, setFillEmptyRegionType] = useState<string | null>(null);
  const [expandToGapMode, setExpandToGapMode] = useState(false);
  const [vertexDeleteMode, setVertexDeleteMode] = useState(false);
  const [bulkSelectMode, setBulkSelectMode] = useState(false);
  const [operationError, setOperationError] = useState<string | null>(null);
  const [enrichmentOpen, setEnrichmentOpen] = useState(false);
  const [cellGenesOpen, setCellGenesOpen] = useState(false);
  const [assistanceOpen, setAssistanceOpen] = useState(false);
  const [headerOpen, setHeaderOpen] = useState(false);
  const [toolHelp, setToolHelp] = useState<ToolHelpItem[] | null>(null);
  const [reviewRegions] = useState(() => parseReviewRegions(new URLSearchParams(window.location.search).get("regions")));
  const [reviewIndex, setReviewIndex] = useState(0);
  // Phones show one side panel at a time as a bottom sheet; null keeps the map at full height.
  const [mobilePanel, setMobilePanel] = useState<"layers" | "inspector" | "table" | null>(null);
  const [nucleusProposalState, setNucleusProposalState] = useState<{
    pending: boolean;
    message: string | null;
    error: boolean;
  }>({ pending: false, message: null, error: false });
  const [selections, setSelections] = useState<SelectedAnnotation[]>([]);
  const [tableOpen, setTableOpen] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [exportState, setExportState] = useState<{ groupId: string; message: string; error: boolean } | null>(null);
  const [importState, setImportState] = useState<{ groupId: string; message: string; error: boolean; pending: boolean } | null>(null);
  const [normalizationState, setNormalizationState] = useState<{ groupId: string; message: string; error: boolean; pending: boolean } | null>(null);
  const [historyRevision, setHistoryRevision] = useState(0);
  const documentsRef = useRef<GroupDocument[] | null>(null);
  const mapEditorRef = useRef<MapEditorHandle>(null);
  const coordinateRef = useRef<HTMLDivElement>(null);
  const cellTypeSearchRef = useRef<HTMLInputElement>(null);
  const historiesRef = useRef<Record<string, GroupHistory>>({});
  const savingGroupIdsRef = useRef(new Set<string>());
  documentsRef.current = documents;
  const selection = project?.annotation_profile
    ? selections.find((item) => item.focused) ?? (selections.length === 1 ? selections[0] : null)
    : selections.length === 1 ? selections[0] : null;
  const renderableOverlayViewStates = useMemo(
    () => Object.fromEntries(
      Object.entries(overlayViewStates).map(([overlayId, state]) => [
        overlayId,
        pendingOverlayScaling.has(overlayId) ? { groups: [] } : state
      ])
    ),
    [overlayViewStates, pendingOverlayScaling]
  );

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    setOverlayPreferencesReady(false);
    setGroupLoads({});
    (descriptor ? getDirectView(descriptor) : getProject(projectId))
      .then(async (detail) => {
        const groups = await Promise.all(
          detail.groups.filter((spec) =>
            spec.editable ||
            spec.group_id === detail.annotation_profile?.group_id ||
            spec.group_id === detail.annotation_profile?.nucleus_proposal_group_id
          ).map(async (spec): Promise<GroupDocument> => ({
            spec,
            payload: await getGroup(spec.url, controller.signal),
            status: "clean",
            version: 0
          }))
        );
        if (!active) return;
        const restoredOverlayStates = loadOverlayViewStates(detail);
        const restoredExplorationStates = loadOverlayViewStates(detail, "exploration");
        const viewerPreferences = loadViewerPreferences(detail);
        const query = new URLSearchParams(window.location.search);
        if (query.get("mode") === "comparison") viewerPreferences.mode = "comparison";
        setComparisonGroupId(query.has("candidate")
          ? detail.groups.find((group) => group.comparison_url && group.group_id === query.get("candidate"))?.group_id ?? null
          : detail.groups.find((group) => group.comparison_url)?.group_id ?? null);
        const scalingRefreshes = detail.overlays.flatMap((overlay) => {
          const names = [...new Set([
            ...restoredGeneNames(restoredOverlayStates[overlay.overlay_id]),
            ...restoredGeneNames(restoredExplorationStates[overlay.overlay_id])
          ])];
          return overlay.category_scaling_required && overlay.category_search_url && names.length > 0
            ? [{ overlay, names }]
            : [];
        });
        const profilePreferences = loadProfileViewPreferences(detail);
        setProject(detail);
        const depth = loadDepthPreferences(detail);
        setDepthPreferences(depth);
        setAppliedDepth(depth);
        setDocuments(groups);
        documentsRef.current = groups;
        const rasterPresentation = inferRasterPresentation(detail.rasters);
        const restoredLayerSettings = {
          ...initialLayerSettings(detail, viewerPreferences.mode === "annotation" ? restoredOverlayStates : restoredExplorationStates),
          ...profilePreferences.layers
        };
        if (viewerPreferences.view === "segmentation" && viewerPreferences.segmentationGroupId) {
          restoredLayerSettings[`group:${viewerPreferences.segmentationGroupId}`].visible = true;
        }
        setRasterPlane(rasterPresentation.initialPlane);
        setLayerSettings(
          rasterPresentation.initialPlane === null
            ? restoredLayerSettings
            : activateRasterPlane(
                rasterPresentation.stacks,
                restoredLayerSettings,
                rasterPresentation.initialPlane
              )
        );
        setProfileDisplayMode(profilePreferences.colorMode);
        setProfileLineWeight(profilePreferences.lineWeight);
        setWorkingMode(viewerPreferences.mode);
        setDisplayView(viewerPreferences.view);
        setSegmentationGroupId(viewerPreferences.segmentationGroupId);
        setCellViewColorBy(profilePreferences.cellViewColorBy);
        setCellViewGene(
          profilePreferences.cellViewGene
            ? { name: profilePreferences.cellViewGene, count: 0 }
            : null
        );
        setCellDensityState({ pending: false, result: null, error: null });
        setPulsingTranscriptGroups([]);
        setDefaultCellType(detail.annotation_profile ? null : "Uncertain");
        const profileGroup = detail.groups.find(
          (group) => group.group_id === detail.annotation_profile?.group_id
        );
        setEmptyRegionType(profileGroup ? emptyRegionTypeChoices(profileGroup)[0] ?? null : null);
        setFillEmptyRegionType(null);
        setExpandToGapMode(false);
        setExpressionViewStates(initialExpressionViewStates(detail));
        setAnnotationOverlayStates(restoredOverlayStates);
        setExplorationOverlayStates(restoredExplorationStates);
        setPendingOverlayScaling(new Set(
          scalingRefreshes.map(({ overlay }) => overlay.overlay_id)
        ));
        historiesRef.current = {};
        setHistoryRevision((revision) => revision + 1);
        setActiveGroupId(detail.groups.find((group) => group.editable)?.group_id ?? detail.groups[0]?.group_id ?? null);
        if (scalingRefreshes.length > 0) {
          const refreshed = await Promise.all(
            scalingRefreshes.map(async ({ overlay, names }) => {
              const refresh = await refreshRestoredOverlayCategories(
                names,
                async (name) => {
                  const response = await searchOverlayCategories(
                    overlay.category_search_url!, name, controller.signal
                  );
                  return response.categories.find((category) => category.name === name) ?? null;
                }
              );
              return { overlayId: overlay.overlay_id, names, ...refresh };
            })
          );
          if (!active) return;
          const mergeScaling = (current: OverlayViewStates) => {
            const next = { ...current };
            for (const refresh of refreshed) {
              next[refresh.overlayId] = mergeRestoredOverlayCategories(
                current[refresh.overlayId], refresh.names, refresh.categories, refresh.failedNames
              );
            }
            return next;
          };
          setAnnotationOverlayStates(mergeScaling);
          setExplorationOverlayStates(mergeScaling);
        }
        if (!active) return;
        setPendingOverlayScaling(new Set());
        setOverlayPreferencesReady(true);
      })
      .catch((error) => {
        if (active) setLoadError(messageFrom(error));
      });
    return () => {
      active = false;
      controller.abort();
      for (const request of groupRequestsRef.current.values()) request.abort();
      groupRequestsRef.current.clear();
    };
  }, [descriptor, projectId]);

  async function loadReferenceGroup(spec: VectorGroupSpec): Promise<void> {
    const groupId = spec.group_id;
    if (
      documentsRef.current?.some((item) => item.spec.group_id === groupId) ||
      groupRequestsRef.current.has(groupId)
    ) return;
    const controller = new AbortController();
    groupRequestsRef.current.set(groupId, controller);
    setGroupLoads((current) => ({ ...current, [groupId]: { status: "loading" } }));
    try {
      const payload = await getGroup(spec.url, controller.signal);
      if (controller.signal.aborted) return;
      const current = documentsRef.current;
      if (!current) return;
      const next: GroupDocument[] = [
        ...current,
        { spec, payload, status: "clean", version: 0 }
      ];
      documentsRef.current = next;
      setDocuments(next);
      setGroupLoads((current) => {
        const next = { ...current };
        delete next[groupId];
        return next;
      });
    } catch (error) {
      if (!controller.signal.aborted) {
        setGroupLoads((current) => ({
          ...current,
          [groupId]: { status: "error", error: messageFrom(error) }
        }));
      }
    } finally {
      if (groupRequestsRef.current.get(groupId) === controller) {
        groupRequestsRef.current.delete(groupId);
      }
    }
  }

  useEffect(() => {
    if (!project || !documents) return;
    for (const spec of project.groups) {
      if (
        !groupLoads[spec.group_id] &&
        (layerSettings[`group:${spec.group_id}`]?.visible ||
          (workingMode === "comparison" && (spec.group_id === comparisonGroupId || spec.group_id === comparisonReferenceId)) ||
          (tableOpen && activeGroupId === spec.group_id) || enrichmentOpen)
      ) void loadReferenceGroup(spec);
    }
  }, [project, documents, layerSettings, tableOpen, activeGroupId, groupLoads, enrichmentOpen, workingMode, comparisonGroupId, comparisonReferenceId]);

  useEffect(() => {
    setComparisonResult(null);
    setTypeAreaResult(null);
    setComparisonError(null);
    setComparisonPending(false);
    if (workingMode !== "comparison" || !comparisonGroup?.comparison_url || !comparisonReference || !comparisonPrediction) return;
    if (comparisonReference.status !== "clean") {
      setComparisonError("Save or resolve manual edits before comparing the saved annotations.");
      return;
    }
    const controller = new AbortController();
    setComparisonPending(true);
    const request = comparisonView === "type_agreement"
      ? getTypeAreaComparison(comparisonGroup.comparison_url, controller.signal)
      : getTypingComparison(comparisonGroup.comparison_url, controller.signal);
    request.then((result) => {
      if (result.reference_revision !== comparisonReference.payload.revision || result.prediction_revision !== comparisonPrediction.payload.revision) {
        throw new Error("A layer changed on the server. Reload the page to compare its current revision.");
      }
      if (!controller.signal.aborted) {
        if ("geojson" in result) setTypeAreaResult(result);
        else setComparisonResult(result);
      }
    }).catch((error) => {
      if (!controller.signal.aborted) setComparisonError(messageFrom(error));
    }).finally(() => {
      if (!controller.signal.aborted) setComparisonPending(false);
    });
    return () => controller.abort();
  }, [workingMode, comparisonGroup?.comparison_url, comparisonReference?.status, comparisonReference?.payload.revision, comparisonPrediction?.payload.revision, comparisonView]);

  const typeAgreementOverlay = useMemo(() => {
    if (workingMode !== "comparison" || comparisonView !== "type_agreement" || !typeAreaResult || !comparisonGroup || !comparisonReference) return undefined;
    const manualTypes = cellTypeChoices(comparisonReference.spec);
    return {...typeAreaResult.geojson, features:typeAreaResult.geojson.features.map(feature => {
      const type = feature.properties?.cell_type as string | null;
      const alias = Object.entries(comparisonGroup.comparison!.type_mapping).find(([,labels])=>labels.length === 1 && labels[0] === type)?.[0] ?? type;
      const color = manualTypes.includes(alias ?? "") ? cellTypeColor(comparisonReference.spec, alias) : "#858b92";
      const referenceTypes = feature.properties?.reference_types as string[] | undefined;
      const referenceType = referenceTypes?.length === 1 ? referenceTypes[0] : null;
      const referenceAlias = Object.entries(comparisonGroup.comparison!.type_mapping).find(([,labels])=>labels.length === 1 && labels[0] === referenceType)?.[0] ?? referenceType;
      const referenceColor = manualTypes.includes(referenceAlias ?? "") ? cellTypeColor(comparisonReference.spec, referenceAlias) : "#858b92";
      return {...feature, properties:{...feature.properties, color, type_label:alias ?? "Unspecified",
        reference_color:referenceColor, reference_type_label:referenceAlias ?? "Ambiguous manual type"}};
    })};
  }, [workingMode, comparisonView, typeAreaResult, comparisonGroup, comparisonReference]);

  const comparisonStyles = useMemo(() => {
    if (workingMode !== "comparison" || !comparisonResult || !comparisonGroup || !comparisonReference) return undefined;
    const styles: Record<string, Record<string, ComparisonFeatureStyle>> = {
      [comparisonResult.reference_group_id]: {}, [comparisonResult.prediction_group_id]: {}
    };
    const manualTypes = cellTypeChoices(comparisonReference.spec);
    const usedColors = new Set(manualTypes.map((type) => cellTypeColor(comparisonReference.spec, type)));
    const additionalTypes = cellTypeChoices(comparisonGroup).filter((type) => !manualTypes.includes(type)).sort();
    const additionalColors = ["#8f6bb3", ...ANNOTATION_PALETTE].filter((color) => !usedColors.has(color));
    for (const row of comparisonResult.rows) {
      if (comparisonView === "cell_matches" && comparisonFilter !== "all" && comparisonFilter !== row.status) continue;
      if (row.reference_id) styles[comparisonResult.reference_group_id][row.reference_id] = {
        color: row.reference_types.length === 1 ? cellTypeColor(comparisonReference.spec, row.reference_types[0]) : "#858b92",
        status: row.status,
        display: comparisonView === "cell_matches" ? "matches" : "types"
      };
      if (row.prediction_id) {
        const alias = Object.entries(comparisonGroup.comparison!.type_mapping).find(([, labels]) => labels.length === 1 && labels[0] === row.predicted_type)?.[0] ?? row.predicted_type;
        styles[comparisonResult.prediction_group_id][row.prediction_id] = {
          color: manualTypes.includes(alias ?? "") ? cellTypeColor(comparisonReference.spec, alias)
            : additionalColors[Math.max(0, additionalTypes.indexOf(alias ?? "")) % additionalColors.length] ?? comparisonGroup.color,
          status: row.status,
          display: comparisonView === "cell_matches" ? "matches" : "types"
        };
      }
    }
    return styles;
  }, [workingMode, comparisonResult, comparisonGroup, comparisonReference, comparisonFilter, comparisonView]);

  const effectiveLayerSettings = useMemo(() => {
    if (workingMode !== "comparison" || !project) return layerSettings;
    const next = { ...layerSettings };
    for (const group of project.groups) {
      const key = `group:${group.group_id}`;
      const visibleGroup = comparisonView === "type_agreement" ? false : comparisonView === "predicted_types" ? group.group_id === comparisonGroupId
        : comparisonView === "manual_types" ? group.group_id === comparisonReferenceId
        : group.group_id === comparisonGroupId || group.group_id === comparisonReferenceId;
      next[key] = { ...next[key], visible: Boolean(next[key]?.visible) && visibleGroup };
    }
    return next;
  }, [workingMode, project, layerSettings, comparisonGroupId, comparisonReferenceId, comparisonView]);

  useEffect(() => {
    if (workingMode !== "comparison" || !comparisonGroupId || !comparisonReferenceId) return;
    setLayerSettings((current) => {
      const next = { ...current };
      for (const id of [comparisonGroupId, comparisonReferenceId]) {
        next[`group:${id}`] = { ...next[`group:${id}`], visible: true };
      }
      return next;
    });
  }, [workingMode, comparisonGroupId, comparisonReferenceId]);

  useEffect(() => {
    if (!project || !overlayPreferencesReady) return;
    const timer = window.setTimeout(
      () => {
        saveOverlayViewStates(project.project_id, alignedAnnotationOverlayStates);
        saveOverlayViewStates(project.project_id, explorationOverlayStates, "exploration");
      },
      250
    );
    return () => window.clearTimeout(timer);
  }, [overlayPreferencesReady, alignedAnnotationOverlayStates, explorationOverlayStates, project]);

  useEffect(() => {
    if (!project || !overlayPreferencesReady) return;
    saveViewerPreferences(project.project_id, { mode: workingMode, view: displayView, segmentationGroupId });
  }, [project, overlayPreferencesReady, workingMode, displayView, segmentationGroupId]);

  useEffect(() => {
    if (!project || !overlayPreferencesReady) return;
    const timer = window.setTimeout(
      () => saveProfileViewPreferences(project.project_id, {
        colorMode: profileDisplayMode,
        lineWeight: profileLineWeight,
        layers: layerSettings,
        cellViewColorBy,
        cellViewGene: cellViewGene?.name ?? null
      }),
      250
    );
    return () => window.clearTimeout(timer);
  }, [cellViewColorBy, cellViewGene?.name, emphasizedGroupId, layerSettings, overlayPreferencesReady, profileDisplayMode, profileLineWeight, project]);

  async function loadConflict(groupId: string, reason: string): Promise<void> {
    const current = documentsRef.current?.find((document) => document.spec.group_id === groupId);
    if (!current) return;
    try {
      const remote = await getGroup(current.spec.url);
      setDocuments((existing) =>
        existing?.map((document) =>
          document.spec.group_id === groupId
            ? { ...document, status: "conflict", conflict: remote, error: reason }
            : document
        ) ?? null
      );
    } catch (error) {
      setDocuments((existing) =>
        existing?.map((document) =>
          document.spec.group_id === groupId
            ? { ...document, status: "error", error: `${reason}. Could not read server state: ${messageFrom(error)}` }
            : document
        ) ?? null
      );
    }
  }

  async function saveGroup(groupId: string): Promise<void> {
    const current = documentsRef.current?.find((document) => document.spec.group_id === groupId);
    if (
      !current ||
      !project ||
      current.status !== "dirty" ||
      savingGroupIdsRef.current.has(groupId)
    ) return;
    savingGroupIdsRef.current.add(groupId);
    const savedVersion = current.version;
    setDocuments((existing) =>
      existing?.map((document) =>
        document.spec.group_id === groupId && document.version === savedVersion
          ? { ...document, status: "saving", error: undefined }
          : document
      ) ?? null
    );
    try {
      const result = await putGroup(
        current.spec.url,
        current.payload.revision,
        project.csrf_token,
        current.payload.geojson
      );
      const revision = result.revision;
      const latest = documentsRef.current?.find((item) => item.spec.group_id === groupId);
      if (
        latest && savedGroupNeedsRehydration(
          latest.payload.geojson,
          result.geojson,
          latest.version === savedVersion,
          Boolean(mapEditorRef.current?.isModifyingGroup(groupId))
        )
      ) mapEditorRef.current?.replaceGroup(groupId, result.geojson);
      const next: GroupDocument[] | null = documentsRef.current?.map((document) => {
          if (document.spec.group_id !== groupId) return document;
          const unchanged = document.version === savedVersion;
          return {
            ...document,
            payload: {
              ...document.payload,
              revision,
              ...(unchanged ? { geojson: result.geojson, diagnostics: result.diagnostics } : {})
            },
            status: unchanged ? "clean" : "dirty",
            error: undefined
          };
        }) ?? null;
      documentsRef.current = next;
      setDocuments(next);
    } catch (error) {
      if (error instanceof ApiError && (error.status === 409 || error.status === 412)) {
        await loadConflict(groupId, error.message || "The server copy changed while this group was being edited");
      } else {
        setDocuments((existing) =>
          existing?.map((document) =>
            document.spec.group_id === groupId
              ? { ...document, status: "error", error: messageFrom(error) }
              : document
          ) ?? null
        );
      }
    } finally {
      savingGroupIdsRef.current.delete(groupId);
      window.setTimeout(() => {
        const pending = documentsRef.current?.find((item) => item.spec.group_id === groupId);
        if (pending?.status === "dirty") void saveGroup(groupId);
      }, 0);
    }
  }

  useEffect(() => {
    if (!documents) return;
    const timers = documents
      .filter((document) => document.status === "dirty")
      .map((document) => window.setTimeout(() => void saveGroup(document.spec.group_id), 700));
    return () => timers.forEach(window.clearTimeout);
  }, [documents]);

  const hasPendingChanges = Boolean(
    documents?.some((document) => ["dirty", "saving", "error", "conflict"].includes(document.status))
  );
  useEffect(() => {
    function warnBeforeUnload(event: BeforeUnloadEvent): void {
      if (!hasPendingChanges) return;
      event.preventDefault();
      event.returnValue = "";
    }
    window.addEventListener("beforeunload", warnBeforeUnload);
    return () => window.removeEventListener("beforeunload", warnBeforeUnload);
  }, [hasPendingChanges]);

  const annotationDocument = project?.annotation_profile
    ? documents?.find((document) => document.spec.group_id === project.annotation_profile?.group_id)
    : documents?.find(
        (document) => document.spec.fields.some((field) => field.name === "annotation_kind")
      );
  const profileDocument = project?.annotation_profile
    ? documents?.find((document) => document.spec.group_id === project.annotation_profile?.group_id)
    : undefined;
  const isProfile = Boolean(project?.annotation_profile && profileDocument);
  const suggestionsEnabled = Boolean(
    workingMode === "annotation" && profileDocument?.spec.editable && profileDocument.status !== "conflict"
  );
  const cellSuggestion = useCellSuggestion(project, profileDocument, selection, overlayViewStates, suggestionsEnabled);
  const [activeSuggestion, setActiveSuggestion] = useState(0);
  useEffect(() => setActiveSuggestion(0), [cellSuggestion]);
  const suggestionOptions = cellSuggestion?.options ?? [];
  const pendingSuggestion = suggestionPending(cellSuggestion, selection?.properties.cell_type);
  const shownSuggestion = pendingSuggestion
    ? activeSuggestion % Math.max(1, suggestionOptions.length)
    : Math.max(0, suggestionOptions.findIndex((option) => option.cellType === selection?.properties.cell_type));
  const suggestedCellType = pendingSuggestion ? suggestionOptions[shownSuggestion]?.cellType ?? null : null;
  const supportsTypeRegions = Boolean(profileDocument?.spec.fields.some(
    field => field.name === "annotation_kind" && field.choices?.includes("Type region")
  ));
  const emptyRegionTypes = profileDocument ? emptyRegionTypeChoices(profileDocument.spec) : [];
  const nucleusProposalDocument = project?.annotation_profile?.nucleus_proposal_group_id
    ? documents?.find(
        (document) => document.spec.group_id === project.annotation_profile?.nucleus_proposal_group_id
      )
    : undefined;
  const selectedCellViewOverlay = project?.overlays.find((overlay) => overlay.cell_density_url) ?? null;
  const cellViewOverlay = selectedCellViewOverlay && densityAllDepths
    ? { ...selectedCellViewOverlay, cell_density_url: depthUrl(selectedCellViewOverlay.cell_density_url ?? undefined, null) }
    : selectedCellViewOverlay;
  const segmentationDocument = documents?.find((item) => item.spec.group_id === emphasizedGroupId);
  const cellViewCells = useMemo<AnnotationRegion[]>(() => {
    if (!segmentationDocument || cellViewColorBy !== "gene_density") return [];
    return segmentationDocument.payload.geojson.features.flatMap((feature) => {
      if (!feature.geometry || !["Polygon", "MultiPolygon"].includes(feature.geometry.type)) return [];
      if (segmentationDocument.spec.group_id === profileDocument?.spec.group_id && feature.properties?.annotation_kind !== "Cell") return [];
      const identifier = feature.id ?? feature.properties?.instance_id;
      return identifier === null || identifier === undefined
        ? []
        : [{ annotation_id: String(identifier), geometry: feature.geometry }];
    });
  }, [segmentationDocument?.payload.geojson, segmentationDocument?.spec.group_id, profileDocument?.spec.group_id, cellViewColorBy]);

  useEffect(() => {
    const url = cellViewOverlay?.cell_density_url;
    if (
      !project ||
      !url ||
      !emphasizedGroupId ||
      cellViewColorBy !== "gene_density" ||
      !cellViewGene ||
      cellViewCells.length === 0
    ) {
      setCellDensityState({ pending: false, result: null, error: null });
      return;
    }
    const controller = new AbortController();
    setCellDensityState({ pending: true, result: null, error: null });
    const timer = window.setTimeout(() => {
      calculateCellTranscriptDensity(
        url,
        cellViewGene.name,
        cellViewCells,
        project.csrf_token,
        controller.signal
      ).then((result) => {
        if (!controller.signal.aborted) setCellDensityState({ pending: false, result, error: null });
      }).catch((error) => {
        if (!controller.signal.aborted) {
          setCellDensityState({ pending: false, result: null, error: messageFrom(error) });
        }
      });
    }, 250);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [
    cellViewColorBy,
    cellViewGene?.name,
    cellViewCells,
    cellViewOverlay?.cell_density_url,
    emphasizedGroupId,
    project
  ]);

  async function transferNucleusProposals(
    proposalInstanceIds?: string[],
    viewportExtent?: [number, number, number, number],
    transferScope = proposalInstanceIds ? "selected" : "safe"
  ): Promise<void> {
    const profile = project?.annotation_profile;
    const target = profileDocument;
    const proposals = nucleusProposalDocument;
    if (!project || !profile?.accept_nucleus_proposals_url || !target || !proposals) return;
    if (proposalInstanceIds?.length === 0) return;
    if (target.status !== "clean") {
      setNucleusProposalState({
        pending: false,
        message: "Wait for the current annotation draft to finish saving.",
        error: true
      });
      return;
    }
    setNucleusProposalState({ pending: true, message: null, error: false });
    try {
      const result = await acceptNucleusProposals(
        profile.accept_nucleus_proposals_url,
        target.payload.revision,
        proposals.payload.revision,
        viewportExtent ?? project.coordinate_extent,
        project.csrf_token,
        proposalInstanceIds
      );
      const latest = documentsRef.current?.find(
        (document) => document.spec.group_id === target.spec.group_id
      );
      if (!latest || latest.version !== target.version || latest.status !== "clean") {
        await loadConflict(
          target.spec.group_id,
          "Cellpose proposals were transferred while the annotation draft was being edited"
        );
        setNucleusProposalState({
          pending: false,
          message: "The draft changed while Cellpose proposals were being transferred. Resolve the conflict before continuing.",
          error: true
        });
        return;
      }
      const skipped = proposalSkipSummary(result);
      if (result.added === 0) {
        setNucleusProposalState({
          pending: false,
          message: `No ${transferScope} proposals transferred${skipped}.`,
          error: false
        });
        return;
      }
      const history = historiesRef.current[target.spec.group_id] ?? { undo: [], redo: [] };
      history.undo.push(structuredClone(target.payload.geojson));
      if (history.undo.length > HISTORY_LIMIT) history.undo.shift();
      history.redo = [];
      historiesRef.current[target.spec.group_id] = history;
      setHistoryRevision((revision) => revision + 1);
      mapEditorRef.current?.replaceGroup(target.spec.group_id, result.geojson);
      const next: GroupDocument[] | null = documentsRef.current?.map((document) =>
        document.spec.group_id === target.spec.group_id
          ? {
              ...document,
              payload: {
                ...document.payload,
                revision: result.revision,
                geojson: result.geojson,
                diagnostics: result.diagnostics,
                origin: "draft",
                draft_exists: true
              },
              status: "clean",
              version: document.version + 1,
              error: undefined
            }
          : document
      ) ?? null;
      documentsRef.current = next;
      setDocuments(next);
      setActiveGroupId(target.spec.group_id);
      mapEditorRef.current?.clearSelection();
      setNucleusProposalState({
        pending: false,
        message: `${result.added} ${transferScope} ${result.added === 1 ? "proposal" : "proposals"} transferred${skipped}.`,
        error: false
      });
    } catch (error) {
      if (error instanceof ApiError && (error.status === 409 || error.status === 412)) {
        const changedGroupId = apiErrorGroupId(error);
        if (changedGroupId === proposals.spec.group_id) {
          try {
            const reloaded = await getGroup(proposals.spec.url);
            mapEditorRef.current?.replaceGroup(proposals.spec.group_id, reloaded.geojson);
            setDocuments((existing) =>
              existing?.map((document) =>
                document.spec.group_id === proposals.spec.group_id
                  ? { ...document, payload: reloaded, status: "clean", version: document.version + 1 }
                  : document
              ) ?? null
            );
          } catch {
            // The original revision error remains the useful message.
          }
        } else if (changedGroupId === target.spec.group_id) {
          await loadConflict(target.spec.group_id, error.message);
        }
      }
      setNucleusProposalState({ pending: false, message: messageFrom(error), error: true });
    }
  }

  function activateAnnotationMode(mode: AnnotationMode, reclassify: boolean): void {
    if (!annotationDocument?.spec.editable || annotationDocument.status === "conflict") return;
    if (isProfile && mode === "body") return;
    if (mode === "empty" && (!isProfile || !emptyRegionType)) return;
    if (mode === "empty" && reclassify) return;
    if (mode === "type_region" && !annotationDocument.spec.fields.some((field) => field.name === "annotation_kind" && field.choices?.includes("Type region"))) return;
    const properties: Record<string, AnnotationValue> =
      mode === "nucleus"
        ? isProfile
          ? { annotation_kind: "Nucleus", cell_type: null, cell_type_candidates: [], parent_cell_id: null, empty_region_type: null }
          : { annotation_kind: "Nucleus", cell_type: "Uncertain" }
        : mode === "empty"
          ? {
              annotation_kind: "Empty",
              empty_region_type: emptyRegionType,
              cell_type: null,
              cell_type_candidates: [],
              parent_cell_id: null
            }
        : {
            annotation_kind:
              isProfile ? (mode === "type_region" ? "Type region" : "Cell") : mode === "body" ? "Cell without visible nucleus" : "Cell with visible nucleus",
            cell_type: defaultCellType
          };
    if (reclassify) {
      if (selections.some((item) => item.groupId === annotationDocument.spec.group_id)) {
        mapEditorRef.current?.updateSelectedProperties(
          properties,
          annotationDocument.spec.group_id
        );
      }
      setDrawMode(null);
      setAnnotationMode(null);
      setPolygonOperation(null);
      setSplitNucleusMode(false);
      setFillEmptyRegionType(null);
      setExpandToGapMode(false);
      setVertexDeleteMode(false);
      setOperationError(null);
      return;
    }
    if (isProfile) mapEditorRef.current?.clearSelection();
    setActiveGroupId(annotationDocument.spec.group_id);
    setAnnotationMode(mode);
    setDrawMode("polygon");
    setLassoMode(false);
    setBulkSelectMode(false);
    setPolygonOperation(null);
    setSplitNucleusMode(false);
    setFillEmptyRegionType(null);
    setExpandToGapMode(false);
    setVertexDeleteMode(false);
    setOperationError(null);
    updateLayer(`group:${annotationDocument.spec.group_id}`, { visible: true });
  }

  // A clicked toolbar button keeps focus; it should not swallow map shortcuts the way a
  // button reached with the keyboard does.
  const pointerButtonRef = useRef<Element | null>(null);
  useEffect(() => {
    function rememberPointerButton(event: PointerEvent): void {
      pointerButtonRef.current = (event.target as Element | null)?.closest?.("button") ?? null;
    }
    window.addEventListener("pointerdown", rememberPointerButton, true);
    return () => window.removeEventListener("pointerdown", rememberPointerButton, true);
  }, []);

  useEffect(() => {
    function handleShortcut(event: KeyboardEvent): void {
      const target = event.target as HTMLElement | null;
      const key = event.key.toLowerCase();
      if (key === "escape") {
        event.preventDefault();
        if (typeCommand) {
          setTypeCommand(null);
          return;
        }
        if (drawMode || lassoMode || polygonOperation || splitNucleusMode || fillEmptyRegionType || expandToGapMode || vertexDeleteMode || annotationMode || bulkSelectMode) {
          setDrawMode(null);
          setLassoMode(false);
          setAnnotationMode(null);
          setPolygonOperation(null);
          setSplitNucleusMode(false);
          setFillEmptyRegionType(null);
          setExpandToGapMode(false);
          setVertexDeleteMode(false);
          setBulkSelectMode(false);
          setOperationError(null);
          return;
        }
        mapEditorRef.current?.clearSelection();
        return;
      }
      const control = target?.closest("input, select, textarea, button, [contenteditable='true']");
      if (control && control !== pointerButtonRef.current) return;
      if (
        key === "g" && !event.ctrlKey && !event.metaKey && !event.altKey && !typeCommand &&
        selection?.feature.geometry && ["Polygon", "MultiPolygon"].includes(selection.feature.geometry.type) &&
        project?.overlays.some((overlay) => overlay.transcript_enrichment_url)
      ) {
        event.preventDefault();
        setCellGenesOpen(true);
        return;
      }
      if (workingMode !== "annotation") {
        if (key === "l" && !event.ctrlKey && !event.metaKey && !event.altKey) {
          event.preventDefault();
          mapEditorRef.current?.zoomToSelected();
        }
        return;
      }
      if (isProfile && typeCommand) {
        const step = advanceTypeCommand(typeCommand, event.key, cellTypeChoices(profileDocument!.spec).length);
        if (step.command !== typeCommand || event.key === "Enter") event.preventDefault();
        setTypeCommand(step.command);
        if (step.command === null && step.value !== undefined) {
          const choices = cellTypeChoices(profileDocument!.spec);
          if (typeCommand.candidate) {
            if (step.value === null) mapEditorRef.current?.clearSelectedCandidates();
            else mapEditorRef.current?.toggleSelectedCandidate(choices[step.value]);
          } else {
            const value = step.value === null ? null : choices[step.value];
            if (selections.length > 0) mapEditorRef.current?.classifySelected(value);
            else setDefaultCellType(value);
          }
        }
        return;
      }
      // While a suggestion waits, Tab cycles its options instead of moving focus away from the map.
      if (event.key === "Tab" && suggestedCellType && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        const count = suggestionOptions.length;
        setActiveSuggestion((index) => (index + (event.shiftKey ? count - 1 : 1)) % count);
        return;
      }
      if (
        event.key === "Enter" &&
        suggestedCellType &&
        !splitNucleusMode &&
        !event.ctrlKey &&
        !event.metaKey &&
        !event.altKey &&
        !event.shiftKey
      ) {
        event.preventDefault();
        mapEditorRef.current?.classifySelected(suggestedCellType);
        return;
      }
      if (
        isProfile &&
        !event.ctrlKey &&
        !event.metaKey &&
        !event.altKey &&
        !event.shiftKey &&
        DIRECT_TYPE_KEYS.includes(event.key) &&
        (selections.length === 0 || selections.some((item) =>
          item.groupId === profileDocument?.spec.group_id && (
              item.properties.annotation_kind === "Cell" ||
              item.properties.annotation_kind === "Type region" ||
              (item.properties.annotation_kind === "Nucleus" && !item.properties.parent_cell_id)
            )
        ))
      ) {
        const choice = cellTypeChoices(profileDocument!.spec)[DIRECT_TYPE_KEYS.indexOf(event.key)];
        if (choice) {
          event.preventDefault();
          if (selections.length === 0) setDefaultCellType(choice);
          else mapEditorRef.current?.classifySelected(choice);
        }
        return;
      }
      if (isProfile && key === "t" && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        setTypeCommand({ candidate: event.shiftKey, digits: "" });
        return;
      }
      if ((event.key === "[" || event.key === "]") && reviewRegions.length > 0 && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        const step = event.key === "]" ? 1 : reviewRegions.length - 1;
        setReviewIndex((index) => (index + step) % reviewRegions.length);
        return;
      }
      if (isProfile && key === "/") {
        event.preventDefault();
        cellTypeSearchRef.current?.focus();
        return;
      }
      if (
        isProfile && key === "x" && !event.ctrlKey && !event.metaKey && !event.altKey &&
        profileDocument?.spec.editable && profileDocument.status !== "conflict" &&
        selection?.groupId === profileDocument.spec.group_id &&
        ["Cell", "Nucleus", "Empty"].includes(String(selection.properties.annotation_kind))
      ) {
        event.preventDefault();
        // Trim keeps the drawing tool active, so the next cell can be drawn straight away.
        setLassoMode(false);
        setBulkSelectMode(false);
        setPolygonOperation(null);
        setSplitNucleusMode(false);
        setFillEmptyRegionType(null);
        setExpandToGapMode(false);
        setVertexDeleteMode(false);
        setOperationError(null);
        mapEditorRef.current?.removeFocusedOverlaps();
        return;
      }
      if (isProfile && key === "r" && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        setLassoMode(true);
        setBulkSelectMode(false);
        setDrawMode(null);
        setAnnotationMode(null);
        setPolygonOperation(null);
        setSplitNucleusMode(false);
        setFillEmptyRegionType(null);
        setExpandToGapMode(false);
        setVertexDeleteMode(false);
        setOperationError(null);
        return;
      }
      if (
        isProfile &&
        key === "s" &&
        !event.ctrlKey &&
        !event.metaKey &&
        !event.altKey &&
        ["Cell", "Nucleus"].includes(String(selection?.properties.annotation_kind))
      ) {
        event.preventDefault();
        setSplitNucleusMode(true);
        setBulkSelectMode(false);
        setFillEmptyRegionType(null);
        setExpandToGapMode(false);
        setDrawMode(null);
        setLassoMode(false);
        setAnnotationMode(null);
        setPolygonOperation(null);
        setVertexDeleteMode(false);
        return;
      }
      if (
        isProfile &&
        key === "f" &&
        emptyRegionType &&
        !event.ctrlKey &&
        !event.metaKey &&
        !event.altKey
      ) {
        event.preventDefault();
        setFillEmptyRegionType(emptyRegionType);
        setBulkSelectMode(false);
        setDrawMode(null);
        setLassoMode(false);
        setAnnotationMode(null);
        setPolygonOperation(null);
        setSplitNucleusMode(false);
        setExpandToGapMode(false);
        setVertexDeleteMode(false);
        setOperationError(null);
        return;
      }
      if ((event.ctrlKey || event.metaKey) && !event.altKey) {
        if (key === "z") {
          event.preventDefault();
          moveThroughHistory(event.shiftKey ? "redo" : "undo");
          return;
        }
        if (key === "y") {
          event.preventDefault();
          moveThroughHistory("redo");
          return;
        }
      }
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (key === "v") {
        event.preventDefault();
        setDrawMode(null);
        setBulkSelectMode(false);
        setAnnotationMode(null);
        setLassoMode(false);
        setPolygonOperation(null);
        setSplitNucleusMode(false);
        setFillEmptyRegionType(null);
        setExpandToGapMode(false);
        setVertexDeleteMode(false);
        setOperationError(null);
        return;
      }
      if (key === "l" && selections.length > 0) {
        event.preventDefault();
        mapEditorRef.current?.zoomToSelected();
        return;
      }
      if (["c", "n", ...(isProfile ? ["e"] : ["b"])].includes(key) && annotationDocument) {
        event.preventDefault();
        const mode = key === "c" ? "cell" : key === "n" ? "nucleus" : key === "e" ? "empty" : "body";
        activateAnnotationMode(mode, mode === "empty" ? false : event.shiftKey);
        return;
      }
      if (!isProfile && /^[0-9]$/.test(key) && annotationDocument) {
        const index = key === "0" ? 9 : Number(key) - 1;
        const cellType = cellTypeChoices(annotationDocument.spec)[index];
        if (!cellType) return;
        event.preventDefault();
        setDefaultCellType(cellType);
        if (
          selections.some(
            (item) =>
              item.groupId === annotationDocument.spec.group_id &&
              item.properties.annotation_kind !== "Nucleus"
          )
        ) {
          mapEditorRef.current?.updateSelectedProperty(
            "cell_type",
            cellType,
            annotationDocument.spec.group_id
          );
        }
        return;
      }
      if (key !== "p") return;
      const active = documents?.find((document) => document.spec.group_id === activeGroupId);
      if (!active?.spec.editable || active.status === "conflict") return;
      if (!active.spec.geometry_types.includes("polygon")) return;
      event.preventDefault();
      setDrawMode("polygon");
      setAnnotationMode(null);
      setPolygonOperation(null);
      setSplitNucleusMode(false);
      setFillEmptyRegionType(null);
      setExpandToGapMode(false);
      setVertexDeleteMode(false);
      setOperationError(null);
      updateLayer(`group:${active.spec.group_id}`, { visible: true });
    }
    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, [workingMode, activeGroupId, annotationMode, bulkSelectMode, documents, project, drawMode, emptyRegionType, expandToGapMode, fillEmptyRegionType, isProfile, lassoMode, selections, annotationDocument, defaultCellType, historyRevision, polygonOperation, profileDocument, selection, splitNucleusMode, suggestedCellType, suggestionOptions.length, typeCommand, vertexDeleteMode]);

  function updateGeojson(groupId: string, geojson: FeatureCollection): void {
    const existing = documentsRef.current;
    const current = existing?.find((document) => document.spec.group_id === groupId);
    if (!existing || !current) return;
    const history = historiesRef.current[groupId] ?? { undo: [], redo: [] };
    history.undo.push(structuredClone(current.payload.geojson));
    if (history.undo.length > HISTORY_LIMIT) history.undo.shift();
    history.redo = [];
    historiesRef.current[groupId] = history;
    setHistoryRevision((revision) => revision + 1);

    const profileResult = project?.annotation_profile?.group_id === groupId
      ? reconcileCellNucleusGeoJson(geojson)
      : null;
    const next = existing.map((document) =>
      document.spec.group_id === groupId
        ? {
            ...document,
            payload: {
              ...document.payload,
              geojson: {
                ...document.payload.geojson,
                ...(profileResult?.geojson ?? geojson)
              },
              diagnostics: profileResult?.diagnostics ?? document.payload.diagnostics
            },
            status: document.conflict ? "conflict" as const : "dirty" as const,
            version: document.version + 1,
            error: document.conflict ? document.error : undefined
          }
        : document
    );
    documentsRef.current = next;
    setDocuments(next);
  }

  function moveThroughHistory(direction: "undo" | "redo"): void {
    if (!activeGroupId) return;
    const existing = documentsRef.current;
    const current = existing?.find((document) => document.spec.group_id === activeGroupId);
    const history = historiesRef.current[activeGroupId];
    if (!existing || !current || !history || current.status === "conflict") return;
    const source = direction === "undo" ? history.undo : history.redo;
    const target = direction === "undo" ? history.redo : history.undo;
    const previous = source.pop();
    if (!previous) return;
    target.push(structuredClone(current.payload.geojson));
    if (target.length > HISTORY_LIMIT) target.shift();
    const restored = structuredClone(previous);
    mapEditorRef.current?.replaceGroup(activeGroupId, restored);
    setVertexDeleteMode(false);
    const next = existing.map((document) =>
      document.spec.group_id === activeGroupId
        ? {
            ...document,
            payload: { ...document.payload, geojson: restored },
            status: "dirty" as const,
            version: document.version + 1,
            error: undefined
          }
        : document
    );
    documentsRef.current = next;
    setDocuments(next);
    setHistoryRevision((revision) => revision + 1);
  }

  function clearHistory(groupId: string): void {
    delete historiesRef.current[groupId];
    setHistoryRevision((revision) => revision + 1);
  }

  function updateLayer(key: string, change: Partial<{ visible: boolean; opacity: number }>): void {
    setLayerSettings((existing) => ({
      ...existing,
      [key]: { ...existing[key], ...change }
    }));
  }

  function updateRasterStack(
    stack: RasterStack,
    change: Partial<{ visible: boolean; opacity: number }>
  ): void {
    setLayerSettings((existing) => {
      const next = { ...existing };
      const current = stack.planes.find((item) => item.z === rasterPlane);
      const logicalVisible = stack.planes.some(
        (item) => existing[`raster:${item.raster.raster_id}`]?.visible
      );
      const opacity = current
        ? existing[`raster:${current.raster.raster_id}`]?.opacity ?? current.raster.opacity
        : stack.planes[0].raster.opacity;
      for (const item of stack.planes) {
        next[`raster:${item.raster.raster_id}`] = {
          visible: (change.visible ?? logicalVisible) && item.z === rasterPlane,
          opacity: change.opacity ?? opacity
        };
      }
      return next;
    });
  }

  function selectRasterPlane(plane: number, stacks: RasterStack[]): void {
    setRasterPlane(plane);
    setLayerSettings((existing) => activateRasterPlane(stacks, existing, plane));
  }

  function updateExpression(expressionId: string, change: Partial<ExpressionViewState>): void {
    setExpressionViewStates((existing) => ({
      ...existing,
      [expressionId]: { ...existing[expressionId], ...change }
    }));
  }

  function updateOverlay(overlayId: string, change: Partial<OverlayViewState>): void {
    setOverlayViewStates((existing) => ({
      ...existing,
      [overlayId]: { ...existing[overlayId], ...change }
    }));
  }

  function chooseSelection(next: SelectedAnnotation[]): void {
    const previousSingle = selections.find((item) => item.focused) ?? (selections.length === 1 ? selections[0] : null);
    const nextSingle = next.find((item) => item.focused) ?? (next.length === 1 ? next[0] : null);
    setSelections(next);
    setOperationError(null);
    if (
      !nextSingle ||
      !["Polygon", "MultiPolygon"].includes(nextSingle.geometryType) ||
      previousSingle?.groupId !== nextSingle.groupId ||
      previousSingle.id !== nextSingle.id
    ) {
      setPolygonOperation(null);
      setSplitNucleusMode(false);
      setExpandToGapMode(false);
      setVertexDeleteMode(false);
    }
    if (next.length > 0) {
      setActiveGroupId(next[next.length - 1].groupId);
      if (!annotationMode) setDrawMode(null);
    }
  }

  function selectNextIncomplete(document: GroupDocument): void {
    const ids = incompleteFeatureIds(document);
    if (ids.length === 0) return;
    const currentIndex =
      selections.length === 1 && selections[0].groupId === document.spec.group_id
        ? ids.indexOf(selections[0].id)
        : -1;
    const nextId = ids[(currentIndex + 1) % ids.length];
    setActiveGroupId(document.spec.group_id);
    setDrawMode(null);
    setAnnotationMode(null);
    setPolygonOperation(null);
    setExpandToGapMode(false);
    setVertexDeleteMode(false);
    mapEditorRef.current?.selectFeature(document.spec.group_id, nextId);
  }

  function documentContaining(id: string): GroupDocument | undefined {
    return documents?.find((item) => item.payload.geojson.features.some(
      (feature) => String(feature.properties?.instance_id ?? feature.id) === id
    ));
  }

  function showAnnotation(id: string): void {
    const document = documentContaining(id);
    if (!document) return;
    cancelActiveTool();
    setActiveGroupId(document.spec.group_id);
    mapEditorRef.current?.selectFeature(document.spec.group_id, id);
  }

  function selectNextUntypedCell(document: GroupDocument): void {
    const ids = untypedCellIds(document);
    if (ids.length === 0) return;
    const selectedIds = new Set(
      selections
        .filter((item) => item.groupId === document.spec.group_id)
        .map((item) => item.id)
    );
    const currentIndex = ids.findIndex((identifier) => selectedIds.has(identifier));
    const nextId = ids[(currentIndex + 1) % ids.length];
    setActiveGroupId(document.spec.group_id);
    setDrawMode(null);
    setAnnotationMode(null);
    setPolygonOperation(null);
    setSplitNucleusMode(false);
    setFillEmptyRegionType(null);
    setExpandToGapMode(false);
    setVertexDeleteMode(false);
    mapEditorRef.current?.selectFeature(document.spec.group_id, nextId);
  }

  function useServerVersion(document: GroupDocument): void {
    if (!document.conflict) return;
    if (!window.confirm("Discard your local edits and replace them with the server copy?")) return;
    mapEditorRef.current?.replaceGroup(document.spec.group_id, document.conflict.geojson);
    clearHistory(document.spec.group_id);
    setDocuments((existing) =>
      existing?.map((item) =>
        item.spec.group_id === document.spec.group_id
          ? {
              ...item,
              payload: document.conflict!,
              status: "clean",
              conflict: undefined,
              error: undefined,
              version: item.version + 1
            }
          : item
      ) ?? null
    );
  }

  function keepLocalVersion(document: GroupDocument): void {
    if (!document.conflict) return;
    if (!window.confirm("Overwrite the server copy with your local edits?")) return;
    setDocuments((existing) =>
      existing?.map((item) =>
        item.spec.group_id === document.spec.group_id
          ? {
              ...item,
              payload: { ...item.payload, revision: document.conflict!.revision },
              status: "dirty",
              conflict: undefined,
              error: undefined,
              version: item.version + 1
            }
          : item
      ) ?? null
    );
  }

  async function runExport(document: GroupDocument): Promise<void> {
    if (!project || !document.spec.export_url || document.status !== "clean") return;
    setExportState({ groupId: document.spec.group_id, message: "Validating reviewed annotations...", error: false });
    try {
      await exportReviewed(document.spec.export_url, document.payload.revision, project.csrf_token);
      setExportState({
        groupId: document.spec.group_id,
        message: `Reviewed ${document.spec.label} export completed`,
        error: false
      });
    } catch (error) {
      if (error instanceof ApiError && (error.status === 409 || error.status === 412)) {
        await loadConflict(document.spec.group_id, error.message || "The group changed before export");
      }
      setExportState({ groupId: document.spec.group_id, message: messageFrom(error), error: true });
    }
  }

  async function runInitialImport(document: GroupDocument): Promise<void> {
    if (!project || !document.spec.editable || document.status !== "clean") return;
    const initialAvailable = document.payload.initial_available ?? document.spec.initial_available;
    const draftExists = document.payload.draft_exists ?? document.spec.draft_exists;
    const initialRevision = document.payload.initial_revision ?? document.spec.initial_revision;
    const importUrl = document.payload.import_initial_url ?? document.spec.import_initial_url;
    if (!initialAvailable || !initialRevision || !importUrl) return;
    if (
      (document.payload.origin === "reviewed" || draftExists) &&
      !window.confirm(
        "Replace the current working geometry with the latest generated H&E proposals? The current draft is archived and reviewed output is unchanged."
      )
    ) {
      return;
    }

    setImportState({
      groupId: document.spec.group_id,
      message: "Importing generated initial draft...",
      error: false,
      pending: true
    });
    try {
      await importGeneratedInitial(
        importUrl,
        draftExists ? document.payload.revision : initialRevision,
        project.csrf_token
      );
      const reloaded = await getGroup(document.spec.url);
      mapEditorRef.current?.replaceGroup(document.spec.group_id, reloaded.geojson);
      clearHistory(document.spec.group_id);
      setDocuments((existing) =>
        existing?.map((item) =>
          item.spec.group_id === document.spec.group_id
            ? {
                ...item,
                payload: reloaded,
                status: "clean",
                conflict: undefined,
                error: undefined,
                version: item.version + 1
              }
            : item
        ) ?? null
      );
      setImportState({
        groupId: document.spec.group_id,
        message: "Generated initial draft imported",
        error: false,
        pending: false
      });
    } catch (error) {
      setImportState({
        groupId: document.spec.group_id,
        message: messageFrom(error),
        error: true,
        pending: false
      });
    }
  }

  async function runPolygonNormalization(document: GroupDocument): Promise<void> {
    const url = document.spec.normalize_polygons_url;
    if (!project || !url || document.status !== "clean") return;
    if (!window.confirm(
      "Clip polygons to project bounds, keep their largest components, and remove same-kind overlaps from smaller polygons? The current draft is archived before changes."
    )) return;
    setNormalizationState({
      groupId: document.spec.group_id,
      message: "Normalizing polygon geometry...",
      error: false,
      pending: true
    });
    try {
      const result = await normalizeGroupPolygons(
        url, document.payload.revision, project.csrf_token
      );
      const latest = documentsRef.current?.find(
        (item) => item.spec.group_id === document.spec.group_id
      );
      if (!latest || latest.version !== document.version || latest.status !== "clean") {
        await loadConflict(
          document.spec.group_id,
          "Polygon geometry was normalized while the annotation draft was being edited"
        );
        setNormalizationState({
          groupId: document.spec.group_id,
          message: "The draft changed during normalization. Resolve the conflict before continuing.",
          error: true,
          pending: false
        });
        return;
      }
      if (result.changed_feature_ids.length > 0) {
        const history = historiesRef.current[document.spec.group_id] ?? { undo: [], redo: [] };
        history.undo.push(structuredClone(document.payload.geojson));
        if (history.undo.length > HISTORY_LIMIT) history.undo.shift();
        history.redo = [];
        historiesRef.current[document.spec.group_id] = history;
        setHistoryRevision((revision) => revision + 1);
        mapEditorRef.current?.replaceGroup(document.spec.group_id, result.geojson);
        mapEditorRef.current?.clearSelection();
      }
      const next = documentsRef.current?.map((item) =>
        item.spec.group_id === document.spec.group_id
          ? {
              ...item,
              payload: {
                ...item.payload,
                revision: result.revision,
                geojson: result.geojson,
                diagnostics: result.diagnostics,
                ...(result.changed_feature_ids.length > 0
                  ? { origin: "draft", draft_exists: true }
                  : {})
              },
              status: "clean" as const,
              version: item.version + 1,
              error: undefined
            }
          : item
      ) ?? null;
      documentsRef.current = next;
      setDocuments(next);
      const count = result.changed_feature_ids.length;
      setNormalizationState({
        groupId: document.spec.group_id,
        message: count === 0
          ? "All polygons already satisfy the normalization rules."
          : `Normalized ${count} ${count === 1 ? "polygon" : "polygons"}.`,
        error: false,
        pending: false
      });
    } catch (error) {
      if (error instanceof ApiError && error.status === 412) {
        await loadConflict(document.spec.group_id, error.message || "The group changed before normalization");
      }
      setNormalizationState({
        groupId: document.spec.group_id,
        message: messageFrom(error),
        error: true,
        pending: false
      });
    }
  }

  if (loadError) {
    return (
      <main className="fatal-page">
        <a href={`${basePath}/annotations/`} className="back-link">Projects</a>
        <ErrorNotice message={loadError} />
      </main>
    );
  }
  if (!project || !documents) return <Loading label={`Opening ${projectId}`} fullPage />;

  const rasterPresentation = inferRasterPresentation(project.rasters);
  const activeDocument = documents.find((document) => document.spec.group_id === activeGroupId) ?? null;
  const activeGroupSpec = project.groups.find((spec) => spec.group_id === activeGroupId) ?? null;
  const selectedDocument = documents.find((document) => document.spec.group_id === selection?.groupId) ?? null;
  const editableSelectionCount = selections.filter((item) =>
    documents.some(
      (document) =>
        document.spec.group_id === item.groupId &&
        document.spec.editable &&
        document.status !== "conflict"
    )
  ).length;
  const conflicts = documents.filter((document) => document.status === "conflict");
  const errors = documents.filter((document) => document.status === "error");
  const canImportInitial = Boolean(
    activeDocument?.spec.editable &&
    (activeDocument.payload.initial_available ?? activeDocument.spec.initial_available) &&
    activeDocument.payload.origin !== "generated_initial"
  );
  const showingGeneratedInitial = activeDocument?.payload.origin === "generated_initial";
  const selectedEditablePolygon = Boolean(
    selection &&
    selectedDocument?.spec.editable &&
    selectedDocument.status !== "conflict" &&
    ["Polygon", "MultiPolygon"].includes(selection.geometryType)
  );
  const selectedEditableNucleus = selectedEditablePolygon && selection?.properties.annotation_kind === "Nucleus";
  const selectedSplittableBoundary = selectedEditablePolygon &&
    ["Cell", "Nucleus"].includes(String(selection?.properties.annotation_kind));
  const canCreateCellFromNucleus = Boolean(
    selectedEditableNucleus &&
    selection?.groupId === profileDocument?.spec.group_id &&
    !selection.properties.parent_cell_id
  );
  const cellViewDensities = Object.fromEntries(
    cellDensityState.result?.cells.map((cell) => [cell.annotation_id, cell.density]) ?? []
  );
  const cellViewDensityMaximum = robustDensityMaximum(Object.values(cellViewDensities));
  const cellViewDensityRevision = JSON.stringify(cellDensityState.result?.cells ?? []);
  const effectiveCellViewColorBy: CellViewColorBy =
    cellViewColorBy === "gene_density" && cellDensityState.result?.feature === cellViewGene?.name
      ? "gene_density"
      : "cell_type";
  const transcriptOverlay = project.overlays.find((overlay) => overlay.transcript_enrichment_url) ?? null;
  const canAnalyzeTranscripts = Boolean(
    transcriptOverlay &&
    selection?.feature.geometry &&
    ["Polygon", "MultiPolygon"].includes(selection.feature.geometry.type)
  );
  const selectedProfileCellIds = new Set(selections.flatMap((item) =>
    item.groupId === profileDocument?.spec.group_id && item.properties.annotation_kind === "Cell"
      ? [item.id]
      : []
  ));
  const onlySelectedProfileCellId = selectedProfileCellIds.size === 1
    ? [...selectedProfileCellIds][0]
    : null;
  const selectedProfileNucleusCount = selections.filter((item) =>
    item.groupId === profileDocument?.spec.group_id &&
    item.properties.annotation_kind === "Nucleus"
  ).length;
  const untypedCount = profileDocument ? untypedCellIds(profileDocument).length : 0;
  const canEditProfile = Boolean(
    workingMode === "annotation" && profileDocument?.spec.editable && profileDocument.status !== "conflict"
  );
  // A focused nucleus stands for its own cell, as it does in the map's cell operations.
  const focusedProfileCellId = selection && selection.groupId === profileDocument?.spec.group_id
    ? selection.properties.annotation_kind === "Cell"
      ? selection.id
      : selection.properties.annotation_kind === "Nucleus" && typeof selection.properties.parent_cell_id === "string"
        ? selection.properties.parent_cell_id
        : null
    : null;
  const selectedStandaloneNucleusCount = selections.filter((item) =>
    item.groupId === profileDocument?.spec.group_id &&
    item.properties.annotation_kind === "Nucleus" &&
    !item.properties.parent_cell_id
  ).length;
  const canCombineSelectedCells = Boolean(
    canEditProfile &&
    selectedProfileCellIds.size >= 1 &&
    selectedProfileCellIds.size + selectedStandaloneNucleusCount >= 2
  );
  const canIncludeSelectedNuclei = Boolean(
    canEditProfile &&
    onlySelectedProfileCellId &&
    selectedProfileNucleusCount > 0
  );
  const canExpandFocusedCell = Boolean(
    canEditProfile &&
    focusedProfileCellId
  );
  const canRemoveFocusedOverlaps = Boolean(
    profileDocument?.spec.editable &&
    profileDocument.status !== "conflict" &&
    selection?.groupId === profileDocument.spec.group_id &&
    ["Cell", "Nucleus", "Empty"].includes(String(selection.properties.annotation_kind))
  );
  const proposalInstanceIds = new Set(
    nucleusProposalDocument?.payload.geojson.features.flatMap((feature) => {
      const value = feature.properties?.instance_id ?? feature.id;
      return (typeof value === "string" && value.length > 0) || typeof value === "number"
        ? [String(value)]
        : [];
    }) ?? []
  );
  const selectedProposalInstanceIds = nucleusProposalDocument
    ? [...new Set(selections.flatMap((item) => {
        if (item.groupId !== nucleusProposalDocument.spec.group_id) return [];
        return proposalInstanceIds.has(item.id) ? [item.id] : [];
      }))]
    : [];
  const activeHistory = activeGroupId ? historiesRef.current[activeGroupId] : undefined;
  const canUndo = Boolean(activeHistory?.undo.length && activeDocument?.status !== "conflict");
  const canRedo = Boolean(activeHistory?.redo.length && activeDocument?.status !== "conflict");
  const selectedProfileUnitCount = isProfile
    ? selections.filter((item) =>
        item.groupId === profileDocument?.spec.group_id && (
          item.properties.annotation_kind === "Cell" ||
          (item.properties.annotation_kind === "Nucleus" && !item.properties.parent_cell_id) ||
          item.properties.annotation_kind === "Empty" ||
          item.properties.annotation_kind === "Type region" ||
          !["Cell", "Nucleus", "Empty", "Type region"].includes(String(item.properties.annotation_kind ?? ""))
        )
      ).length
    : 0;
  const drawProperties: Record<string, AnnotationValue> =
    activeDocument?.spec.group_id === annotationDocument?.spec.group_id && annotationMode
      ? annotationMode === "nucleus"
        ? isProfile
          ? { annotation_kind: "Nucleus", cell_type: null, cell_type_candidates: [], parent_cell_id: null, empty_region_type: null }
          : { annotation_kind: "Nucleus", cell_type: "Uncertain" }
        : annotationMode === "empty"
          ? {
              annotation_kind: "Empty",
              empty_region_type: emptyRegionType,
              cell_type: null,
              cell_type_candidates: [],
              parent_cell_id: null
            }
        : {
            annotation_kind:
              isProfile
                ? (annotationMode === "type_region" ? "Type region" : "Cell")
                : annotationMode === "body"
                ? "Cell without visible nucleus"
                : "Cell with visible nucleus",
            cell_type: defaultCellType,
            ...(isProfile ? { cell_type_candidates: [], parent_cell_id: null, empty_region_type: null } : {})
          }
      : {};
  const activeToolHint = splitNucleusMode
    ? "Draw cut paths across the focused cell or nucleus; click for bends and double-click to finish each path, then apply the split with ✓."
    : expandToGapMode
      ? "Click an enclosed gap touching the focused cell to expand the cell into it."
    : polygonOperation
      ? `Draw the polygon to ${polygonOperation === "difference" ? "subtract from" : polygonOperation} the focused annotation; double-click to finish.`
      : fillEmptyRegionType
        ? `Click a gap enclosed by cells or empty regions to mark it as ${fillEmptyRegionType}.`
        : vertexDeleteMode
          ? "Click a vertex on the focused polygon to remove it."
          : lassoMode
            ? "Draw around complete cells to select them together."
            : bulkSelectMode
              ? "Click annotations or Cellpose proposals to build a multi-selection."
              : isProfile && drawMode && annotationMode
                ? `Click around the ${annotationMode === "empty" ? "empty region" : annotationMode === "type_region" ? "region" : annotationMode}; double-click the final point to finish.`
                : null;
  const touchScreen = window.matchMedia("(pointer: coarse)").matches;
  const toolHint = touchScreen && activeToolHint
    ? activeToolHint.replaceAll("double-click", "double-tap").replace(/\bClick\b/g, "Tap").replace(/\bclick\b/g, "tap")
    : activeToolHint;

  function cancelActiveTool(): void {
    setDrawMode(null);
    setAnnotationMode(null);
    setLassoMode(false);
    setBulkSelectMode(false);
    setPolygonOperation(null);
    setSplitNucleusMode(false);
    setFillEmptyRegionType(null);
    setExpandToGapMode(false);
    setVertexDeleteMode(false);
    setOperationError(null);
  }

  function changeWorkingMode(mode: WorkingMode): void {
    cancelActiveTool();
    setTypeCommand(null);
    setAssistanceOpen(false);
    setWorkingMode(mode);
    const states = mode === "annotation" ? annotationOverlayStates : explorationOverlayStates;
    setLayerSettings((current) => {
      const next = { ...current };
      for (const overlay of project!.overlays) {
        const key = `overlay:${overlay.overlay_id}`;
        next[key] = { ...next[key], visible: Boolean(states[overlay.overlay_id]?.groups.some(
          (group) => group.enabled && group.genes.some((gene) => gene.enabled)
        )) || (!overlay.category_tile_url && overlay.visible) };
      }
      return next;
    });
  }

  function changeDisplayView(view: DisplayView, groupId = segmentationGroupId): void {
    setDisplayView(view);
    setSegmentationGroupId(groupId);
    if (view === "segmentation" && groupId) updateLayer(`group:${groupId}`, { visible: true });
  }

  function toggleProfilePolygonOperation(operation: PolygonOperation): void {
    setPolygonOperation(polygonOperation === operation ? null : operation);
    setSplitNucleusMode(false);
    setFillEmptyRegionType(null);
    setExpandToGapMode(false);
    setVertexDeleteMode(false);
    setDrawMode(null);
    setLassoMode(false);
    setBulkSelectMode(false);
    setAnnotationMode(null);
    setOperationError(null);
  }

  function toggleProfileVertexDelete(): void {
    setVertexDeleteMode(!vertexDeleteMode);
    setPolygonOperation(null);
    setSplitNucleusMode(false);
    setFillEmptyRegionType(null);
    setExpandToGapMode(false);
    setDrawMode(null);
    setLassoMode(false);
    setBulkSelectMode(false);
    setAnnotationMode(null);
    setOperationError(null);
  }

  return (
    <main className={`workbench ${isProfile ? "profile-workbench" : ""} ${workingMode}-workbench`}>
      <header className={`workbench-header${headerOpen ? " is-open" : ""}`}>
        <a className="compact-brand" href={`${basePath}/annotations/`} aria-label="Back to Bruegel projects">
          <span>Bruegel</span>
        </a>
        <div className="project-title">
          <h1>{project.title}</h1>
          <code>{project.project_id}</code>
        </div>
        <div className="header-actions">
          {returnHref && <a href={returnHref}>Back to result</a>}
          {workingMode !== "comparison" && comparisonGroupId && (
            <Button onClick={() => changeWorkingMode("comparison")}>Compare candidate</Button>
          )}
          {workingMode === "annotation" && profileDocument && (
            <Button onClick={() => setAssistanceOpen(true)}>Check annotations</Button>
          )}
          {transcriptOverlay && (
            <Button
              disabled={!canAnalyzeTranscripts}
              title="Compare transcripts in the focused annotation with another spatial reference"
              onClick={() => setEnrichmentOpen(true)}
            >DE / enrichment</Button>
          )}
          <SaveIndicator documents={documents} />
          <RestartButton
            csrfToken={project.csrf_token}
            available={project.restart_available}
            hasUnsavedChanges={documents.some((document) => document.status !== "clean")}
          />
        </div>
        <button
          type="button"
          className="header-toggle"
          aria-expanded={headerOpen}
          aria-label={headerOpen ? "Hide project controls" : "Show project controls"}
          onClick={() => setHeaderOpen(!headerOpen)}
        >{headerOpen ? "✕" : "⋯"}</button>
        <div className="workbench-mode-controls">
          <label>Mode
            <select aria-label="Working mode" value={workingMode} onChange={(event) => changeWorkingMode(event.target.value as WorkingMode)}>
              <option value="annotation">Annotation</option>
              <option value="exploration">Exploration</option>
              <option value="comparison">Comparison</option>
            </select>
          </label>
          {workingMode !== "comparison" && <label>View
            <select aria-label="Display view" value={displayView} onChange={(event) => changeDisplayView(event.target.value as DisplayView)}>
              <option value="standard">Standard</option>
              <option value="segmentation" disabled={!segmentationGroupId}>Segmentation</option>
            </select>
          </label>}
          {workingMode === "comparison" && <>
            <label>Candidate
              <select aria-label="Comparison candidate" value={comparisonGroupId ?? ""} onChange={(event) => {
                setComparisonGroupId(event.target.value); setComparisonFilter("all"); mapEditorRef.current?.clearSelection();
              }}>
                {!comparisonGroupId && <option value="">No imported candidates</option>}
                {project.groups.filter((group) => group.comparison_url).map((group) => <option key={group.group_id} value={group.group_id}>{group.label}</option>)}
              </select>
            </label>
            <label>Show
              <select aria-label="Comparison view" value={comparisonView} onChange={(event) => {
                const view = event.target.value as ComparisonView;
                setComparisonView(view); setComparisonFilter("all"); mapEditorRef.current?.clearSelection();
                const url = new URL(window.location.href);
                url.searchParams.set("comparison_view", view);
                window.history.replaceState(null, "", url);
              }}>
                <option value="predicted_types">Predicted types</option>
                <option value="manual_types">Manual types</option>
                <option value="type_agreement">Type agreement</option>
                <option value="cell_matches">Cell matches</option>
              </select>
            </label>
            <span className="mode-description">{comparisonView === "cell_matches"
              ? "Read-only · color = cell type · fill pattern = match status"
              : comparisonView === "type_agreement" ? "Solid = types agree · shaded = disagreement or no comparable type"
              : "Read-only · solid color = cell type · no matching threshold"}</span>
          </>}
          {workingMode !== "comparison" && displayView === "segmentation" && (
            <>
              <label>Layer
                <select aria-label="Segmentation layer" value={segmentationGroupId ?? ""} onChange={(event) => changeDisplayView("segmentation", event.target.value)}>
                  {project.groups.filter((group) => group.geometry_types.includes("polygon")).map((group) => (
                    <option key={group.group_id} value={group.group_id}>{group.label}</option>
                  ))}
                </select>
              </label>
              <details className="view-settings">
                <summary>View colors</summary>
                <div className="view-settings-body">
                  {selectedCellViewOverlay?.depth && <label className="depth-scope">Depth <select aria-label="Cell counts depth" value={densityAllDepths ? "all" : "view"} onChange={event => setDensityAllDepths(event.target.value === "all")}><option value="view">{depthLabel(selectedCellViewOverlay.selected_depth!)} · view</option><option value="all">All depths</option></select></label>}
                  <CellViewControls
                    overlay={cellViewOverlay}
                    colorBy={cellViewColorBy}
                    selectedGene={cellViewGene}
                    densityState={cellDensityState}
                    densityMaximum={cellViewDensityMaximum}
                    selectedDensity={selection?.groupId === segmentationGroupId ? cellViewDensities[selection.id] : undefined}
                    onColorBy={setCellViewColorBy}
                    onGene={(gene) => {
                      setCellViewGene(gene);
                      setCellDensityState({ pending: false, result: null, error: null });
                    }}
                  />
                </div>
              </details>
            </>
          )}
          {workingMode === "exploration" && <span className="mode-description">Read-only · search genes and inspect features</span>}
        </div>
      </header>

      {(conflicts.length > 0 || errors.length > 0) && (
        <section className="issue-strip" aria-live="assertive">
          {conflicts.map((document) => (
            <div className="issue conflict" key={document.spec.group_id}>
              <div>
                <strong>Revision conflict in {document.spec.label}</strong>
                <span><MessageWithIds text={document.error ?? ""} onShow={showAnnotation} isKnown={(id) => Boolean(documentContaining(id))} /></span>
              </div>
              <div className="issue-actions">
                <Button onClick={() => useServerVersion(document)}>Discard mine; use server</Button>
                <Button tone="danger" onClick={() => keepLocalVersion(document)}>Overwrite server</Button>
              </div>
            </div>
          ))}
          {errors.map((document) => (
            <div className="issue error" key={document.spec.group_id}>
              <div>
                <strong>Could not save {document.spec.label}</strong>
                <span><MessageWithIds text={document.error ?? ""} onShow={showAnnotation} isKnown={(id) => Boolean(documentContaining(id))} /></span>
              </div>
              <Button onClick={() => setDocuments((items) => items?.map((item) => item.spec.group_id === document.spec.group_id ? { ...item, status: "dirty" } : item) ?? null)}>
                Retry save
              </Button>
            </div>
          ))}
        </section>
      )}

      <div className={`workbench-grid ${tableOpen ? "table-open" : "table-closed"} mobile-panel-${mobilePanel ?? "none"}`}>
        <aside className="layers-panel panel">
          <PanelHeader
            title="Layers"
            meta={
              <Badge>
                {rasterPresentation.ordinary.length + rasterPresentation.stacks.length +
                  project.overlays.length + project.expressions.length + project.groups.length}
              </Badge>
            }
          />
          <LayerSection title="Raster evidence">
            {rasterPresentation.stacks.map((stack) => {
              const activePlane = stack.planes.find((item) => item.z === rasterPlane);
              const setting = activePlane
                ? layerSettings[`raster:${activePlane.raster.raster_id}`]
                : undefined;
              return (
                <LayerControl
                  key={stack.id}
                  label={stack.label}
                  detail={activePlane?.raster.available ? `${activePlane.raster.level_count} pyramid levels` : "Unavailable"}
                  color="#d49145"
                  disabled={!activePlane?.raster.available}
                  setting={{
                    visible: stack.planes.some(
                      (item) => layerSettings[`raster:${item.raster.raster_id}`]?.visible
                    ),
                    opacity: setting?.opacity ?? stack.planes[0].raster.opacity
                  }}
                  onChange={(change) => updateRasterStack(stack, change)}
                />
              );
            })}
            {rasterPresentation.stacks.length > 0 && rasterPresentation.planes.length > 0 && (
              <div className="raster-plane-control">
                <span>Z plane</span>
                <button
                  type="button"
                  aria-label="Previous z plane"
                  title="Previous z plane"
                  onClick={() => {
                    const index = rasterPresentation.planes.indexOf(rasterPlane ?? rasterPresentation.planes[0]);
                    selectRasterPlane(
                      rasterPresentation.planes[(index - 1 + rasterPresentation.planes.length) % rasterPresentation.planes.length],
                      rasterPresentation.stacks
                    );
                  }}
                >-</button>
                <select
                  className="pt-input"
                  value={rasterPlane ?? rasterPresentation.planes[0]}
                  aria-label="Raster z plane"
                  onChange={(event) => selectRasterPlane(Number(event.target.value), rasterPresentation.stacks)}
                >
                  {rasterPresentation.planes.map((plane) => <option value={plane} key={plane}>z{plane}</option>)}
                </select>
                <button
                  type="button"
                  aria-label="Next z plane"
                  title="Next z plane"
                  onClick={() => {
                    const index = rasterPresentation.planes.indexOf(rasterPlane ?? rasterPresentation.planes[0]);
                    selectRasterPlane(
                      rasterPresentation.planes[(index + 1) % rasterPresentation.planes.length],
                      rasterPresentation.stacks
                    );
                  }}
                >+</button>
              </div>
            )}
            {rasterPresentation.ordinary.map((layer) => (
              <div key={layer.raster_id}>
              <LayerControl
                label={rasterDisplayLabel(layer)}
                detail={layer.available ? layer.depth ? "Mean projection" : project.depth_axis ? "2D · all depths" : `${layer.level_count} pyramid levels` : "Unavailable"}
                color="#d49145"
                disabled={!layer.available}
                setting={layerSettings[`raster:${layer.raster_id}`]}
                onChange={(change) => updateLayer(`raster:${layer.raster_id}`, change)}
              />
              {layer.depth && project.depth_axis && depthPreferences && <LayerDepthControl axis={project.depth_axis} shared={depthPreferences.shared} override={depthPreferences.overrides[`raster:${layer.raster_id}`]} label={layer.label} onChange={range => setLayerDepth(`raster:${layer.raster_id}`, range)} />}
              </div>
            ))}
          </LayerSection>
          <LayerSection title="Point overlays">
            {project.overlays.map((layer) => <div key={layer.overlay_id}>{workingMode !== "annotation" ? (
              <ExploreTranscriptControl
                depthControl={layer.depth && project.depth_axis && depthPreferences && <LayerDepthControl axis={project.depth_axis} shared={depthPreferences.shared} override={depthPreferences.overrides[`overlay:${layer.overlay_id}`]} label={layer.label} onChange={range => setLayerDepth(`overlay:${layer.overlay_id}`, range)} />}
                key={layer.overlay_id}
                overlay={layer}
                setting={layerSettings[`overlay:${layer.overlay_id}`]}
                viewState={overlayViewStates[layer.overlay_id]}
                onLayerChange={(change) => updateLayer(`overlay:${layer.overlay_id}`, change)}
                onViewStateChange={(change) => updateOverlay(layer.overlay_id, change)}
              />
            ) : (
              <OverlayControl
                depthControl={layer.depth && project.depth_axis && depthPreferences && <LayerDepthControl axis={project.depth_axis} shared={depthPreferences.shared} override={depthPreferences.overrides[`overlay:${layer.overlay_id}`]} label={layer.label} onChange={range => setLayerDepth(`overlay:${layer.overlay_id}`, range)} />}
                key={layer.overlay_id}
                overlay={layer}
                setting={layerSettings[`overlay:${layer.overlay_id}`]}
                viewState={overlayViewStates[layer.overlay_id]}
                annotationColorSpec={annotationColorSpec}
                csrfToken={project.csrf_token}
                pulsingGroupIds={new Set(
                  pulsingTranscriptGroups
                    .filter((item) => item.overlayId === layer.overlay_id)
                    .map((item) => item.groupId)
                )}
                onLayerChange={(change) => updateLayer(`overlay:${layer.overlay_id}`, change)}
                onViewStateChange={(change) => updateOverlay(layer.overlay_id, change)}
                onPulse={(groupId) => {
                  updateLayer(`overlay:${layer.overlay_id}`, { visible: true });
                  setPulsingTranscriptGroups((current) => current.some((item) =>
                    item.overlayId === layer.overlay_id && item.groupId === groupId
                  )
                    ? current.filter((item) =>
                        item.overlayId !== layer.overlay_id || item.groupId !== groupId
                      )
                    : [...current, { overlayId: layer.overlay_id, groupId }]
                  );
                }}
              />
            )}
            </div>)}
          </LayerSection>
          <LayerSection title="Gene expression">
            {project.expressions.length === 0 && (
              <p className="layer-empty">No expression layers configured</p>
            )}
            {project.expressions.map((expression) => (
              <ExpressionControl
                key={expression.expression_id}
                expression={expression}
                setting={layerSettings[`expression:${expression.expression_id}`]}
                viewState={expressionViewStates[expression.expression_id]}
                onLayerChange={(change) => updateLayer(`expression:${expression.expression_id}`, change)}
                onViewStateChange={(change) => updateExpression(expression.expression_id, change)}
              />
            ))}
          </LayerSection>
          <LayerSection title="Vector groups">
            {comparisonView === "type_agreement" && workingMode === "comparison" && <p>Showing derived type-agreement regions. Use Show to return to individual polygons.</p>}
            {project.groups.filter((spec) => workingMode !== "comparison" || (comparisonView === "type_agreement" ? false : comparisonView === "predicted_types"
              ? spec.group_id === comparisonGroupId : comparisonView === "manual_types"
              ? spec.group_id === comparisonReferenceId : spec.group_id === comparisonGroupId || spec.group_id === comparisonReferenceId)).map((spec) => {
              const document = documents.find((item) => item.spec.group_id === spec.group_id);
              const loadState = groupLoads[spec.group_id];
              const choices = cellTypeChoices(spec);
              const active = spec.group_id === activeGroupId;
              const incompleteIds = document ? incompleteFeatureIds(document) : [];
              return (
                <div className="vector-layer-entry" key={spec.group_id}>
                  <LayerControl
                    label={spec.label}
                    detail={document
                      ? `${document.payload.geojson.features.length} features · ${project.depth_axis ? "2D · " : ""}${workingMode === "comparison" ? "read-only comparison" : spec.editable ? "editable" : "reference"}${incompleteIds.length > 0 ? ` · ${incompleteIds.length} incomplete` : ""}`
                      : loadState?.status === "loading" ? "Loading reference…"
                        : loadState?.status === "error" ? "Could not load reference" : "Reference · loads on demand"}
                    color={spec.color}
                    active={active}
                    setting={layerSettings[`group:${spec.group_id}`]}
                    onActivate={() => {
                      if (spec.group_id !== activeGroupId) {
                        mapEditorRef.current?.clearSelection();
                      }
                      cancelActiveTool();
                      setActiveGroupId(spec.group_id);
                      void loadReferenceGroup(spec);
                    }}
                    onChange={(change) => updateLayer(`group:${spec.group_id}`, change)}
                  />
                  {loadState?.status === "error" && (
                    <div className="operation-error" role="alert">
                      <span>{loadState.error}</span>
                      <Button onClick={() => void loadReferenceGroup(spec)}>Retry loading {spec.label}</Button>
                    </div>
                  )}
                  {active && choices.length > 0 && !isProfile && (
                    <div className="cell-type-legend" aria-label="Cell type colours">
                      {choices.map((choice, index) => (
                        <span key={choice}>
                          <i style={{ backgroundColor: cellTypeColor(spec, choice) }} />
                          {cellTypeShortcut(index) && <kbd>{cellTypeShortcut(index)}</kbd>}
                          {choice}
                        </span>
                      ))}
                      <span><i style={{ backgroundColor: "#f7e35f" }} />Nucleus</span>
                      {emptyRegionTypes.length > 0 && <span><i style={{ backgroundColor: "#6f6f6f" }} />Empty</span>}
                      <span><i style={{ backgroundColor: spec.color }} />Not assigned</span>
                      {document && incompleteIds.length > 0 && (
                        <button
                          type="button"
                          className="next-incomplete"
                          onClick={() => selectNextIncomplete(document)}
                        >
                          Next incomplete ({incompleteIds.length})
                        </button>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </LayerSection>
          <div className="project-note">
            <span>Coordinate contract</span>
            <p>{project.coordinate_system}</p>
            <code>{project.width.toLocaleString()} × {project.height.toLocaleString()} px</code>
          </div>
        </aside>

        <section className="map-column">
          <div className="map-toolbar" aria-label={workingMode === "annotation" ? "Drawing tools" : "Exploration tools"}>
            {workingMode !== "annotation" ? (
              <div className="tool-group">
                <span className="mode-description">Inspect and navigate</span>
                <Button active={!bulkSelectMode} onClick={() => setBulkSelectMode(false)}>Single</Button>
                <Button active={bulkSelectMode} onClick={() => setBulkSelectMode(!bulkSelectMode)}>Multiple</Button>
                <Button disabled={selections.length === 0} onClick={() => mapEditorRef.current?.zoomToSelected()}>Locate</Button>
              </div>
            ) : isProfile ? (
              <div className="tool-group profile-tools">
                <div className="profile-tool-cluster" aria-label="Selection tools">
                  <span className="profile-tool-label">Select</span>
                  <div className="profile-tool-actions">
                    <Button
                      active={!drawMode && !lassoMode && !bulkSelectMode && !polygonOperation && !splitNucleusMode && !fillEmptyRegionType && !expandToGapMode && !vertexDeleteMode}
                      title="Select and edit one biological unit (V)"
                      aria-keyshortcuts="V"
                      onClick={() => {
                        setDrawMode(null); setLassoMode(false); setBulkSelectMode(false); setAnnotationMode(null);
                        setPolygonOperation(null); setSplitNucleusMode(false); setFillEmptyRegionType(null); setExpandToGapMode(false); setVertexDeleteMode(false);
                      }}
                    ><ToolIcon name="select" />Single</Button>
                    <Button
                      active={bulkSelectMode}
                      aria-pressed={bulkSelectMode}
                      title="Select multiple cells, nuclei, empty regions, or Cellpose proposals"
                      onClick={() => {
                        setBulkSelectMode(!bulkSelectMode); setDrawMode(null); setLassoMode(false); setAnnotationMode(null);
                        setPolygonOperation(null); setSplitNucleusMode(false); setFillEmptyRegionType(null); setExpandToGapMode(false); setVertexDeleteMode(false);
                      }}
                    ><ToolIcon name="bulk" />Multiple</Button>
                    <Button
                      active={lassoMode}
                      title="Freehand-select fully contained cells (R)"
                      aria-keyshortcuts="R"
                      onClick={() => {
                        setLassoMode(!lassoMode); setBulkSelectMode(false); setDrawMode(null); setAnnotationMode(null);
                        setPolygonOperation(null); setSplitNucleusMode(false); setFillEmptyRegionType(null); setExpandToGapMode(false); setVertexDeleteMode(false);
                      }}
                    ><ToolIcon name="lasso" />Lasso</Button>
                  </div>
                </div>

                <div className="profile-tool-cluster" aria-label="Drawing tools">
                  <span className="profile-tool-label">Draw</span>
                  <div className="profile-tool-actions">
                    <Button
                      active={annotationMode === "cell"}
                      disabled={!canEditProfile}
                      title="Draw a new cell polygon (C)"
                      aria-keyshortcuts="C"
                      onClick={() => activateAnnotationMode("cell", false)}
                    ><ToolIcon name="cell" />Cell</Button>
                    <Button
                      active={annotationMode === "nucleus"}
                      disabled={!canEditProfile}
                      title="Draw a new nucleus polygon (N)"
                      aria-keyshortcuts="N"
                      onClick={() => activateAnnotationMode("nucleus", false)}
                    ><ToolIcon name="nucleus" />Nucleus</Button>
                    {emptyRegionTypes.length > 0 && (
                        <Button
                          active={annotationMode === "empty"}
                          disabled={!canEditProfile}
                          title="Draw a new empty-region polygon (E)"
                          aria-keyshortcuts="E"
                          onClick={() => activateAnnotationMode("empty", false)}
                        ><ToolIcon name="empty" />Empty</Button>
                    )}
                    {supportsTypeRegions && (
                      <Button
                        active={annotationMode === "type_region"}
                        disabled={!canEditProfile}
                        title="Draw a typed area without asserting individual cell boundaries"
                        onClick={() => activateAnnotationMode("type_region", false)}
                      ><ToolIcon name="region" />Region</Button>
                    )}
                  </div>
                </div>

                <div className="profile-tool-cluster" aria-label="Cell tools">
                  <span className="profile-tool-label">Cells</span>
                  <div className="profile-tool-actions">
                    <Button
                      disabled={!canCreateCellFromNucleus}
                      title="Select one standalone nucleus to create and pair a cell with the same boundary"
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.createCellFromFocusedNucleus();
                      }}
                    ><ToolIcon name="cell" />From nucleus</Button>
                    <Button
                      disabled={!canIncludeSelectedNuclei}
                      title="Expand one selected cell to include its linked or separately selected nuclei"
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.includeSelectedNuclei();
                      }}
                    ><ToolIcon name="include" />Include</Button>
                    <Button
                      disabled={!canExpandFocusedCell}
                      title="Select one cell to grow it outward by 5 pixels without crossing cells or empty regions"
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.expandFocusedCell();
                      }}
                    ><ToolIcon name="expand" />Grow</Button>
                    <Button
                      active={expandToGapMode}
                      disabled={!canExpandFocusedCell}
                      title="Select one cell, activate this tool, then click an enclosed gap touching it"
                      onClick={() => {
                        setExpandToGapMode(!expandToGapMode);
                        setDrawMode(null); setLassoMode(false); setBulkSelectMode(false); setAnnotationMode(null);
                        setPolygonOperation(null); setSplitNucleusMode(false); setFillEmptyRegionType(null); setVertexDeleteMode(false);
                        setOperationError(null);
                      }}
                    ><ToolIcon name="grow-to" />Fill</Button>
                    <Button
                      disabled={!canCombineSelectedCells}
                      title="Select a cell with other cells or standalone nuclei; the focused (or first selected) cell absorbs the other cells, keeping its identity and type, and grows over the nuclei, which become its nuclei"
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.combineSelectedCells("union");
                      }}
                    ><ToolIcon name="union" />Merge</Button>
                    <Button
                      disabled={!canCombineSelectedCells}
                      title="Select a cell with other cells or standalone nuclei; subtract them from the focused (or first selected) cell"
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.combineSelectedCells("difference");
                      }}
                    ><ToolIcon name="subtract" />Subtract</Button>
                  </div>
                </div>

                <div className="profile-tool-cluster" aria-label="Polygon tools">
                  <span className="profile-tool-label">Shape</span>
                  <div className="profile-tool-actions">
                    {emptyRegionTypes.length > 0 && <Button
                      active={Boolean(fillEmptyRegionType)}
                      disabled={!canEditProfile || !emptyRegionType}
                      title="Click a completely enclosed gap to create an empty region (F)"
                      aria-keyshortcuts="F"
                      onClick={() => {
                        setFillEmptyRegionType(fillEmptyRegionType ? null : emptyRegionType);
                        setDrawMode(null); setLassoMode(false); setBulkSelectMode(false); setAnnotationMode(null);
                        setPolygonOperation(null); setSplitNucleusMode(false); setExpandToGapMode(false); setVertexDeleteMode(false);
                        setOperationError(null);
                      }}
                    ><ToolIcon name="fill" />Fill gap</Button>}
                    <Button
                      disabled={!canRemoveFocusedOverlaps}
                      title="Select one cell, nucleus, or empty region to trim overlaps with other editable boundaries (X)"
                      aria-keyshortcuts="X"
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.removeFocusedOverlaps();
                      }}
                    ><ToolIcon name="trim" />Trim</Button>
                    <Button
                      active={splitNucleusMode}
                      disabled={!selectedSplittableBoundary}
                      title="Select one cell or nucleus, then draw staged cut paths (S)"
                      aria-keyshortcuts="S"
                      onClick={() => {
                        setSplitNucleusMode(!splitNucleusMode);
                        setDrawMode(null); setLassoMode(false); setBulkSelectMode(false); setAnnotationMode(null);
                        setPolygonOperation(null); setFillEmptyRegionType(null); setExpandToGapMode(false); setVertexDeleteMode(false);
                      }}
                    ><ToolIcon name="split" />Split</Button>
                    <Button
                      disabled={!(canEditProfile && selectedEditableNucleus && selection?.groupId === profileDocument?.spec.group_id)}
                      title="Select one nucleus that lies across several cells; cut it along the cell boundaries so each cell gets its own piece as its nucleus"
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.splitFocusedNucleusByCells();
                      }}
                    ><ToolIcon name="split" />By cells</Button>
                    <Button
                      active={polygonOperation === "union"}
                      disabled={!selectedEditablePolygon}
                      title="Select one editable polygon, then draw an area to add to it"
                      onClick={() => toggleProfilePolygonOperation("union")}
                    ><ToolIcon name="add" />Add</Button>
                    <Button
                      active={polygonOperation === "intersection"}
                      disabled={!selectedEditablePolygon}
                      title="Select one editable polygon, then draw an area whose overlap should be kept"
                      onClick={() => toggleProfilePolygonOperation("intersection")}
                    ><ToolIcon name="intersect" />Intersect</Button>
                    <Button
                      active={polygonOperation === "difference"}
                      disabled={!selectedEditablePolygon}
                      title="Select one editable polygon, then draw an area to cut out of it"
                      onClick={() => toggleProfilePolygonOperation("difference")}
                    ><ToolIcon name="cut" />Cut</Button>
                    <Button
                      active={vertexDeleteMode}
                      disabled={!selectedEditablePolygon}
                      title="Select one editable polygon, then click a vertex to remove it"
                      onClick={toggleProfileVertexDelete}
                    ><ToolIcon name="vertex" />Delete vertex</Button>
                  </div>
                </div>

                <div className="profile-tool-cluster" aria-label="History and deletion tools">
                  <span className="profile-tool-label">Edit</span>
                  <div className="profile-tool-actions">
                    <Button
                      tone="danger"
                      disabled={editableSelectionCount === 0}
                      title="Delete the selected biological units or empty regions (Delete or Backspace)"
                      aria-keyshortcuts="Delete Backspace"
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.deleteSelected();
                      }}
                    ><ToolIcon name="delete" />Delete</Button>
                    <Button disabled={!canUndo} title="Undo (Ctrl/Command+Z)" onClick={() => moveThroughHistory("undo")}>
                      <ToolIcon name="undo" />Undo
                    </Button>
                    <Button disabled={!canRedo} title="Redo (Ctrl/Command+Shift+Z)" onClick={() => moveThroughHistory("redo")}>
                      <ToolIcon name="redo" />Redo
                    </Button>
                  </div>
                </div>

                <div className="profile-tool-cluster" aria-label="Information tools">
                  <span className="profile-tool-label">Info</span>
                  <div className="profile-tool-actions">
                    <Button
                      disabled={!(
                        selection?.feature.geometry &&
                        ["Polygon", "MultiPolygon"].includes(selection.feature.geometry.type) &&
                        transcriptOverlay?.transcript_enrichment_url
                      )}
                      title="List the genes most enriched in the selected shape (G)"
                      aria-keyshortcuts="G"
                      onClick={() => setCellGenesOpen(true)}
                    ><ToolIcon name="genes" />Top genes</Button>
                    <Button
                      className="tool-help-button"
                      title="What each tool does"
                      onClick={(event) => {
                        // The help lists the toolbar's own buttons, so it cannot drift from them.
                        const toolbar = event.currentTarget.closest(".profile-tools");
                        setToolHelp([...toolbar?.querySelectorAll<HTMLButtonElement>(".pt-button:not(.tool-help-button)") ?? []].map((button) => ({
                          icon: button.querySelector("svg")?.outerHTML ?? "",
                          name: button.textContent?.trim() ?? "",
                          description: button.title
                        })));
                      }}
                    ><ToolIcon name="help" />Help</Button>
                  </div>
                </div>
                {typeCommand && (
                  <span className="type-command" role="status">
                    {typeCommand.candidate ? "Candidate" : "Primary"}: T{typeCommand.digits || "…"} Enter
                  </span>
                )}
              </div>
            ) : (
              <>
            <div className="tool-group">
              {annotationDocument && (
                <div className="annotation-mode-tools" aria-label="Annotation modes">
                  <Button
                    active={annotationMode === "cell"}
                    aria-keyshortcuts="C"
                    title="Draw cells with a visible nucleus (C); Shift+C changes the selected polygon"
                    onClick={() => activateAnnotationMode("cell", false)}
                  >
                    <kbd>C</kbd> Cell
                  </Button>
                  <Button
                    active={annotationMode === "nucleus"}
                    aria-keyshortcuts="N"
                    title="Draw nuclei (N); Shift+N changes the selected polygon"
                    onClick={() => activateAnnotationMode("nucleus", false)}
                  >
                    <kbd>N</kbd> Nucleus
                  </Button>
                  <Button
                    active={annotationMode === "body"}
                    aria-keyshortcuts="B"
                    title="Draw cells without a visible nucleus (B); Shift+B changes the selected polygon"
                    onClick={() => activateAnnotationMode("body", false)}
                  >
                    <kbd>B</kbd> No nucleus
                  </Button>
                  {defaultCellType && <span className="next-cell-type">Next: {defaultCellType}</span>}
                </div>
              )}
              <Button
                active={!drawMode && !polygonOperation && !vertexDeleteMode}
                aria-keyshortcuts="V"
                title="Select and edit features (V)"
                onClick={() => {
                  setDrawMode(null);
                  setAnnotationMode(null);
                  setPolygonOperation(null);
                  setVertexDeleteMode(false);
                  setOperationError(null);
                }}
              >
                Select
              </Button>
              <Button
                active={bulkSelectMode}
                aria-pressed={bulkSelectMode}
                title="Toggle several annotations by tapping them; Shift-click works without this mode"
                onClick={() => {
                  setBulkSelectMode(!bulkSelectMode);
                  setDrawMode(null);
                  setAnnotationMode(null);
                  setPolygonOperation(null);
                  setVertexDeleteMode(false);
                }}
              >
                Bulk select
              </Button>
              <Button
                active={vertexDeleteMode}
                disabled={!selectedEditablePolygon || selectedDocument?.status === "conflict"}
                title="Select a polygon, then tap or click one of its red vertex handles"
                onClick={() => {
                  setVertexDeleteMode(!vertexDeleteMode);
                  setDrawMode(null);
                  setAnnotationMode(null);
                  setPolygonOperation(null);
                  setOperationError(null);
                }}
              >
                Remove vertex
              </Button>
              {activeDocument?.spec.geometry_types.map((kind) => (
                <Button
                  key={kind}
                  disabled={!activeDocument.spec.editable || activeDocument.status === "conflict"}
                  active={drawMode === kind}
                  aria-keyshortcuts={kind === "polygon" ? "P" : undefined}
                  title={kind === "polygon" ? "Draw polygon (P); Escape cancels" : `Draw ${kind}; Escape cancels`}
                  onClick={() => {
                    setDrawMode(drawMode === kind ? null : kind);
                    setAnnotationMode(null);
                    setPolygonOperation(null);
                    setVertexDeleteMode(false);
                    setOperationError(null);
                    updateLayer(`group:${activeDocument.spec.group_id}`, { visible: true });
                  }}
                >
                  {kind === "path" ? "Draw path" : `Draw ${kind}`}
                </Button>
              ))}
              {(["union", "intersection", "difference"] as PolygonOperation[]).map((operation) => (
                <Button
                  key={operation}
                  disabled={!selectedEditablePolygon || selectedDocument?.status === "conflict"}
                  active={polygonOperation === operation}
                  title="Select a polygon, then draw the polygon operand"
                  onClick={() => {
                    setPolygonOperation(polygonOperation === operation ? null : operation);
                    setDrawMode(null);
                    setVertexDeleteMode(false);
                    setOperationError(null);
                  }}
                >
                  {operation === "intersection"
                    ? "Intersect"
                    : operation === "difference"
                      ? "Subtract"
                      : "Union"}
                </Button>
              ))}
            </div>
            <div className="tool-group secondary-tools">
              <span className="shortcut-hint"><kbd>V</kbd> select <kbd>P</kbd> polygon <kbd>G</kbd> top genes <kbd>Esc</kbd> cancel</span>
              <Button
                disabled={!canUndo}
                aria-keyshortcuts="Control+Z Meta+Z"
                title="Undo the last geometry or field change (Ctrl/Command+Z)"
                onClick={() => moveThroughHistory("undo")}
              >
                Undo
              </Button>
              <Button
                disabled={!canRedo}
                aria-keyshortcuts="Control+Shift+Z Meta+Shift+Z Control+Y"
                title="Redo the last undone change"
                onClick={() => moveThroughHistory("redo")}
              >
                Redo
              </Button>
              <Button
                disabled={selections.length === 0}
                aria-keyshortcuts="L"
                title="Locate selected feature (L)"
                onClick={() => mapEditorRef.current?.zoomToSelected()}
              >
                Locate
              </Button>
              <Button
                tone="danger"
                disabled={editableSelectionCount === 0}
                aria-keyshortcuts="Delete Backspace"
                title="Delete selected annotations (Delete or Backspace)"
                onClick={() => mapEditorRef.current?.deleteSelected()}
              >
                Delete{editableSelectionCount > 1 ? ` ${editableSelectionCount}` : ""}
              </Button>
            </div>
              </>
            )}
          </div>
          {operationError && <div className="operation-error" role="alert"><MessageWithIds text={operationError} onShow={showAnnotation} isKnown={(id) => Boolean(documentContaining(id))} /></div>}
          <div className="map-frame">
            <MapEditor
              onDepthLoadingChange={setDepthLoading}
              ref={mapEditorRef}
              project={project}
              groups={documents}
              layerSettings={effectiveLayerSettings}
              comparisonStyles={comparisonStyles}
              typeAgreementOverlay={typeAgreementOverlay}
              expressionViewStates={expressionViewStates}
              overlayViewStates={renderableOverlayViewStates}
              activeGroupId={activeGroupId}
              drawMode={drawMode}
              drawProperties={drawProperties}
              lassoMode={lassoMode}
              splitNucleusMode={splitNucleusMode}
              fillEmptyRegionType={fillEmptyRegionType}
              expandToGapMode={expandToGapMode}
              polygonOperation={polygonOperation}
              vertexDeleteMode={vertexDeleteMode}
              bulkSelectMode={bulkSelectMode}
              profileGroupId={project.annotation_profile?.group_id ?? null}
              profileDisplayMode={profileDisplayMode}
              profileLineWeight={profileLineWeight}
              emphasizedGroupId={emphasizedGroupId}
              cellViewColorBy={effectiveCellViewColorBy}
              cellViewDensities={cellViewDensities}
              cellViewDensityMaximum={cellViewDensityMaximum}
              cellViewDensityRevision={cellViewDensityRevision}
              pulsingOverlayGroups={workingMode === "annotation" ? pulsingTranscriptGroups : []}
              suggestionHighlight={suggestedCellType && selection && profileDocument
                ? { groupId: selection.groupId, featureId: selection.id, color: cellTypeColor(profileDocument.spec, suggestedCellType) }
                : null}
              reviewRegions={reviewRegions.map((region) => region.extent)}
              activeReviewRegion={reviewRegions.length ? reviewIndex : undefined}
              onSuggestionPick={(cellType) => {
                if (suggestionsEnabled) mapEditorRef.current?.classifySelected(cellType);
              }}
              suggestionLabel={cellSuggestion && profileDocument ? {
                groupId: profileDocument.spec.group_id,
                featureId: cellSuggestion.cellId,
                content: suggestionOptions.length === 0 ? (
                  <span>No clear markers ({cellSuggestion.transcriptCount ?? 0} transcripts)</span>
                ) : (
                  <span className="cell-suggestion-body">
                    {suggestionOptions.map((option, index) => (
                      <button
                        type="button"
                        key={option.cellType}
                        data-cell-type={option.cellType}
                        title={`Set ${option.cellType}`}
                        className={`cell-suggestion-option${index === shownSuggestion ? " is-active" : ""}`}
                      >
                        <span className="cell-suggestion-swatch" style={{ background: cellTypeColor(profileDocument.spec, option.cellType) }} />
                        <span>{option.cellType}</span>
                        <span className="cell-suggestion-key">
                          {pendingSuggestion ? index === shownSuggestion ? "↵" : "" : option.cellType === selection?.properties.cell_type ? "✓" : ""}
                        </span>
                      </button>
                    ))}
                    <span className="cell-suggestion-markers">
                      {suggestionOptions[shownSuggestion]?.markers.slice(0, 3).map(({ gene, count }) => `${gene} ${count}`).join(" · ")}
                    </span>
                    {pendingSuggestion && suggestionOptions.length > 1 && <span className="cell-suggestion-hint">Tab for next</span>}
                  </span>
                )
              } : null}
              lockedGroupIds={documents
                .filter((document) =>
                  document.status === "conflict" ||
                  workingMode !== "annotation" ||
                  (nucleusProposalState.pending && document.spec.group_id === profileDocument?.spec.group_id)
                )
                .map((document) => document.spec.group_id)}
              onGroupChange={updateGeojson}
              onSelectionChange={chooseSelection}
              onCoordinateChange={(value) => {
                if (coordinateRef.current) coordinateRef.current.textContent = value;
              }}
              onOperationError={setOperationError}
              onSplitComplete={() => setSplitNucleusMode(false)}
              onExpandToComplete={() => setExpandToGapMode(false)}
            />
            {project.depth_axis && depthPreferences && <FloatingDepthControl
              axis={project.depth_axis}
              value={depthPreferences.shared}
              onChange={shared => setDepthPreferences(current => current && ({ ...current, shared }))}
              loading={depthLoading || appliedDepth !== depthPreferences}
            />}
            {(drawMode === "polygon" || polygonOperation) && !splitNucleusMode && (
              <div className="map-fab-group touch-only">
                <button
                  type="button"
                  className="map-fab"
                  aria-label="Remove the last point"
                  title="Remove the last point"
                  onClick={() => mapEditorRef.current?.removeLastDrawPoint()}
                ><ToolIcon name="undo" /></button>
                <button
                  type="button"
                  className="map-fab primary"
                  aria-label="Finish the shape"
                  title="Finish the shape"
                  onClick={() => mapEditorRef.current?.finishDrawing()}
                ><ToolIcon name="apply" /></button>
              </div>
            )}
            {canEditProfile && untypedCount > 0 && !drawMode && !polygonOperation && !splitNucleusMode &&
              !lassoMode && !fillEmptyRegionType && !expandToGapMode && !vertexDeleteMode && (
              <div className="map-fab-group">
                <button
                  type="button"
                  className="map-fab map-fab-pill"
                  title="Select the next cell without a type"
                  onClick={() => selectNextUntypedCell(profileDocument!)}
                ><ToolIcon name="next" />{untypedCount} untyped</button>
              </div>
            )}
            {reviewRegions.length > 0 && (
              <div className="review-regions" role="group" aria-label="Regions to review">
                <button
                  type="button"
                  aria-label="Previous region"
                  title="Previous region ([)"
                  onClick={() => setReviewIndex((reviewIndex + reviewRegions.length - 1) % reviewRegions.length)}
                >‹</button>
                <span>
                  <strong>{reviewIndex + 1} / {reviewRegions.length}</strong>
                  {reviewRegions[reviewIndex].label && <small>{reviewRegions[reviewIndex].label}</small>}
                </span>
                <button
                  type="button"
                  aria-label="Next region"
                  title="Next region (])"
                  onClick={() => setReviewIndex((reviewIndex + 1) % reviewRegions.length)}
                >›</button>
              </div>
            )}
            {splitNucleusMode && (
              <div className="map-fab-group">
                <button
                  type="button"
                  className="map-fab"
                  title="Remove the latest cut path (Backspace)"
                  aria-label="Remove the latest cut path"
                  onClick={() => mapEditorRef.current?.undoLastSplitCut()}
                ><ToolIcon name="undo" /></button>
                <button
                  type="button"
                  className="map-fab primary"
                  title="Apply the split (Enter)"
                  aria-label="Apply the split"
                  onClick={() => mapEditorRef.current?.applySplitCuts()}
                ><ToolIcon name="apply" /></button>
              </div>
            )}
            {activeToolHint && (
              <div className="vertex-help tool-guidance" role="status">
                <span>{toolHint}</span>
                <div>
                  <Button onClick={cancelActiveTool}>Cancel <kbd>Esc</kbd></Button>
                </div>
              </div>
            )}
            {workingMode === "annotation" && !isProfile && selectedEditablePolygon && !drawMode && !polygonOperation && (
              <div className="vertex-help">
                <span>Drag a handle to move it or an edge handle to add a point.</span>
                <Button
                  active={vertexDeleteMode}
                  onClick={() => setVertexDeleteMode(!vertexDeleteMode)}
                >
                  Remove vertex
                </Button>
              </div>
            )}
            <div className="coordinate-readout" ref={coordinateRef}>x --  y --</div>
            <div className="map-scale-label">full-resolution x/y</div>
          </div>
        </section>

        <aside className="inspector-panel panel">
          <PanelHeader
            title="Inspector"
            meta={
              isProfile && selections.length > 0
                ? selectedProfileUnitCount > 0
                  ? <Badge>{selectedProfileUnitCount} {selectedProfileUnitCount === 1 ? "unit" : "units"}</Badge>
                  : <Badge>{selectedProposalInstanceIds.length} {selectedProposalInstanceIds.length === 1 ? "proposal" : "proposals"}</Badge>
                : selections.length > 1
                ? <Badge>{selections.length} selected</Badge>
                : selection
                  ? <Badge>{selection.geometryType}</Badge>
                  : undefined
            }
          />
          {workingMode === "comparison" ? <TypingComparison
            result={comparisonResult} group={comparisonGroup} referenceGroup={comparisonReference?.spec} styles={comparisonStyles} selection={selection}
            filter={comparisonFilter} onFilter={(value) => { setComparisonFilter(value); mapEditorRef.current?.clearSelection(); }}
            view={comparisonView}
            areaResult={typeAreaResult}
            areaOverlay={typeAgreementOverlay}
            pending={comparisonPending} error={comparisonError}
            onSelect={(row) => {
              if (!comparisonResult) return;
              mapEditorRef.current?.clearSelection();
              if (row.reference_id && comparisonView !== "predicted_types") mapEditorRef.current?.selectFeatures(comparisonResult.reference_group_id, [row.reference_id], "add");
              if (row.prediction_id && comparisonView !== "manual_types") mapEditorRef.current?.selectFeatures(comparisonResult.prediction_group_id, [row.prediction_id], "add");
              mapEditorRef.current?.zoomToSelected();
            }}
          /> : workingMode === "exploration" ? (
            <>
              {selection && selectedDocument ? (
                <section className="exploration-inspector">
                  <strong>{selectedDocument.spec.label}</strong>
                  <code>{selection.id}</code>
                  <small>{selection.geometryType} · read-only in Exploration</small>
                  <dl>
                    {Object.entries(selection.properties).filter(([name, value]) =>
                      name !== "instance_id" && value !== null && value !== "" &&
                      (!Array.isArray(value) || value.length > 0)
                    ).map(([name, value]) => (
                      <div key={name}>
                        <dt>{name.replaceAll("_", " ")}</dt>
                        <dd>{Array.isArray(value) ? value.join(", ") : String(value)}</dd>
                      </div>
                    ))}
                  </dl>
                </section>
              ) : <div className="inspector-empty"><strong>Explore the data</strong><p>Search for genes in the layers panel, or select a feature to inspect its properties.</p></div>}
              <div className="inspector-footer">
                <Button disabled={selections.length === 0} onClick={() => mapEditorRef.current?.zoomToSelected()}>Locate selection</Button>
                <Button disabled={selections.length === 0} onClick={() => mapEditorRef.current?.clearSelection()}>Clear selection</Button>
              </div>
            </>
          ) : isProfile && profileDocument ? (
            <ProfileInspector
              document={profileDocument}
              selections={selections}
              focused={selection?.groupId === profileDocument.spec.group_id ? selection : null}
              nextPrimary={defaultCellType}
              drawingMode={annotationMode}
              displayMode={profileDisplayMode}
              lineWeight={profileLineWeight}
              searchRef={cellTypeSearchRef}
              emptyRegionTypes={emptyRegionTypes}
              emptyRegionType={emptyRegionType}
              nucleusProposalsAvailable={Boolean(
                project.annotation_profile?.accept_nucleus_proposals_url &&
                nucleusProposalDocument &&
                nucleusProposalDocument.payload.origin !== "empty" &&
                nucleusProposalDocument.payload.geojson.features.length > 0
              )}
              nucleusProposalPending={nucleusProposalState.pending}
              selectedProposalCount={selectedProposalInstanceIds.length}
              proposalCount={nucleusProposalDocument?.payload.geojson.features.length ?? 0}
              nucleusProposalMessage={nucleusProposalState.message}
              nucleusProposalError={nucleusProposalState.error}
              onPrimary={(value) => {
                if (selections.length > 0) mapEditorRef.current?.classifySelected(value);
                else setDefaultCellType(value);
                if (annotationMode === "type_region") setDefaultCellType(value);
              }}
              onToggleCandidate={(value) => mapEditorRef.current?.toggleSelectedCandidate(value)}
              onClearCandidates={() => mapEditorRef.current?.clearSelectedCandidates()}
              onKind={(kind) => {
                cancelActiveTool();
                mapEditorRef.current?.setFocusedProfileKind(kind, emptyRegionType);
              }}
              onEmptyRegionType={(value) => {
                setEmptyRegionType(value);
                if (fillEmptyRegionType) setFillEmptyRegionType(value);
                if (selections.some((item) => item.properties.annotation_kind === "Empty")) {
                  mapEditorRef.current?.updateSelectedProperty(
                    "empty_region_type",
                    value,
                    profileDocument.spec.group_id
                  );
                }
              }}
              onDisplayMode={setProfileDisplayMode}
              onLineWeight={setProfileLineWeight}
              onLocate={() => mapEditorRef.current?.zoomToSelected()}
              onClear={() => mapEditorRef.current?.clearSelection()}
              onAddSelectedNuclei={() => void transferNucleusProposals(selectedProposalInstanceIds)}
              onAddVisibleNuclei={() => {
                const extent = mapEditorRef.current?.getVisibleExtent();
                if (extent) void transferNucleusProposals(undefined, extent, "visible safe");
              }}
              onAddAllNuclei={() => void transferNucleusProposals()}
              onNextUntyped={() => selectNextUntypedCell(profileDocument)}
            />
          ) : selections.length > 1 ? (
            <BulkInspector
              selections={selections}
              documents={documents}
              onChange={(name, value) =>
                mapEditorRef.current?.updateSelectedProperty(name, value)
              }
              onLocate={() => mapEditorRef.current?.zoomToSelected()}
              onClear={() => mapEditorRef.current?.clearSelection()}
              onDelete={() => mapEditorRef.current?.deleteSelected()}
            />
          ) : selection && selectedDocument ? (
            <FeatureInspector
              selection={selection}
              document={selectedDocument}
              onChange={(name, value) => mapEditorRef.current?.updateSelectedProperty(name, value)}
            />
          ) : (
            <div className="inspector-empty">
              <div className="selection-glyph" aria-hidden="true" />
              <strong>No feature selected</strong>
              <p>Select a vector feature to review its fields, or choose a drawing tool to add evidence.</p>
            </div>
          )}

          {workingMode === "annotation" && activeDocument?.spec.editable && (
            <div className="review-actions">
              {showingGeneratedInitial && (
                <Notice className="generated-active">
                  <div>
                    <span>Automated starting geometry</span>
                    <p>
                      These generated candidates are directly editable. The first change creates a
                      separate working draft.
                    </p>
                  </div>
                </Notice>
              )}
              {canImportInitial && (
                <div className="import-block">
                  <div>
                    <span>Generated evidence</span>
                    <p>Replace the working geometry with the latest full-resolution H&E proposals.</p>
                  </div>
                  <Button
                    className="import-button"
                    disabled={activeDocument.status !== "clean" || importState?.pending === true}
                    onClick={() => void runInitialImport(activeDocument)}
                  >
                    {activeDocument.payload.draft_exists ? "Reset to latest H&E proposals" : "Import H&E proposals"}
                  </Button>
                  {activeDocument.status !== "clean" && (
                    <small>Import is available after current changes are resolved.</small>
                  )}
                  {importState?.groupId === activeDocument.spec.group_id && (
                    <div className={importState.error ? "import-message error-text" : "import-message"} role="status">
                      {importState.message}
                    </div>
                  )}
                </div>
              )}
              {activeDocument.spec.normalize_polygons_url && (
                <div className="normalize-block">
                  <div>
                    <span>Polygon geometry</span>
                    <p>Clip to project bounds, retain largest components, and remove same-kind overlaps from smaller polygons.</p>
                  </div>
                  <Button
                    className="normalize-button"
                    disabled={activeDocument.status !== "clean" || normalizationState?.pending === true}
                    onClick={() => void runPolygonNormalization(activeDocument)}
                  >
                    {normalizationState?.pending ? "Normalizing..." : "Normalize draft"}
                  </Button>
                  {activeDocument.status !== "clean" && (
                    <small>Normalization is available after the current draft is saved.</small>
                  )}
                  {normalizationState?.groupId === activeDocument.spec.group_id && (
                    <div className={normalizationState.error ? "normalize-message error-text" : "normalize-message"} role="status">
                      <MessageWithIds text={normalizationState.message} onShow={showAnnotation} isKnown={(id) => Boolean(documentContaining(id))} />
                    </div>
                  )}
                </div>
              )}
              <div className="export-block">
                <div>
                  <span>Reviewed output</span>
                  <p>Validate this group and atomically replace its reviewed export.</p>
                </div>
                <Button
                  tone="primary"
                  className="export-button"
                  disabled={activeDocument.status !== "clean"}
                  onClick={() => void runExport(activeDocument)}
                >
                  Export reviewed
                </Button>
                {activeDocument.status !== "clean" && (
                  <small>Export is available after the current draft is saved.</small>
                )}
                {exportState?.groupId === activeDocument.spec.group_id && (
                  <div className={exportState.error ? "export-message error-text" : "export-message"} role="status">
                    {exportState.message}
                  </div>
                )}
              </div>
            </div>
          )}
        </aside>

        {activeGroupSpec && (
          <AnnotationTable
            key={activeGroupSpec.group_id}
            document={activeDocument}
            documents={documents}
            activeSpec={activeGroupSpec}
            groupSpecs={project.groups}
            groupLoads={groupLoads}
            onRetry={() => void loadReferenceGroup(activeGroupSpec)}
            selections={selections}
            open={tableOpen}
            bulkSelectMode={bulkSelectMode}
            onToggleOpen={() => setTableOpen(!tableOpen)}
            onActivate={(groupId) => {
              if (groupId === activeGroupSpec.group_id && tableOpen) {
                setTableOpen(false);
                return;
              }
              setActiveGroupId(groupId);
              setTableOpen(true);
            }}
            onToggleBulk={() => {
              const activate = !bulkSelectMode;
              cancelActiveTool();
              setBulkSelectMode(activate);
            }}
            onSelect={(ids, mode) =>
              mapEditorRef.current?.selectFeatures(activeGroupSpec.group_id, ids, mode)
            }
            onZoom={() => mapEditorRef.current?.zoomToSelected()}
            onClear={() => mapEditorRef.current?.clearSelection()}
          />
        )}
      </div>
      <nav className="mobile-panel-tabs" aria-label="Panels">
        {([["layers", "Layers"], ["inspector", "Inspector"], ["table", "Annotations"]] as const).map(([panel, label]) => (
          <button
            key={panel}
            type="button"
            aria-pressed={mobilePanel === panel}
            onClick={() => {
              const next = mobilePanel === panel ? null : panel;
              setMobilePanel(next);
              if (next === "table") setTableOpen(true);
            }}
          >
            {label}
            <span aria-hidden="true">{mobilePanel === panel ? "▾" : "▴"}</span>
          </button>
        ))}
      </nav>
      {toolHelp && <ToolHelp items={toolHelp} onClose={() => setToolHelp(null)} />}
      {profileDocument && (
        <AnnotationAssistance
          key={JSON.stringify(project.overlays.map(overlay => overlay.selected_depth))}
          project={project}
          document={profileDocument}
          overlayViewStates={overlayViewStates}
          open={assistanceOpen}
          canEdit={canEditProfile}
          onClose={() => setAssistanceOpen(false)}
          onLocate={(id) => {
            cancelActiveTool();
            setActiveGroupId(profileDocument.spec.group_id);
            mapEditorRef.current?.selectFeature(profileDocument.spec.group_id, id);
            setAssistanceOpen(false);
          }}
          onApplyType={(id, cellType, candidate) => {
            if (!canEditProfile) return;
            cancelActiveTool();
            setActiveGroupId(profileDocument.spec.group_id);
            mapEditorRef.current?.selectFeature(profileDocument.spec.group_id, id);
            if (candidate) mapEditorRef.current?.toggleSelectedCandidate(cellType);
            else mapEditorRef.current?.classifySelected(cellType);
          }}
        />
      )}
      {cellGenesOpen && transcriptOverlay?.transcript_enrichment_url && selection?.feature.geometry && (
        <CellGenesModal
          overlay={transcriptOverlay}
          target={selection}
          csrfToken={project.csrf_token}
          onClose={() => setCellGenesOpen(false)}
        />
      )}
      {enrichmentOpen && transcriptOverlay?.transcript_enrichment_url && selection?.feature.geometry && (
        <TranscriptEnrichmentModal
          key={transcriptOverlay.transcript_enrichment_url}
          overlay={transcriptOverlay}
          target={selection}
          documents={documents}
          referencesPending={documents.length !== project.groups.length}
          referenceLoadError={Object.values(groupLoads).find((state) => state.status === "error")?.error ?? null}
          onRetryReferences={() => {
            for (const spec of project.groups) void loadReferenceGroup(spec);
          }}
          csrfToken={project.csrf_token}
          onClose={() => setEnrichmentOpen(false)}
        />
      )}
    </main>
  );
}

function CellViewControls({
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
  const [results, setResults] = useState<OverlayCategory[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);

  useEffect(() => {
    const value = query.trim();
    if (colorBy !== "gene_density" || !overlay?.category_search_url || !value || value === selectedGene?.name) {
      setResults([]);
      setSearching(false);
      setSearchError(null);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setSearching(true);
      searchOverlayCategories(overlay.category_search_url!, value, controller.signal)
        .then((response) => {
          setResults(response.categories);
          setSearching(false);
        })
        .catch((error) => {
          if (!controller.signal.aborted) {
            setResults([]);
            setSearching(false);
            setSearchError(messageFrom(error));
          }
        });
    }, 180);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [colorBy, overlay?.category_search_url, query, selectedGene?.name]);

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
              onChange={(event) => {
                setQuery(event.target.value);
                setSearchError(null);
              }}
            />
          </label>
          <div className="cell-view-gene-status" role="status">
            {searching ? "Searching..." : searchError}
          </div>
          {results.length > 0 && (
            <div className="cell-view-gene-results" aria-label="Cell view gene results">
              {results.map((gene) => (
                <button key={gene.name} type="button" onClick={() => {
                  onGene(gene);
                  setQuery(gene.name);
                  setResults([]);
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

interface EnrichmentAnnotationOption {
  key: string;
  label: string;
  kind: string;
  region: AnnotationRegion;
}

function enrichmentAnnotationOptions(documents: GroupDocument[]): EnrichmentAnnotationOption[] {
  return documents.flatMap((document) => document.payload.geojson.features.flatMap((feature, index) => {
    if (!feature.geometry || !["Polygon", "MultiPolygon"].includes(feature.geometry.type)) return [];
    const properties = feature.properties ?? {};
    const rawId = feature.id ?? properties.instance_id;
    const id = rawId === null || rawId === undefined
      ? `row-${index + 1}`
      : String(rawId);
    const kind = String(properties.annotation_kind ?? document.spec.label);
    const key = `${document.spec.group_id}\0${id}`;
    return [{
      key,
      label: `${kind} · ${id}`,
      kind,
      region: {
        annotation_id: `${document.spec.group_id}:${id}`,
        geometry: structuredClone(feature.geometry)
      }
    }];
  }));
}

function formatProbability(value: number): string {
  return value < 0.0001 ? value.toExponential(2) : value.toFixed(4);
}

function TranscriptEnrichmentModal({
  overlay,
  target,
  documents,
  referencesPending,
  referenceLoadError,
  onRetryReferences,
  csrfToken,
  onClose
}: {
  overlay: OverlayLayerSpec;
  target: SelectedAnnotation;
  documents: GroupDocument[];
  referencesPending: boolean;
  referenceLoadError: string | null;
  onRetryReferences: () => void;
  csrfToken: string;
  onClose: () => void;
}) {
  const [referenceMode, setReferenceMode] = useState<TranscriptEnrichmentReferenceMode>("annotated_cells");
  const [allDepths, setAllDepths] = useState(false);
  const [referenceKey, setReferenceKey] = useState("");
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<TranscriptEnrichmentResponse | null>(null);
  const titleId = useId();
  const dialogRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const previousFocusRef = useRef<HTMLElement | null>(document.activeElement as HTMLElement | null);
  const onCloseRef = useRef(onClose);
  const requestRef = useRef<AbortController | null>(null);
  onCloseRef.current = onClose;
  const options = enrichmentAnnotationOptions(documents);
  const targetKey = `${target.groupId}\0${target.id}`;
  const comparisonOptions = options.filter((option) => option.key !== targetKey);
  const cellReferences = comparisonOptions.filter((option) => option.kind === "Cell");

  useEffect(() => {
    closeRef.current?.focus();
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopImmediatePropagation();
        onCloseRef.current();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = [...(dialogRef.current?.querySelectorAll<HTMLElement>(
        'button:not([disabled]), select:not([disabled]), [href], [tabindex]:not([tabindex="-1"])'
      ) ?? [])];
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable.at(-1)!;
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    window.addEventListener("keydown", handleKeyDown, true);
    return () => {
      window.removeEventListener("keydown", handleKeyDown, true);
      requestRef.current?.abort();
      previousFocusRef.current?.focus();
    };
  }, []);

  async function runAnalysis(): Promise<void> {
    if (referencesPending && referenceMode !== "field") return;
    const url = allDepths ? depthUrl(overlay.transcript_enrichment_url ?? undefined, null) : overlay.transcript_enrichment_url;
    const geometry = target.feature.geometry;
    if (!url || !geometry || !["Polygon", "MultiPolygon"].includes(geometry.type)) return;
    let references: AnnotationRegion[] = [];
    if (referenceMode === "annotated_cells") references = cellReferences.map((option) => option.region);
    if (referenceMode === "annotation") {
      const selected = comparisonOptions.find((option) => option.key === referenceKey);
      if (!selected) {
        setError("Choose a reference annotation.");
        return;
      }
      references = [selected.region];
    }
    if (referenceMode === "annotated_cells" && references.length === 0) {
      setError("No other annotated cells are available as a reference.");
      return;
    }
    setPending(true);
    setError(null);
    setResult(null);
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    try {
      const response = await calculateTranscriptEnrichment(
        url,
        { annotation_id: `${target.groupId}:${target.id}`, geometry: structuredClone(geometry) as Geometry },
        referenceMode,
        references,
        csrfToken,
        controller.signal
      );
      if (requestRef.current === controller) setResult(response);
    } catch (analysisError) {
      if (!(analysisError instanceof DOMException && analysisError.name === "AbortError")) {
        setError(messageFrom(analysisError));
      }
    } finally {
      if (requestRef.current === controller) {
        requestRef.current = null;
        setPending(false);
      }
    }
  }

  return (
    <div className="overlay-modal-backdrop" onMouseDown={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <section
        ref={dialogRef}
        className="overlay-modal enrichment-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
      >
        <header className="overlay-modal-header">
          <div>
            <h2 id={titleId}>Transcript enrichment</h2>
            <small>{target.properties.annotation_kind ?? "Annotation"} · {target.id}</small>
          </div>
          <button ref={closeRef} type="button" className="overlay-modal-close" aria-label="Close transcript enrichment" onClick={onClose}>
            <svg viewBox="0 0 20 20" aria-hidden="true"><path d="m4 4 12 12M16 4 4 16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>
          </button>
        </header>
        <div className="overlay-modal-body enrichment-modal-body">
          <section className="enrichment-controls">
            {overlay.selected_depth && <label className="depth-scope">Depth <select aria-label="Enrichment depth" disabled={pending} value={allDepths ? "all" : "view"} onChange={event => { setAllDepths(event.target.value === "all"); setResult(null); setError(null); }}><option value="view">{depthLabel(overlay.selected_depth)} · view</option><option value="all">All depths</option></select></label>}
            <label>
              <span>Transcript source</span>
              <strong>{overlay.label}</strong>
            </label>
            <label>
              <span>Reference</span>
              <select
                className="pt-input"
                value={referenceMode}
                disabled={pending}
                aria-label="Transcript enrichment reference"
                onChange={(event) => {
                  setReferenceMode(event.target.value as TranscriptEnrichmentReferenceMode);
                  setError(null);
                  setResult(null);
                }}
              >
                <option value="annotated_cells">All other annotated cells</option>
                <option value="field">Whole remaining field</option>
                <option value="annotation">Another annotation</option>
              </select>
            </label>
            {referenceMode === "annotation" && (
              <label>
                <span>Reference annotation</span>
                <select
                  className="pt-input"
                  value={referenceKey}
                  disabled={pending}
                  aria-label="Reference annotation"
                  onChange={(event) => {
                    setReferenceKey(event.target.value);
                    setError(null);
                    setResult(null);
                  }}
                >
                  <option value="">Choose annotation</option>
                  {comparisonOptions.map((option) => <option key={option.key} value={option.key}>{option.label}</option>)}
                </select>
              </label>
            )}
            {referencesPending && (
              referenceLoadError ? (
                <div className="operation-error" role="alert">
                  <span>{referenceLoadError}</span>
                  <Button onClick={onRetryReferences}>Retry loading references</Button>
                </div>
              ) : <small role="status">Loading reference groups…</small>
            )}
            {referenceMode === "annotated_cells" && !referencesPending && <small>{cellReferences.length} other cell boundaries will be pooled.</small>}
            {referenceMode === "field" && <small>Every molecule outside the target boundary will be pooled.</small>}
            <Button tone="primary" disabled={pending || (referencesPending && referenceMode !== "field")} onClick={() => void runAnalysis()}>
              {pending ? "Calculating..." : "Calculate enrichment"}
            </Button>
            {error && <p className="operation-error" role="alert">{error}</p>}
          </section>
          {result && (
            <section className="enrichment-results" aria-label="Transcript enrichment results">
              <div className="enrichment-summary">
                <strong>{result.target_total.toLocaleString()} target molecules</strong>
                <span>
                  {result.reference_total.toLocaleString()} reference molecules · showing {result.features.length.toLocaleString()} of {result.tested_feature_count.toLocaleString()} features
                </span>
              </div>
              <Notice tone="warning">{result.warning}</Notice>
              <div className="enrichment-table-scroll">
                <table>
                  <thead><tr><th>Feature</th><th>Target</th><th>Reference</th><th>log2 enrichment</th><th>FDR</th></tr></thead>
                  <tbody>
                    {result.features.map((feature) => (
                      <tr key={feature.feature}>
                        <td><strong>{feature.feature}</strong></td>
                        <td>{feature.target_count.toLocaleString()} <small>({(feature.target_fraction * 100).toFixed(2)}%)</small></td>
                        <td>{feature.reference_count.toLocaleString()} <small>({(feature.reference_fraction * 100).toFixed(2)}%)</small></td>
                        <td className={feature.log2_enrichment >= 0 ? "enriched" : "depleted"}>{feature.log2_enrichment.toFixed(2)}</td>
                        <td title={`p = ${formatProbability(feature.p_value)}`}>{formatProbability(feature.adjusted_p_value)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </div>
      </section>
    </div>
  );
}

function ToolIcon({ name }: { name: "select" | "bulk" | "cell" | "nucleus" | "empty" | "region" | "fill" | "focus" | "include" | "expand" | "lasso" | "pulse" | "trim" | "union" | "subtract" | "split" | "undo" | "redo" | "vertex" | "delete" | "grow-to" | "add" | "cut" | "intersect" | "apply" | "genes" | "help" | "next" }) {
  if (name === "cell" || name === "nucleus") {
    return (
      <svg className="tool-icon" viewBox="0 0 20 20" aria-hidden="true">
        {name === "cell"
          ? <path d="M3 5.5 7 2l6 1 4 5-2 7-6 3-6-4Z" fill="none" stroke="currentColor" strokeWidth="1.7" />
          : <ellipse cx="10" cy="10" rx="6" ry="5" fill="none" stroke="currentColor" strokeWidth="1.7" strokeDasharray="3 2" />}
      </svg>
    );
  }
  const paths = {
    select: "M4 2.5 15.5 11 10 12l-2.5 5.5Z",
    bulk: "M3.5 3.5h8v8h-8Zm5 5h8v8h-8Z",
    empty: "M4 5.5 8 2l6 1 3 5-2 7-6 3-6-4Zm3 2 6 6m0-6-6 6",
    region: "M3 4h14v12H3Zm1 7 6-6m-3 10 8-8m-4 8 5-5",
    fill: "M4 15h12M6 12l4-9 4 9Zm2-3h4",
    focus: "M3 6V3h3m8 0h3v3m0 8v3h-3M6 17H3v-3m3-4h8",
    include: "M3 6h8v8H3Zm7 2h7v7h-7Zm3.5 1.5v4m-2-2h4",
    expand: "M7 7 3 3m0 0v4m0-4h4m6 4 4-4m0 0v4m0-4h-4M7 13l-4 4m0 0v-4m0 4h4m6-4 4 4m0 0v-4m0 4h-4",
    lasso: "M15.5 13.5c2-1.5 2-5-1-7-3.5-2.5-9-1-10.5 2-1.5 3 2 5.5 6 5.5 3 0 5-1 5.5-2.5M15.5 13.5c-1 1-3 .5-3.5-.5-.5-1 1-2 2.5-1.5 1 .3 1.5 1.2 1 2Z",
    pulse: "M2 10h3l2-5 3 10 3-8 2 3h3",
    trim: "M3 4h11v11H3Zm7 6h7v7h-7Zm-5 7L17 5",
    union: "M3 5h9v9H3Zm5 1h9v9H8Z",
    subtract: "M3 5h10v10H3Zm5 3h9v9H8Z",
    split: "M5 3c5 1 5 13 10 14M3 10h14",
    undo: "M8 5 3.5 9 8 13M4 9h7c3 0 5 1.5 5 5",
    redo: "M12 5 16.5 9 12 13M16 9H9c-3 0-5 1.5-5 5",
    vertex: "M2 15 8 6l9 3M6.5 4h3v3h-3Zm6 7 4 4m0-4-4 4",
    delete: "M4 5.5h12M8 5.5V3.5h4v2m-6.5 0 1 11h7l1-11M8.5 8.5v5m3-5v5",
    "grow-to": "M2.5 10h9m-3-3 3 3-3 3M14 3.5h3.5v13H14",
    add: "M3.5 3.5h13v13h-13Zm6.5 3v7m-3.5-3.5h7",
    cut: "M3.5 3.5h13v13h-13Zm3 6.5h7",
    intersect: "M8 4a6 6 0 1 0 0 12A6 6 0 1 0 8 4Zm4 0a6 6 0 1 0 0 12a6 6 0 1 0 0-12Z",
    apply: "M4 10.5 8 14.5 16 5.5",
    genes: "M3 16.5h14M5 14V9m3.5 5V4m3.5 10V7m3.5 7v-3",
    next: "M3 10h12m-4.5-4.5L15 10l-4.5 4.5M17 4v12",
    help: "M10 2.5a7.5 7.5 0 1 0 0 15a7.5 7.5 0 1 0 0-15ZM7.7 7.8a2.4 2.4 0 1 1 3.3 2.2c-.7.3-1 .8-1 1.5v.5M10 14.2v.3"
  } as const;
  return (
    <svg className="tool-icon" viewBox="0 0 20 20" aria-hidden="true">
      <path d={paths[name]} fill={name === "select" ? "currentColor" : "none"} stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/** Messages name annotations by ID; each ID of an existing annotation becomes a button that shows it. */
function MessageWithIds({ text, onShow, isKnown }: {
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

/**
 * Regions linked through ?regions=x0,y0,x1,y1:label;x0,y0,x1,y1:label in field pixels.
 * The label is optional; malformed entries are skipped.
 */
function parseReviewRegions(value: string | null): Array<{ extent: [number, number, number, number]; label: string }> {
  return (value ?? "").split(";").flatMap((item) => {
    const [box, ...label] = item.split(":");
    const numbers = box.split(",").map((part) => Number(part.trim()));
    if (numbers.length !== 4 || numbers.some((number) => !Number.isFinite(number))) return [];
    const [x0, y0, x1, y1] = numbers;
    return [{
      extent: [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)],
      label: label.join(":").trim()
    }];
  });
}

/** Cells and type regions that have neither a primary type nor candidate types. */
function untypedCellIds(document: GroupDocument): string[] {
  return document.payload.geojson.features.flatMap((feature) => {
    const properties = feature.properties ?? {};
    if (
      !["Cell", "Type region"].includes(String(properties.annotation_kind)) ||
      properties.cell_type ||
      (Array.isArray(properties.cell_type_candidates) && properties.cell_type_candidates.length > 0)
    ) return [];
    const identifier = properties.instance_id ?? feature.id;
    return identifier === null || identifier === undefined ? [] : [String(identifier)];
  });
}

interface ToolHelpItem {
  icon: string;
  name: string;
  description: string;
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

function ToolHelp({ items, onClose }: { items: ToolHelpItem[]; onClose: () => void }) {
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
                  <strong>{item.name}</strong>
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

function EyeIcon({ visible }: { visible: boolean }) {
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

function ProfileInspector({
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
  const incompleteCells = document.payload.geojson.features.filter((feature) => {
    const item = feature.properties ?? {};
    return ["Cell", "Type region"].includes(String(item.annotation_kind)) &&
      !item.cell_type &&
      (!Array.isArray(item.cell_type_candidates) || item.cell_type_candidates.length === 0);
  });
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
                  <span><strong>{choice}</strong><small>{shortcut ?? choiceNumber}</small></span>
                  {primary && <b aria-label="Primary cell type">Primary</b>}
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
              {incompleteCells.length ? `${incompleteCells.length} annotations need a type` : "All typed annotations complete"}
              {incompleteCells.length > 0 && <button type="button" className="next-incomplete" onClick={onNextUntyped}>Next untyped</button>}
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
    </div>
  );
}

function BulkInspector({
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

function BulkFieldControl({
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

function AnnotationTable({
  document,
  documents,
  activeSpec,
  groupSpecs,
  groupLoads,
  onRetry,
  selections,
  open,
  bulkSelectMode,
  onToggleOpen,
  onActivate,
  onToggleBulk,
  onSelect,
  onZoom,
  onClear
}: {
  document: GroupDocument | null;
  documents: GroupDocument[];
  activeSpec: VectorGroupSpec;
  groupSpecs: VectorGroupSpec[];
  groupLoads: Record<string, GroupLoadState>;
  onRetry: () => void;
  selections: SelectedAnnotation[];
  open: boolean;
  bulkSelectMode: boolean;
  onToggleOpen: () => void;
  onActivate: (groupId: string) => void;
  onToggleBulk: () => void;
  onSelect: (ids: string[], mode: "replace" | "add" | "toggle") => void;
  onZoom: () => void;
  onClear: () => void;
}) {
  const [query, setQuery] = useState("");
  const [kindFilter, setKindFilter] = useState("");
  const [cellTypeFilter, setCellTypeFilter] = useState("");
  const tabHeader = (
    <header className="annotation-table-tabs">
      <div className="annotation-table-tablist" role="tablist" aria-label="Vector groups">
        {groupSpecs.map((spec) => {
          const item = documents.find((candidate) => candidate.spec.group_id === spec.group_id);
          const active = spec.group_id === activeSpec.group_id;
          const loadState = groupLoads[spec.group_id];
          const selectedCount = selections.filter(
            (selection) => selection.groupId === spec.group_id
          ).length;
          return (
            <button
              id={`annotation-table-tab-${spec.group_id}`}
              type="button"
              role="tab"
              aria-selected={active}
              aria-controls={active && open ? "annotation-table-content" : undefined}
              className={active ? "active" : ""}
              onClick={() => onActivate(spec.group_id)}
              key={spec.group_id}
            >
              <span>{spec.label}</span>
              <small>{selectedCount > 0 ? `${selectedCount} selected · ` : ""}{item
                ? item.payload.geojson.features.length
                : loadState?.status === "loading" ? "Loading…"
                  : loadState?.status === "error" ? "Load failed" : "Not loaded"}</small>
            </button>
          );
        })}
      </div>
      <button
        type="button"
        className="annotation-table-toggle"
        aria-label={open ? "Collapse annotation tables" : "Expand annotation tables"}
        title={open ? "Collapse annotation tables" : "Expand annotation tables"}
        aria-expanded={open}
        aria-controls="annotation-table-content"
        onClick={onToggleOpen}
      >
        <svg viewBox="0 0 12 12" aria-hidden="true">
          <path d={open ? "m2 4 4 4 4-4" : "m2 8 4-4 4 4"} />
        </svg>
      </button>
    </header>
  );
  if (!open || !document) {
    const loadState = groupLoads[activeSpec.group_id];
    return (
      <section className="annotation-table-panel" aria-label="Annotation tables">
        {tabHeader}
        {open && (
          <div
            id="annotation-table-content"
            className="annotation-table-content"
            role="tabpanel"
            aria-labelledby={`annotation-table-tab-${activeSpec.group_id}`}
            aria-busy={loadState?.status !== "error"}
          >
            {loadState?.status === "error" ? (
              <div className="operation-error" role="alert">
                <span>{loadState.error}</span>
                <Button onClick={onRetry}>Retry loading {activeSpec.label}</Button>
              </div>
            ) : <Loading label={`Loading ${activeSpec.label}`} />}
          </div>
        )}
      </section>
    );
  }
  const selectedIds = new Set(
    selections
      .filter((selection) => selection.groupId === document.spec.group_id)
      .map((selection) => selection.id)
      .filter(Boolean)
  );
  const rawRows = document.payload.geojson.features.map((feature, index) => {
    const properties = (feature.properties ?? {}) as Record<string, AnnotationValue>;
    const rawId = feature.id ?? properties.instance_id;
    return {
      rawId: rawId === null || rawId === undefined ? null : String(rawId),
      displayId: rawId === null || rawId === undefined ? `Row ${index + 1}` : String(rawId),
      geometryType: feature.geometry?.type ?? "Unknown",
      properties,
      index
    };
  });
  const idCounts = new Map<string, number>();
  for (const row of rawRows) {
    if (row.rawId !== null) idCounts.set(row.rawId, (idCounts.get(row.rawId) ?? 0) + 1);
  }
  const rows = rawRows.map((row) => ({
    ...row,
    id:
      row.rawId !== null && idCounts.get(row.rawId) === 1
        ? row.rawId
        : `__bruegel_row__:${document.spec.group_id}:${row.index}`
  }));
  const normalizedQuery = query.trim().toLowerCase();
  const matchingRows = rows.filter((row) => {
    const kind = String(row.properties.annotation_kind ?? "");
    const cellType = String(row.properties.cell_type ?? "");
    return (
      (!normalizedQuery ||
        [row.displayId, row.geometryType, ...Object.values(row.properties).map(String)]
          .join(" ")
          .toLowerCase()
          .includes(normalizedQuery)) &&
      (!kindFilter || kind === kindFilter) &&
      (!cellTypeFilter || cellType === cellTypeFilter)
    );
  });
  const matchingIds = new Set(matchingRows.map((row) => row.id));
  const visibleRows = rows
    .filter((row) => matchingIds.has(row.id) || selectedIds.has(row.id))
    .sort((left, right) => {
      const selectedOrder = Number(selectedIds.has(right.id)) - Number(selectedIds.has(left.id));
      return selectedOrder || left.index - right.index;
    });
  const kindChoices = document.spec.fields.find(
    (field) => field.name === "annotation_kind"
  )?.choices;
  const cellTypeOptions = document.spec.fields.find(
    (field) => field.name === "cell_type"
  )?.choices;

  return (
    <section className="annotation-table-panel" aria-label="Annotation tables">
      {tabHeader}
      {open && (
        <div
          id="annotation-table-content"
          className="annotation-table-content"
          role="tabpanel"
          aria-labelledby={`annotation-table-tab-${document.spec.group_id}`}
        >
          <div className="annotation-table-tools">
            <input
              className="pt-input"
              type="search"
              value={query}
              placeholder="Filter ID or fields"
              aria-label="Filter annotations"
              onChange={(event) => setQuery(event.target.value)}
            />
            {kindChoices && (
              <select
                className="pt-input"
                value={kindFilter}
                aria-label="Filter annotation kind"
                onChange={(event) => setKindFilter(event.target.value)}
              >
                <option value="">All annotation kinds</option>
                {kindChoices.map((choice) => <option key={String(choice)}>{String(choice)}</option>)}
              </select>
            )}
            {cellTypeOptions && (
              <select
                className="pt-input"
                value={cellTypeFilter}
                aria-label="Filter cell type"
                onChange={(event) => setCellTypeFilter(event.target.value)}
              >
                <option value="">All cell types</option>
                {cellTypeOptions.map((choice) => <option key={String(choice)}>{String(choice)}</option>)}
              </select>
            )}
            <Button active={bulkSelectMode} aria-pressed={bulkSelectMode} onClick={onToggleBulk}>
              Multiple select
            </Button>
            <Button
              disabled={matchingRows.length === 0}
              onClick={() => onSelect(matchingRows.map((row) => row.id).filter(Boolean), "replace")}
            >
              Select matches ({matchingRows.length})
            </Button>
            <Button disabled={selectedIds.size === 0} title="Zoom the map to the selection (L)" onClick={onZoom}>
              Zoom to selection
            </Button>
            <Button disabled={selectedIds.size === 0} onClick={onClear}>Clear selection</Button>
          </div>
          <div className="annotation-table-scroll">
            <table>
              <thead>
                <tr>
                  <th aria-label="Selected" />
                  <th>Instance</th>
                  <th>Geometry</th>
                  {document.spec.fields.map((field) => (
                    <th key={field.name}>{field.label ?? field.name.replaceAll("_", " ")}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {visibleRows.map((row) => {
                  const selected = selectedIds.has(row.id);
                  return (
                    <tr
                      key={row.id || row.displayId}
                      className={selected ? "selected" : ""}
                      aria-selected={selected}
                      onClick={(event) => {
                        if (!row.id) return;
                        const toggle = bulkSelectMode || event.shiftKey;
                        onSelect([row.id], toggle ? "toggle" : "replace");
                        // Building a multi-selection should not move the map on every row.
                        if (!toggle) onZoom();
                      }}
                    >
                      <td>
                        <input
                          type="checkbox"
                          checked={selected}
                          disabled={!row.id}
                          aria-label={`Select ${row.displayId}`}
                          onClick={(event) => event.stopPropagation()}
                          onChange={() => row.id && onSelect([row.id], "toggle")}
                        />
                      </td>
                      <td><code title={row.displayId}>{row.displayId}</code></td>
                      <td>{row.geometryType}</td>
                      {document.spec.fields.map((field) => (
                        <td key={field.name}>{String(row.properties[field.name] ?? "-")}</td>
                      ))}
                    </tr>
                  );
                })}
                {visibleRows.length === 0 && (
                  <tr><td className="annotation-table-empty" colSpan={document.spec.fields.length + 3}>No matching annotations</td></tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}

function OverlayControl({
  depthControl,
  overlay,
  setting,
  viewState,
  annotationColorSpec,
  csrfToken,
  pulsingGroupIds,
  onLayerChange,
  onViewStateChange,
  onPulse
}: {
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
  const [results, setResults] = useState<OverlayCategory[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [activeGroupId, setActiveGroupId] = useState<string | null>(null);
  const [profileLibrary, setProfileLibrary] = useState<Awaited<ReturnType<typeof getColorProfiles>> | null>(null);
  const [selectedProfileName, setSelectedProfileName] = useState("");
  const [newProfileName, setNewProfileName] = useState("");
  const [profilePending, setProfilePending] = useState(false);
  const [profileMessage, setProfileMessage] = useState<string | null>(null);
  const [configureOpen, setConfigureOpen] = useState(false);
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

  useEffect(() => {
    if (!supportsCategories) return;
    let active = true;
    getColorProfiles()
      .then((library) => {
        if (!active) return;
        setProfileLibrary(library);
        setSelectedProfileName((current) => current || library.profiles[0]?.name || "");
      })
      .catch((error) => {
        if (active) setProfileMessage(messageFrom(error));
      });
    return () => {
      active = false;
    };
  }, [supportsCategories]);

  useEffect(() => {
    if (!configureOpen) return;
    const previousFocus = document.activeElement as HTMLElement | null;
    const focusTimer = window.setTimeout(() => configureCloseRef.current?.focus(), 0);
    function handleModalKey(event: KeyboardEvent): void {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopImmediatePropagation();
        setConfigureOpen(false);
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = [...(configureModalRef.current?.querySelectorAll<HTMLElement>(
        'button:not([disabled]), input:not([disabled]), select:not([disabled]), [href], [tabindex]:not([tabindex="-1"])'
      ) ?? [])];
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (!configureModalRef.current?.contains(document.activeElement)) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
        return;
      }
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    window.addEventListener("keydown", handleModalKey, true);
    return () => {
      window.clearTimeout(focusTimer);
      window.removeEventListener("keydown", handleModalKey, true);
      (configureButtonRef.current ?? previousFocus)?.focus();
    };
  }, [configureOpen]);

  useEffect(() => {
    const normalizedQuery = query.trim();
    if (!overlay.available || !overlay.category_search_url || normalizedQuery === "") {
      setResults([]);
      setSearching(false);
      setSearchError(null);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setSearching(true);
      setSearchError(null);
      searchOverlayCategories(overlay.category_search_url!, normalizedQuery, controller.signal)
        .then((response) => {
          setResults(
            response.categories.filter(
              (category) => !selectedGenes.some((item) => item.name === category.name)
            )
          );
          setSearching(false);
        })
        .catch((error) => {
          if (controller.signal.aborted) return;
          setResults([]);
          setSearching(false);
          setSearchError(messageFrom(error));
        });
    }, 200);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [overlay.available, overlay.category_search_url, query, groups]);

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
    setResults([]);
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

  async function saveColorProfile(): Promise<void> {
    const name = newProfileName.trim();
    if (!profileLibrary || !/^[A-Za-z0-9][A-Za-z0-9 _.-]{0,79}$/.test(name)) {
      setProfileMessage("Use a profile name containing letters, numbers, spaces, dots, underscores, or hyphens.");
      return;
    }
    if (groups.some((group) => !group.name.trim())) {
      setProfileMessage("Name each color before saving the profile.");
      return;
    }
    if (
      profileLibrary.profiles.some((profile) => profile.name === name) &&
      !window.confirm(`Replace the shared color profile “${name}”?`)
    ) return;
    setProfilePending(true);
    setProfileMessage(null);
    try {
      const saved = await putColorProfile(
        name,
        groups.map((group) => ({
          name: group.name.trim(),
          color: group.color,
          size: group.size,
          enabled: group.enabled,
          genes: group.genes.map((gene) => ({
            name: gene.name,
            enabled: gene.enabled,
            size: gene.size
          }))
        })),
        profileLibrary.revision,
        csrfToken
      );
      setProfileLibrary(saved);
      setSelectedProfileName(name);
      setProfileMessage(`Saved “${name}” for all Bruegel projects.`);
    } catch (error) {
      if (error instanceof ApiError && error.status === 412) {
        getColorProfiles().then(setProfileLibrary).catch(() => undefined);
      }
      setProfileMessage(messageFrom(error));
    } finally {
      setProfilePending(false);
    }
  }

  async function loadColorProfile(profile: SavedColorProfile): Promise<void> {
    if (!overlay.category_search_url) return;
    const startingGroups = JSON.stringify(groupsRef.current);
    setProfilePending(true);
    setProfileMessage(null);
    try {
      const categories = await Promise.all(
        profile.groups.flatMap((group) => group.genes).map(async (gene) => {
          const response = await searchOverlayCategories(
            overlay.category_search_url!,
            gene.name,
            new AbortController().signal
          );
          return response.categories.find((category) => category.name === gene.name) ?? null;
        })
      );
      let categoryIndex = 0;
      let missing = 0;
      const loadedGroups = profile.groups.map((group) => ({
        id: crypto.randomUUID(),
        name: group.name,
        color: group.color,
        size: group.size,
        enabled: group.enabled,
        genes: group.genes.flatMap((gene) => {
          const category = categories[categoryIndex++];
          if (!category) {
            missing += 1;
            return [];
          }
          return [{ ...category, enabled: gene.enabled, size: gene.size ?? group.size }];
        })
      }));
      if (JSON.stringify(groupsRef.current) !== startingGroups) {
        setProfileMessage("Transcript colors changed while the profile was loading. Load it again to replace them.");
        return;
      }
      onViewStateChange({ groups: loadedGroups });
      setActiveGroupId(loadedGroups[0]?.id ?? null);
      onLayerChange({
        visible: loadedGroups.some(
          (group) => group.enabled && group.genes.some((gene) => gene.enabled)
        )
      });
      setProfileMessage(`Loaded “${profile.name}”${missing ? `; ${missing} unavailable genes omitted` : ""}.`);
    } catch (error) {
      setProfileMessage(messageFrom(error));
    } finally {
      setProfilePending(false);
    }
  }

  async function removeColorProfile(profile: SavedColorProfile): Promise<void> {
    if (!profileLibrary || !window.confirm(`Delete the shared color profile “${profile.name}”?`)) return;
    setProfilePending(true);
    setProfileMessage(null);
    try {
      const saved = await deleteColorProfile(profile.name, profileLibrary.revision, csrfToken);
      setProfileLibrary(saved);
      setSelectedProfileName(saved.profiles[0]?.name ?? "");
      setProfileMessage(`Deleted “${profile.name}”.`);
    } catch (error) {
      if (error instanceof ApiError && error.status === 412) {
        getColorProfiles().then(setProfileLibrary).catch(() => undefined);
      }
      setProfileMessage(messageFrom(error));
    } finally {
      setProfilePending(false);
    }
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
          <div className="overlay-group-heading">
            <span>{groups.length} colours · {selectedGenes.length} genes · saved in this browser</span>
            <button
              ref={configureButtonRef}
              type="button"
              className="overlay-configure-button"
              onClick={() => setConfigureOpen(true)}
            >Configure</button>
          </div>
          {groups.length > 0 ? (
            <div className="transcript-color-groups transcript-summary-groups">
              {groups.map((group) => (
                <div
                  className={`transcript-color-group ${group.enabled ? "" : "disabled"}`}
                  key={group.id}
                >
                  <div className="transcript-color-group-header">
                    <i className="transcript-color-preview" style={{ backgroundColor: group.color }} />
                    <strong className="transcript-summary-name">{group.name}</strong>
                    <small>{group.genes.length} {group.genes.length === 1 ? "gene" : "genes"}</small>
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
                </div>
              ))}
            </div>
          ) : (
            <p className="expression-prompt">Configure colours and genes to render transcripts.</p>
          )}
          {configureOpen && (
            <div
              className="overlay-modal-backdrop"
              onMouseDown={(event) => {
                if (event.target === event.currentTarget) setConfigureOpen(false);
              }}
            >
              <section
                ref={configureModalRef}
                className="overlay-modal"
                role="dialog"
                aria-modal="true"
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
                  <div className="overlay-profile-library">
                    <div><strong>Color profiles</strong><small>Shared across projects</small></div>
                    <select
                      className="pt-input"
                      value={selectedProfileName}
                      disabled={profilePending || !profileLibrary?.profiles.length}
                      aria-label="Saved color profile"
                      onChange={(event) => setSelectedProfileName(event.target.value)}
                    >
                      {!profileLibrary?.profiles.length && <option value="">No saved profiles</option>}
                      {profileLibrary?.profiles.map((profile) => (
                        <option value={profile.name} key={profile.name}>{profile.name}</option>
                      ))}
                    </select>
                    <div>
                      <button
                        type="button"
                        disabled={profilePending || !selectedProfileName}
                        onClick={() => {
                          const profile = profileLibrary?.profiles.find((item) => item.name === selectedProfileName);
                          if (profile) void loadColorProfile(profile);
                        }}
                      >Load</button>
                      <button
                        type="button"
                        disabled={profilePending || !selectedProfileName}
                        onClick={() => {
                          const profile = profileLibrary?.profiles.find((item) => item.name === selectedProfileName);
                          if (profile) void removeColorProfile(profile);
                        }}
                      >Delete</button>
                    </div>
                    <input
                      className="pt-input"
                      value={newProfileName}
                      maxLength={80}
                      placeholder="New profile name"
                      aria-label="New color profile name"
                      onChange={(event) => setNewProfileName(event.target.value)}
                    />
                    <button
                      type="button"
                      disabled={profilePending || groups.length === 0}
                      onClick={() => void saveColorProfile()}
                    >{profilePending ? "Working..." : "Save current"}</button>
                    {profileMessage && <small role="status">{profileMessage}</small>}
                  </div>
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
                    {searching ? "Searching..." : searchError}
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
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function ExpressionControl({
  expression,
  setting,
  viewState,
  onLayerChange,
  onViewStateChange
}: {
  expression: ExpressionLayerSpec;
  setting?: { visible: boolean; opacity: number };
  viewState?: ExpressionViewState;
  onLayerChange: (change: Partial<{ visible: boolean; opacity: number }>) => void;
  onViewStateChange: (change: Partial<ExpressionViewState>) => void;
}) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<ExpressionFeature[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const selected = viewState?.feature ?? null;

  useEffect(() => {
    const normalizedQuery = query.trim();
    if (!expression.available || normalizedQuery === "") {
      setResults([]);
      setSearching(false);
      setSearchError(null);
      return;
    }

    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      setSearching(true);
      setSearchError(null);
      searchExpressionFeatures(expression.search_url, normalizedQuery, controller.signal)
        .then((response) => {
          setResults(response.features);
          setSearching(false);
        })
        .catch((error) => {
          if (controller.signal.aborted) return;
          setResults([]);
          setSearching(false);
          setSearchError(messageFrom(error));
        });
    }, 200);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [expression.available, expression.search_url, query]);

  function selectFeature(feature: ExpressionFeature): void {
    onLayerChange({ visible: true });
    onViewStateChange({
      feature,
      vmin: String(feature.default_vmin),
      vmax: String(feature.default_vmax)
    });
    setResults([]);
  }

  function resetRange(): void {
    if (!selected) return;
    onViewStateChange({
      vmin: String(selected.default_vmin),
      vmax: String(selected.default_vmax)
    });
  }

  return (
    <div className="expression-control">
      <LayerControl
        label={expression.label}
        detail={
          expression.available && expression.normalization
            ? `log1p ${expression.normalization.layer}, target ${expression.normalization.target_sum.toLocaleString()}`
            : "Unavailable"
        }
        color="#ad5f74"
        disabled={!expression.available}
        setting={setting}
        onChange={onLayerChange}
      />
      {expression.available && (
        <div className="expression-body">
          {expression.diagnostics.map((diagnostic) => (
            <p className="expression-diagnostic" key={diagnostic}>{diagnostic}</p>
          ))}
          <label className="expression-search">
            <span>Find gene by stable ID or symbol</span>
            <input
              className="pt-input"
              type="search"
              value={query}
              autoComplete="off"
              placeholder="Search genes"
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
          <div className="expression-search-status" role="status">
            {searching ? "Searching..." : searchError}
          </div>
          {results.length > 0 && (
            <div className="expression-results" aria-label={`${expression.label} gene search results`}>
              {results.map((feature) => (
                <button
                  type="button"
                  key={feature.feature_index}
                  onClick={() => selectFeature(feature)}
                >
                  <span>{feature.feature_symbol ?? feature.feature_id}</span>
                  <code>{feature.feature_id}</code>
                  <small>{feature.nonzero_count.toLocaleString()} nonzero</small>
                </button>
              ))}
            </div>
          )}
          {selected ? (
            <div className="selected-expression">
              <div className="selected-expression-id">
                <span>Selected gene</span>
                <strong>{selected.feature_symbol ?? selected.feature_id}</strong>
                <code>{selected.feature_id}</code>
              </div>
              <div className="expression-range">
                <label>
                  <span>vmin</span>
                  <input
                    className="pt-input"
                    type="text"
                    inputMode="decimal"
                    value={viewState?.vmin ?? ""}
                    onChange={(event) => onViewStateChange({ vmin: event.target.value })}
                  />
                </label>
                <label>
                  <span>vmax</span>
                  <input
                    className="pt-input"
                    type="text"
                    inputMode="decimal"
                    value={viewState?.vmax ?? ""}
                    onChange={(event) => onViewStateChange({ vmax: event.target.value })}
                  />
                </label>
                <Button onClick={resetRange}>Reset range</Button>
              </div>
            </div>
          ) : (
            <p className="expression-prompt">Select one gene to render this layer.</p>
          )}
        </div>
      )}
    </div>
  );
}

function LayerSection({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="layer-section">
      <h3>{title}</h3>
      <div className="layer-list">{children}</div>
    </section>
  );
}

function LayerControl({
  label,
  detail,
  color,
  disabled = false,
  active = false,
  setting,
  onActivate,
  onChange
}: {
  label: string;
  detail: string;
  color: string;
  disabled?: boolean;
  active?: boolean;
  setting?: { visible: boolean; opacity: number };
  onActivate?: () => void;
  onChange: (change: Partial<{ visible: boolean; opacity: number }>) => void;
}) {
  const visible = setting?.visible ?? false;
  const opacity = setting?.opacity ?? 1;
  return (
    <div className={`layer-control ${active ? "active" : ""} ${disabled ? "disabled" : ""}`}>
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
        <button className="layer-identity" onClick={onActivate} disabled={!onActivate}>
          <i style={{ backgroundColor: color }} />
          <span><strong>{label}</strong><small>{detail}</small></span>
        </button>
      </div>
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
    </div>
  );
}

function FeatureInspector({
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

function FieldControl({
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

function SaveIndicator({ documents }: { documents: GroupDocument[] }) {
  const conflicts = documents.some((document) => document.status === "conflict");
  const errors = documents.some((document) => document.status === "error");
  const saving = documents.some((document) => document.status === "saving");
  const dirty = documents.some((document) => document.status === "dirty");
  const status = conflicts ? "Conflict" : errors ? "Save failed" : saving ? "Saving draft" : dirty ? "Unsaved changes" : "All changes saved";
  const tone = conflicts || errors ? "problem" : saving || dirty ? "working" : "saved";
  return <div className={`save-indicator ${tone}`} role="status" aria-live="polite" title={status}><i />{status}</div>;
}

function Loading({ label, fullPage = false }: { label: string; fullPage?: boolean }) {
  return (
    <div className={`loading ${fullPage ? "full-page" : ""}`} role="status">
      <span className="loading-rule" />
      <strong>{label}</strong>
    </div>
  );
}

function ErrorNotice({ message }: { message: string }) {
  return <Notice tone="danger" className="error-notice" role="alert"><strong>Could not continue</strong><span>{message}</span></Notice>;
}
