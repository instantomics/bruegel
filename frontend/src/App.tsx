import { useEffect,useLayoutEffect,useMemo,useRef,useState,type ReactNode } from "react";
import type { FeatureCollection } from "geojson";
import {
ApiError,
acceptNucleusProposals,
basePath,
calculateCellTranscriptDensity,exportReviewed,
getDirectView,
getGroup,
getProject,
getTypingComparison,
getTypeAreaComparison,
importGeneratedInitial,
normalizeGroupPolygons,
patchGroup,
putGroup,searchOverlayCategories
} from "./api";
import { MapEditor,type MapEditorHandle } from "./MapEditor";
import { ProjectDashboard } from "./ProjectDashboard";
import { PanelsPage } from "./PanelsPage";
import { AnnotationAssistance } from "./AnnotationAssistance";
import { suggestionPending,useCellSuggestion } from "./cellSuggestion";
import { PanelPicker,PanelSelect,usePanelSync } from "./projectPanels";
import { markerPanelFrom } from "./panelSemantics";
import { registerCategoryStyle } from "./categoryStyles";
import { categoryEntries } from "./overlaySemantics";
import { shapeCentre,zoneAt,zoneChoices,zoneColor } from "./zones";
import { currentViewMarkers } from "./currentViewMarkers";
import { FloatingDepthControl,LayerDepthControl } from "./DepthControl";
import { depthProject,loadDepthPreferences,depthUrl,depthLabel,type DepthPreferences,type DepthRange } from "./depth";
import { ExploreTranscriptControl } from "./ExploreTranscriptControl";
import { TypingComparison } from "./TypingComparison";
import { CellGenesModal } from "./CellGenes";
import {
ANNOTATION_PALETTE,
alignMarkerGroupColors,
cellTypeChoices,
cellTypeColor,
emptyRegionTypeChoices
} from "./displayColors";
import { Badge,Button,Loading,Notice,PanelHeader } from "./ui";
import { AnnotationTable } from "./AnnotationTable";
import { advanceTypeCommand,type TypeCommand } from "./profileSemantics";
import {
activateRasterPlane,
inferRasterPresentation,
rasterDisplayLabel,
type RasterStack
} from "./rasterStacks";
import { savedGroupNeedsRehydration } from "./saveSemantics";
import { applyGroupChanges,groupChanges,ServerCopies } from "./groupChanges";
import { robustDensityMaximum } from "./cellViewSemantics";
import {
loadProfileViewPreferences,
loadExpressionViewStates,
loadRasterChannelStates,
saveRasterChannelStates,
loadTranscriptViewStates,
saveTranscriptViewStates,
loadCellViewStates,
saveCellViewStates,
saveExpressionViewStates,
loadOverlayViewStates,
mergeRestoredOverlayCategories,
refreshRestoredOverlayCategories,
restoredGeneNames,
saveProfileViewPreferences,
saveOverlayViewStates,
loadViewerPreferences,
saveViewerPreferences,
loadDrawingPreferences,
MAX_VERTEX_PULL,
saveDrawingPreferences,
type DrawingPreferences,
type WorkingMode,
type DisplayView
} from "./viewPreferences";
import type {
AnnotationDiagnostic,
AnnotationValue,
AnnotationRegion,CellTranscriptDensityResponse,
CellViewColorBy,ExpressionViewState,
ExpressionViewStates,
RasterChannelStates,
TranscriptViewStates,
CellViewStates,
CellTypesData,
GeometryKind,LayerSettings,OverlayCategory,OverlayViewState,
OverlayViewStates,
PolygonOperation,
ProfileDisplayMode,ProfileLineWeight,
ProjectDetail,
SelectedAnnotation,VectorGroupSpec,
ComparisonStatus,
ComparisonFeatureStyle,
ComparisonView,
TypeAreaComparisonResult,
TypingComparisonResult
} from "./types";
import { AnnotationMode,GroupDocument,GroupHistory,GroupLoadState,HISTORY_LIMIT,DIRECT_TYPE_KEYS,routeProjectId,routePanels,routeDirectDescriptor,messageFrom,proposalSkipSummary,apiErrorGroupId,initialLayerSettings,cellTypeShortcut,incompleteFeatureIds,parseReviewRegions,untypedCellIds } from "./workbenchModel";
import { RestartButton,ToolButton,ToolIcon,MessageWithIds,ToolHelpItem,ToolHelp,SaveIndicator,ErrorNotice,FullScreenButton,MenuButton,ToolChoice } from "./workbenchWidgets";
import { readFoldedPanels,writeFoldedPanels,type FoldablePanel,type FoldedPanels } from "./panelPreferences";
import {
  addExpressionLayer,automaticBackdrop,expressionLayers,layerZ,loadBackdrop,loadLayerStack,moveLayer,removeLayer,saveBackdrop,saveLayerStack,
  type Backdrop,type ExpressionLayerInstance,type LayerStack
} from "./layerStack";
import { AddLayerMenu,LayerList } from "./layerList";
import { RasterChannels } from "./RasterChannels";
import { TranscriptsControl } from "./TranscriptsControl";
import { CellsControl, NO_TYPE_COLOR, typeColors } from "./CellsControl";
import { readCellTypes } from "./CellsLayer";
import { fetchCellGene, fetchCellPoints, paintCells } from "./cellLinks";
import { EmbeddingPanel } from "./EmbeddingPanel";
import type { CellGeneData, CellPoints, CellSelection } from "./types";
import type { PunctaStatus } from "./PunctaLayer";
import { ProfileInspector,BulkInspector,FeatureInspector,DrawingCleanup } from "./inspectors";
import { OverlayControl,ExpressionControl,LayerControl,CellViewControls,ProfileClassLegend,type ProfileClassRow } from "./layerControls";
import {
DEFAULT_PROFILE_CLASS_VIEW,EMPTY_CLASS,NUCLEUS_CLASS,UNTYPED_CLASS,cellTypeClass,profileClass,type ProfileClassView
} from "./profileClasses";
import { TranscriptEnrichmentModal } from "./TranscriptEnrichmentModal";

export function App() {
  const projectId = routeProjectId();
  const descriptor = routeDirectDescriptor();
  if (descriptor) return <Workbench projectId="direct-view" descriptor={descriptor} />;
  if (routePanels()) return <PanelsPage />;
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
  const [rasterChannelStates, setRasterChannelStates] = useState<RasterChannelStates>({});
  const [transcriptViewStates, setTranscriptViewStates] = useState<TranscriptViewStates>({});
  const [punctaStatus, setPunctaStatus] = useState<Record<string, PunctaStatus>>({});
  const [cellViewStates, setCellViewStates] = useState<CellViewStates>({});
  // the tables of types read, by "<layer>/<types>" (null: being read or not readable)
  const [cellTypes, setCellTypes] = useState<Record<string, CellTypesData | null>>({});
  // cells chosen on the map or in an embedding, the cell pointed at, the embedding open beside
  // the map; the cells' centres and embeddings' positions as read (by layer, by layer/id)
  const [cellSelection, setCellSelection] = useState<CellSelection | null>(null);
  const [hoverCell, setHoverCell] = useState<{ layerId: string; n: number } | null>(null);
  const [embeddingOpen, setEmbeddingOpen] = useState<{ layerId: string; embeddingId: string } | null>(null);
  const [cellPoints, setCellPoints] = useState<Record<string, CellPoints | null>>({});
  // one tool to draw around cells, on the map and in the embedding beside it
  const [cellLassoMode, setCellLassoMode] = useState(false);
  // each segmentation's centres, the same object while they are (the map's lasso and
  // pointing follow it: a new one each render rebuilt them, and lost a lasso being drawn)
  const cellCentres = useMemo(
    () => Object.fromEntries((project?.cells ?? []).map((c) => [c.layer_id, cellPoints[c.layer_id] ?? null])),
    [project, cellPoints]
  );
  // a gene's count in each cell, as read (by layer/gene)
  const [cellGenes, setCellGenes] = useState<Record<string, CellGeneData | null>>({});
  const [layerStack, setLayerStack] = useState<LayerStack>({ order: [], added: [] });
  const [backdrop, setBackdrop] = useState<Backdrop | null>(null);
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
  // Kept for this visit only, so a hidden cell type is never silently missing next time.
  const [profileClassView, setProfileClassView] = useState<ProfileClassView>(DEFAULT_PROFILE_CLASS_VIEW);
  const [profileLineWeight, setProfileLineWeight] = useState<ProfileLineWeight>("standard");
  const [drawingPreferences, setDrawingPreferences] = useState<DrawingPreferences>(loadDrawingPreferences);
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
  // A click mode that unites or subtracts each clicked cell or standalone nucleus with the focused cell.
  const [combineWithMode, setCombineWithMode] = useState<"union" | "difference" | null>(null);
  const [vertexMode, setVertexMode] = useState<"edit" | "delete" | null>(null);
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
  const [foldedPanels, setFoldedPanels] = useState<FoldedPanels>(readFoldedPanels);
  const foldPanel = (panel: FoldablePanel) => setFoldedPanels((current) => {
    const next = { ...current, [panel]: !current[panel] };
    writeFoldedPanels(next);
    return next;
  });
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
  const serverCopiesRef = useRef(new ServerCopies());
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
        setProfileClassView(DEFAULT_PROFILE_CLASS_VIEW);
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
        setCombineWithMode(null);
        setExpressionViewStates(loadExpressionViewStates(detail));
        setRasterChannelStates(loadRasterChannelStates(detail));
        setTranscriptViewStates(loadTranscriptViewStates(detail));
        setCellViewStates(loadCellViewStates(detail));
        setCellTypes({});
        setLayerStack(loadLayerStack(detail));
        setBackdrop(loadBackdrop(detail.project_id));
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
    saveViewerPreferences(project.project_id, { mode: workingMode, view: displayView, segmentationGroupId });
  }, [project, overlayPreferencesReady, workingMode, displayView, segmentationGroupId]);

  useEffect(() => saveDrawingPreferences(drawingPreferences), [drawingPreferences]);

  useEffect(() => {
    if (!project || !overlayPreferencesReady) return;
    saveExpressionViewStates(project.project_id, expressionViewStates);
  }, [project, overlayPreferencesReady, expressionViewStates]);

  useEffect(() => {
    if (!project || !overlayPreferencesReady) return;
    saveRasterChannelStates(project.project_id, rasterChannelStates);
  }, [project, overlayPreferencesReady, rasterChannelStates]);

  useEffect(() => {
    if (!project || !overlayPreferencesReady) return;
    saveTranscriptViewStates(project.project_id, transcriptViewStates);
  }, [project, overlayPreferencesReady, transcriptViewStates]);

  useEffect(() => {
    if (!project || !overlayPreferencesReady) return;
    saveCellViewStates(project.project_id, cellViewStates);
  }, [project, overlayPreferencesReady, cellViewStates]);

  // a table of types is read when it first colours its cells
  useEffect(() => {
    if (!project) return;
    for (const spec of project.cells ?? []) {
      const by = cellViewStates[spec.layer_id]?.color_by;
      const types = spec.types.find((t) => t.types_id === by);
      const key = `${spec.layer_id}/${by}`;
      if (!types || key in cellTypes) continue;
      setCellTypes((all) => ({ ...all, [key]: null }));
      void fetch(new URL(types.url, window.location.href), { headers: { Accept: "application/octet-stream" } })
        .then((response) => {
          if (!response.ok) throw new Error(`types ${response.status}`);
          return response.arrayBuffer();
        })
        .then((buffer) => setCellTypes((all) => ({ ...all, [key]: readCellTypes(buffer) })))
        .catch(() => undefined);
    }
  }, [project, cellViewStates, cellTypes]);

  // the cells' centres (to choose cells on the map) and the open embedding's positions, read
  // once each
  useEffect(() => {
    if (!project) return;
    const wanted: Array<[string, string]> = [];
    for (const spec of project.cells ?? []) {
      if (spec.available && spec.centres_url) wanted.push([spec.layer_id, spec.centres_url]);
    }
    if (embeddingOpen) {
      const spec = (project.cells ?? []).find((c) => c.layer_id === embeddingOpen.layerId);
      const e = spec?.embeddings.find((x) => x.embedding_id === embeddingOpen.embeddingId);
      if (e) wanted.push([`${embeddingOpen.layerId}/${e.embedding_id}`, e.url]);
    }
    for (const [key, url] of wanted) {
      if (key in cellPoints) continue;
      setCellPoints((all) => ({ ...all, [key]: null }));
      void fetchCellPoints(url)
        .then((points) => setCellPoints((all) => ({ ...all, [key]: points })))
        .catch(() => undefined);
    }
  }, [project, embeddingOpen, cellPoints]);

  // the gene colouring a segmentation's cells, read once
  useEffect(() => {
    if (!project) return;
    for (const spec of project.cells ?? []) {
      const name = cellViewStates[spec.layer_id]?.gene;
      const key = `${spec.layer_id}/${name}`;
      if (!name || !spec.gene_url || key in cellGenes) continue;
      setCellGenes((all) => ({ ...all, [key]: null }));
      void fetchCellGene(spec.gene_url, name)
        .then((data) => setCellGenes((all) => ({ ...all, [key]: data })))
        .catch(() => undefined);
    }
  }, [project, cellViewStates, cellGenes]);

  // the open embedding's colours: the map's, kept while nothing they follow changes (the
  // pointed cell changes often)
  const embeddingColors = useMemo(
    () => (embeddingOpen ? cellColors(embeddingOpen.layerId) : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [embeddingOpen?.layerId, project, cellViewStates, cellTypes, cellSelection, cellGenes]
  );

  useEffect(() => {
    if (!project || !overlayPreferencesReady) return;
    saveLayerStack(project.project_id, layerStack);
  }, [project, overlayPreferencesReady, layerStack]);

  useEffect(() => {
    if (!project || !overlayPreferencesReady) return;
    saveBackdrop(project.project_id, backdrop);
  }, [project, overlayPreferencesReady, backdrop]);

  const expressionInstances = useMemo(
    () => (project ? expressionLayers(project, layerStack) : []),
    [project, layerStack]
  );
  const mapLayerZ = useMemo(
    () => (project ? layerZ(project, layerStack.order) : {}),
    [project, layerStack]
  );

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
      // Send only the shapes that differ from the server copy this revision names.
      const base = serverCopiesRef.current.get(groupId, current.payload.revision);
      const result = base
        ? await patchGroup(
            current.spec.url,
            current.payload.revision,
            project.csrf_token,
            groupChanges(base, current.payload.geojson)
          ).then((changes) => ({
            ...changes,
            geojson: applyGroupChanges(base, changes.changed, changes.deleted)
          }))
        : await putGroup(
            current.spec.url,
            current.payload.revision,
            project.csrf_token,
            current.payload.geojson
          );
      const revision = result.revision;
      serverCopiesRef.current.remember(groupId, revision, result.geojson);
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
    }
  }

  useEffect(() => {
    for (const document of documents ?? []) {
      if (document.status === "clean") {
        serverCopiesRef.current.remember(document.spec.group_id, document.payload.revision, document.payload.geojson);
      }
      if (document.conflict) {
        serverCopiesRef.current.remember(document.spec.group_id, document.conflict.revision, document.conflict.geojson);
      }
    }
  }, [documents]);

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
  // The tool groups wrap onto a second row; when even two rows cannot hold them, they show icons only.
  const profileToolsRef = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const tools = profileToolsRef.current;
    const toolbar = tools?.parentElement;
    if (!tools || !toolbar) return;
    const fit = () => {
      tools.classList.remove("icons-only");
      const rows = new Set(
        [...tools.querySelectorAll<HTMLElement>(":scope > .profile-tool-cluster")].map((cluster) => cluster.offsetTop)
      ).size;
      tools.classList.toggle("icons-only", rows > 2);
    };
    fit();
    // Fitting changes the toolbar's height and so reports again, but it always lands on the same result.
    const observer = new ResizeObserver(fit);
    observer.observe(toolbar);
    return () => observer.disconnect();
  }, [isProfile, workingMode]);
  const profileClassRows = useMemo((): ProfileClassRow[] => {
    if (!profileDocument) return [];
    const spec = profileDocument.spec;
    const counts = new Map<string, number>();
    for (const feature of profileDocument.payload.geojson.features) {
      const key = profileClass(feature.properties?.annotation_kind, feature.properties?.cell_type);
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    const types = [...cellTypeChoices(spec)];
    for (const key of counts.keys()) {
      if (key.startsWith("type:") && !types.includes(key.slice(5))) types.push(key.slice(5));
    }
    return [
      ...types.map((type) => ({
        key: cellTypeClass(type), label: type, color: cellTypeColor(spec, type), count: counts.get(cellTypeClass(type)) ?? 0
      })),
      { key: UNTYPED_CLASS, label: "Untyped", color: spec.color, count: counts.get(UNTYPED_CLASS) ?? 0 },
      { key: NUCLEUS_CLASS, label: "Nuclei", color: "#858b92", count: counts.get(NUCLEUS_CLASS) ?? 0, outline: true },
      ...(emptyRegionTypeChoices(spec).length > 0 || counts.has(EMPTY_CLASS)
        ? [{ key: EMPTY_CLASS, label: "Empty regions", color: "#6f6f6f", count: counts.get(EMPTY_CLASS) ?? 0 }]
        : [])
    ];
  }, [profileDocument]);
  const suggestionsEnabled = Boolean(
    workingMode === "annotation" && profileDocument?.spec.editable && profileDocument.status !== "conflict"
  );
  // The annotation sidebar's transcript groups follow the project's active panel.
  const panelOverlay = project?.overlays.find((overlay) => overlay.category_search_url && overlay.category_tile_url);
  const profileCellTypes = useMemo(
    () => profileDocument ? cellTypeChoices(profileDocument.spec) : [],
    [profileDocument?.spec]
  );
  // Zones choose a panel at a point: for Auto mode at the selected shape, else at the view centre.
  const zoneGroupId = project?.annotation_profile?.zone_group_id ?? null;
  const zoneDocument = zoneGroupId ? documents?.find((document) => document.spec.group_id === zoneGroupId) : undefined;
  const zoneVocabulary = useMemo(() => zoneChoices(zoneDocument?.spec), [zoneDocument?.spec]);
  const [viewCenter, setViewCenter] = useState<[number, number] | null>(null);
  const focusPoint = (selection?.groupId !== zoneGroupId && selection ? shapeCentre(selection.feature.geometry) : null) ?? viewCenter;
  const focusZone = zoneDocument && focusPoint
    ? zoneAt(zoneDocument.payload.geojson.features, zoneVocabulary, focusPoint)
    : null;
  const panelSync = usePanelSync({
    projectId,
    overlay: panelOverlay,
    groups: (panelOverlay && annotationOverlayStates[panelOverlay.overlay_id]?.groups) || [],
    setGroups: (update) => {
      if (!panelOverlay) return;
      setAnnotationOverlayStates((existing) => ({
        ...existing,
        [panelOverlay.overlay_id]: { groups: update(existing[panelOverlay.overlay_id]?.groups ?? []) }
      }));
      updateLayer(`overlay:${panelOverlay.overlay_id}`, { visible: true });
    },
    cellTypes: profileCellTypes,
    csrfToken: project?.csrf_token ?? "",
    enabled: Boolean(project && panelOverlay && overlayPreferencesReady && !descriptor),
    zones: zoneVocabulary,
    focusZone
  });
  // Groups that follow a panel live in the panel file; the browser keeps only the rest.
  const panelOverlayId = panelSync.activePanel ? panelOverlay?.overlay_id : undefined;
  useEffect(() => {
    if (!project || !overlayPreferencesReady) return;
    const timer = window.setTimeout(
      () => {
        const annotationStates = { ...alignedAnnotationOverlayStates };
        if (panelOverlayId) delete annotationStates[panelOverlayId];
        saveOverlayViewStates(project.project_id, annotationStates);
        saveOverlayViewStates(project.project_id, explorationOverlayStates, "exploration");
      },
      250
    );
    return () => window.clearTimeout(timer);
  }, [overlayPreferencesReady, alignedAnnotationOverlayStates, explorationOverlayStates, project, panelOverlayId]);
  // Marker evidence comes from the panel outside zones, or from the sidebar groups named after cell types.
  const markerPanel = useMemo(() => {
    if (panelSync.fallbackPanel) return markerPanelFrom(panelSync.fallbackPanel, profileCellTypes);
    const entries = currentViewMarkers(
      (panelOverlay && alignedAnnotationOverlayStates[panelOverlay.overlay_id]?.groups) || [],
      profileCellTypes
    ).entries;
    return entries.length ? {
      id: "current-view", name: "Sidebar transcript groups", entries,
      minimum_cell_transcripts: 20, minimum_positive_genes: 1, ambiguity_margin: 0.25
    } : null;
  }, [panelSync.fallbackPanel, alignedAnnotationOverlayStates, panelOverlay?.overlay_id, profileCellTypes]);
  // In Auto mode cells inside a zone are scored with that zone's panel; otherwise the chosen panel scores every cell.
  const zoneMarkerPanels = useMemo(() => panelSync.auto ? Object.fromEntries(
    Object.entries(panelSync.zonePanels).map(([zone, panel]) => [zone, markerPanelFrom(panel, profileCellTypes)])
  ) : {}, [panelSync.auto, panelSync.zonePanels, profileCellTypes]);
  const zonesRevision = zoneDocument?.payload.revision ?? null;
  const cellSuggestion = useCellSuggestion(
    project, profileDocument, selection, panelOverlay, markerPanel, zoneMarkerPanels, zonesRevision, suggestionsEnabled
  );
  // In Auto mode each transcript dot takes the colours of its zone's panel, rendered by the server.
  const zoneStyleSpec = useMemo(() => {
    const style = panelSync.zoneStyle;
    if (!style || !annotationColorSpec) return null;
    const entries = (groups: typeof style.fallback) => categoryEntries(alignMarkerGroupColors(annotationColorSpec, groups));
    const spec = {
      fallback: entries(style.fallback),
      zones: Object.fromEntries(Object.entries(style.zones).map(([zone, groups]) => [zone, entries(groups)]))
    };
    return spec.fallback.length || Object.values(spec.zones).some((items) => items.length) ? spec : null;
  }, [panelSync.zoneStyle, annotationColorSpec]);
  const zoneStyleKey = JSON.stringify(zoneStyleSpec);
  // Null while unregistered; "failed" falls back to the sidebar colours.
  const [zoneStyleDigest, setZoneStyleDigest] = useState<string | null>(null);
  useEffect(() => {
    const url = panelOverlay?.category_style_url;
    if (!zoneStyleSpec || !url || !project) {
      setZoneStyleDigest(null);
      return;
    }
    // The previous style keeps drawing until this one is registered.
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      registerCategoryStyle(url, zoneStyleSpec, project.csrf_token, controller.signal)
        .then((digest) => { if (!controller.signal.aborted) setZoneStyleDigest(digest); })
        .catch(() => { if (!controller.signal.aborted) setZoneStyleDigest("failed"); });
    }, 150);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [zoneStyleKey, panelOverlay?.category_style_url, project?.csrf_token]);
  const mapOverlayViewStates = useMemo(() => {
    const overlayId = panelOverlay?.overlay_id;
    const state = overlayId ? renderableOverlayViewStates[overlayId] : undefined;
    if (!overlayId || !state || !zoneStyleSpec || zoneStyleDigest === "failed" || workingMode !== "annotation") {
      return renderableOverlayViewStates;
    }
    return {
      ...renderableOverlayViewStates,
      // Until the style is registered nothing is drawn, rather than every dot in the sidebar's colours.
      [overlayId]: zoneStyleDigest
        ? { ...state, style: { digest: zoneStyleDigest, zonesRevision: zonesRevision ?? "" } }
        : { groups: [] }
    };
  }, [renderableOverlayViewStates, panelOverlay?.overlay_id, zoneStyleSpec, zoneStyleDigest, zonesRevision, workingMode]);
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
  // The segmentation view colours shapes by their cell type or by gene density: worth offering
  // only where a polygon group has cell types or an overlay gives densities.
  const cellViewUseful = Boolean(selectedCellViewOverlay) || Boolean(project?.groups.some(
    (group) => group.geometry_types.includes("polygon") && cellTypeChoices(group).length > 0
  ));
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
      setCombineWithMode(null);
      setVertexMode(null);
      setOperationError(null);
      return;
    }
    if (isProfile) mapEditorRef.current?.clearSelection();
    setActiveGroupId(annotationDocument.spec.group_id);
    cancelActiveTool();
    setAnnotationMode(mode);
    setDrawMode("polygon");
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
        if (drawMode || lassoMode || polygonOperation || splitNucleusMode || fillEmptyRegionType || expandToGapMode || combineWithMode || vertexMode || annotationMode || bulkSelectMode) {
          cancelActiveTool();
          return;
        }
        if (cellLassoMode) {
          setCellLassoMode(false);
          return;
        }
        if (cellSelection) {
          setCellSelection(null);
          return;
        }
        mapEditorRef.current?.clearSelection();
        return;
      }
      const control = target?.closest("input, select, textarea, button, [contenteditable='true']");
      if (control && control !== pointerButtonRef.current) return;
      // Inside an unfinished outline, Backspace and Ctrl/Command+Z take back its last point.
      const undoKey = (event.ctrlKey || event.metaKey) && !event.shiftKey && !event.altKey && key === "z";
      if ((key === "backspace" || undoKey) && mapEditorRef.current?.removeLastDrawPoint()) {
        event.preventDefault();
        return;
      }
      // Backspace never deletes the selection while drawing, however often it is pressed.
      if (key === "backspace" && (drawMode || polygonOperation)) {
        event.preventDefault();
        return;
      }
      if ((key === "delete" || key === "backspace") && !event.defaultPrevented && !splitNucleusMode) {
        if (selections.length === 0) return;
        event.preventDefault();
        mapEditorRef.current?.deleteSelected();
        return;
      }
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
        if (key === "r" && !event.ctrlKey && !event.metaKey && !event.altKey && workingMode === "exploration" && (project?.cells ?? []).some((c) => c.available)) {
          event.preventDefault();
          setCellLassoMode(!cellLassoMode);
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
        setCombineWithMode(null);
        setVertexMode(null);
        setOperationError(null);
        mapEditorRef.current?.removeFocusedOverlaps();
        return;
      }
      if (key === "h" && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        setDrawingPreferences((current) => ({ ...current, freehand: !current.freehand }));
        return;
      }
      if (isProfile && key === "a" && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        setDrawingPreferences((current) => ({ ...current, autoTrim: !current.autoTrim }));
        return;
      }
      if (key === "r" && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        cancelActiveTool();
        setLassoMode(true);
        return;
      }
      if (
        key === "s" &&
        !event.ctrlKey &&
        !event.metaKey &&
        !event.altKey &&
        selectedSplittableBoundary
      ) {
        event.preventDefault();
        cancelActiveTool();
        setSplitNucleusMode(true);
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
        cancelActiveTool();
        setFillEmptyRegionType(emptyRegionType);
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
        cancelActiveTool();
        return;
      }
      if (key === "m") {
        event.preventDefault();
        toggleVertexMode("edit");
        return;
      }
      if (key === "u" && isProfile && (combineWithMode || canCombineSelectedCells || canCombineWith)) {
        event.preventDefault();
        combineCells(event.shiftKey ? "difference" : "union");
        return;
      }
      if ((key === "d" || key === "i") && isProfile && selectedEditablePolygon) {
        event.preventDefault();
        toggleProfilePolygonOperation(key === "i" ? "intersection" : event.shiftKey ? "difference" : "union");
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
      setCombineWithMode(null);
      setVertexMode(null);
      setOperationError(null);
      updateLayer(`group:${active.spec.group_id}`, { visible: true });
    }
    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, [cellLassoMode, cellSelection, workingMode, activeGroupId, annotationMode, bulkSelectMode, documents, project, drawMode, emptyRegionType, expandToGapMode, fillEmptyRegionType, isProfile, lassoMode, combineWithMode, selections, annotationDocument, defaultCellType, historyRevision, polygonOperation, profileDocument, selection, splitNucleusMode, suggestedCellType, suggestionOptions.length, typeCommand, vertexMode]);

  function updateGeojson(groupId: string, geojson: FeatureCollection, diagnostics?: AnnotationDiagnostic[]): void {
    const existing = documentsRef.current;
    const current = existing?.find((document) => document.spec.group_id === groupId);
    if (!existing || !current) return;
    const history = historiesRef.current[groupId] ?? { undo: [], redo: [] };
    // Each edit stores a freshly serialized collection and never mutates the previous one.
    history.undo.push(current.payload.geojson);
    if (history.undo.length > HISTORY_LIMIT) history.undo.shift();
    history.redo = [];
    historiesRef.current[groupId] = history;
    setHistoryRevision((revision) => revision + 1);

    const next = existing.map((document) =>
      document.spec.group_id === groupId
        ? {
            ...document,
            payload: {
              ...document.payload,
              geojson: {
                ...document.payload.geojson,
                ...geojson
              },
              diagnostics: diagnostics ?? document.payload.diagnostics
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
    }
    if (next.length > 0) {
      const groupId = next[next.length - 1].groupId;
      setActiveGroupId(groupId);
      // Drawing goes on after each new shape (which is selected when it is finished), as it
      // does for cells; it ends where the selection moves to a group that cannot take it.
      const spec = project?.groups.find((group) => group.group_id === groupId);
      if (!annotationMode && drawMode && !(spec?.editable && spec.geometry_types.includes(drawMode))) setDrawMode(null);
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
    setCombineWithMode(null);
    setVertexMode(null);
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
    setCombineWithMode(null);
    setVertexMode(null);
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
  // Studio shows the inspector only for a selection (and a comparison); the profile layout
  // keeps it in Annotate, where it holds the cell types.
  const inspectorIdle = workingMode === "exploration"
    ? !selection
    : workingMode === "annotation" && !isProfile && selections.length === 0;
  const selectedEditablePolygon = Boolean(
    selection &&
    selectedDocument?.spec.editable &&
    selectedDocument.status !== "conflict" &&
    ["Polygon", "MultiPolygon"].includes(selection.geometryType)
  );
  const selectedEditableNucleus = selectedEditablePolygon && selection?.properties.annotation_kind === "Nucleus";
  // In the profile's group cells and nuclei split; in any other group every polygon does.
  const selectedSplittableBoundary = Boolean(selectedEditablePolygon && (
    !isProfile || selection?.groupId !== profileDocument?.spec.group_id ||
    ["Cell", "Nucleus"].includes(String(selection?.properties.annotation_kind))
  ));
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
  const canCombineWith = Boolean(canEditProfile && focusedProfileCellId);
  const canExpandFocusedCell = Boolean(
    canEditProfile &&
    focusedProfileCellId
  );
  const canRemoveFocusedOverlaps = Boolean(
    profileDocument?.spec.editable &&
    profileDocument.status !== "conflict" &&
    selection?.groupId === profileDocument.spec.group_id &&
    ["Cell", "Nucleus", "Empty", "Type region"].includes(String(selection.properties.annotation_kind))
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
    ? `Draw cut paths across the focused ${isProfile ? "cell or nucleus" : "shape"}; click for bends and double-click to finish each path, then apply the split with ✓.`
    : expandToGapMode
      ? "Click an enclosed gap touching the focused cell to expand the cell into it."
    : combineWithMode
      ? `Click cells or standalone nuclei to ${combineWithMode === "union" ? "merge each into" : "cut each out of"} the focused cell; Esc when done.`
    : polygonOperation
      ? drawingPreferences.freehand
        ? `Press and trace the area to ${polygonOperation === "union" ? "add to" : polygonOperation === "difference" ? "cut out of" : "keep of"} the focused annotation; release to finish${polygonOperation === "union" ? ", holding Shift to eat into the shapes underneath" : ""}. Hold Space to pan.`
        : `Draw the polygon to ${polygonOperation === "difference" ? "subtract from" : polygonOperation} the focused annotation; double-click to finish${polygonOperation === "union" ? ", holding Shift to eat into the shapes underneath" : ""}.`
      : fillEmptyRegionType
        ? `Click a gap enclosed by cells or empty regions to mark it as ${fillEmptyRegionType}.`
        : vertexMode === "delete"
          ? "Click a vertex on the focused polygon to remove it."
        : vertexMode
          ? "Click a shape to show its vertices; drag a vertex to move it with its neighbours inside the circle, drag an edge to add one, Alt-click a vertex to remove it."
          : lassoMode
            ? `Draw around complete ${isProfile ? "cells" : "shapes"} to select them together.`
            : bulkSelectMode
              ? "Click annotations or Cellpose proposals to build a multi-selection."
              : isProfile && drawMode && annotationMode
                ? drawingPreferences.freehand
                  ? `Press and trace around the ${annotationMode === "empty" ? "empty region" : annotationMode === "type_region" ? "region" : annotationMode}; release to finish, holding Shift to eat into the shapes underneath. Hold Space to pan.`
                  : `Click around the ${annotationMode === "empty" ? "empty region" : annotationMode === "type_region" ? "region" : annotationMode}; double-click the final point to finish, holding Shift to eat into the shapes underneath.`
                : !isProfile && drawMode === "polygon" && drawingPreferences.freehand
                  ? "Press and trace the outline; release to finish, holding Shift to cut into the shapes underneath. Hold Space to pan."
                  : null;
  const touchScreen = window.matchMedia("(pointer: coarse)").matches;
  const toolHint = touchScreen && activeToolHint
    ? activeToolHint.replaceAll("double-click", "double-tap").replace(/\bClick\b/g, "Tap").replace(/\bclick\b/g, "tap")
    : activeToolHint;

  /** Cells of a segmentation chosen on the map or in its embedding: in place of those chosen,
   * added to them or taken out of them (none: no cells chosen). */
  function chooseCells(layerId: string, cells: number[], how: "replace" | "add" | "remove"): void {
    const spec = (project?.cells ?? []).find((c) => c.layer_id === layerId);
    if (!spec) return;
    setCellSelection((current) => {
      const keep = how !== "replace" && current?.layerId === layerId;
      const flags = keep ? current!.cells.slice() : new Uint8Array(spec.cells);
      for (const n of cells) flags[n] = how === "remove" ? 0 : 1;
      let count = 0;
      for (let i = 0; i < flags.length; i++) count += flags[i];
      return count ? { layerId, cells: flags, count } : null;
    });
  }

  /** The cells' colours as the map gives them (by their types, faded when not chosen). */
  function cellColors(layerId: string): Uint8Array | null {
    const spec = (project?.cells ?? []).find((c) => c.layer_id === layerId);
    const state = cellViewStates[layerId];
    if (!spec || !state) return null;
    const by = state.color_by;
    const data = by ? cellTypes[`${layerId}/${by}`] ?? null : null;
    const hidden = new Set(by ? state.hidden[by] ?? [] : []);
    return paintCells(spec.cells, {
      gene: state.gene ? cellGenes[`${layerId}/${state.gene}`] ?? null : null,
      color: state.color,
      types: by && data ? { data, colors: typeColors(spec, by, data, state), hidden: data.categories.map((c) => hidden.has(c)), noneColor: NO_TYPE_COLOR, noneHidden: hidden.has("") } : null,
      selected: cellSelection?.layerId === layerId ? cellSelection.cells : null
    });
  }

  /** Shows cells on the map: these, or those chosen. */
  function locateCells(layerId: string, cells: number[] | null): void {
    const centres = cellPoints[layerId];
    if (!centres) return;
    const list = cells ?? (cellSelection?.layerId === layerId ? [...cellSelection.cells.keys()].filter((i) => cellSelection.cells[i]) : []);
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const n of list) {
      const x = centres.x[n], y = centres.y[n];
      if (Number.isNaN(x)) continue;
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
    if (x0 <= x1) mapEditorRef.current?.fitBox([x0, y0, x1, y1]);
  }

  function cancelActiveTool(): void {
    setDrawMode(null);
    setAnnotationMode(null);
    setLassoMode(false);
    setBulkSelectMode(false);
    setPolygonOperation(null);
    setSplitNucleusMode(false);
    setFillEmptyRegionType(null);
    setExpandToGapMode(false);
    setCombineWithMode(null);
    setVertexMode(null);
    setOperationError(null);
  }

  // Several selected units combine at once; a single focused cell starts clicking others into it.
  function combineCells(operation: "union" | "difference"): void {
    const wasActive = combineWithMode === operation;
    cancelActiveTool();
    if (wasActive) return;
    if (canCombineSelectedCells) mapEditorRef.current?.combineSelectedCells(operation);
    else setCombineWithMode(operation);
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
    cancelActiveTool();
    setPolygonOperation(polygonOperation === operation ? null : operation);
  }

  // Delete is a sub-mode of the vertex tool: leaving it returns to moving vertices.
  function toggleVertexMode(mode: "edit" | "delete"): void {
    cancelActiveTool();
    setVertexMode(vertexMode === mode ? (mode === "delete" ? "edit" : null) : mode);
  }

  // white behind a colour picture (H&E) that is the lowest layer shown, else dark; or as chosen
  const shownBackdrop: Backdrop = backdrop ?? automaticBackdrop(project, layerStack.order, layerSettings);

  // the layers panel: one list, top first, each layer drawn as its kind's control
  const renderRasterStack = (stack: RasterStack): ReactNode => {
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
  }

  const layerLabel = (key: string): string => {
    const [kind, ...rest] = key.split(":");
    const id = rest.join(":");
    if (kind === "rasterstack") return rasterPresentation.stacks.find((stack) => stack.id === id)?.label ?? id;
    if (kind === "raster") {
      const raster = project!.rasters.find((item) => item.raster_id === id);
      return raster ? rasterDisplayLabel(raster) : id;
    }
    if (kind === "overlay") return project!.overlays.find((item) => item.overlay_id === id)?.label ?? id;
    if (kind === "group") return project!.groups.find((item) => item.group_id === id)?.label ?? id;
    if (kind === "transcripts") return (project!.transcripts ?? []).find((item) => item.layer_id === id)?.label ?? id;
    if (kind === "cells") return (project!.cells ?? []).find((item) => item.layer_id === id)?.label ?? id;
    const instance = expressionInstances.find((item) => item.layerId === id);
    return instance ? expressionLayerLabel(instance) : id;
  }

  const expressionLayerLabel = (instance: ExpressionLayerInstance): string => {
    if (!instance.added) return instance.expression.label;
    return `${instance.expression.label} (${instance.layerId.split("~")[1]})`;
  }

  const addLayerOf = (expressionId: string): void => {
    const { stack, layerId } = addExpressionLayer(layerStack, expressionId);
    setLayerStack(stack);
    updateLayer(`expression:${layerId}`, { visible: true });
  }

  const renderLayer = (key: string): ReactNode => {
    const [kind, ...rest] = key.split(":");
    const id = rest.join(":");
    if (kind === "rasterstack") {
      const stack = rasterPresentation.stacks.find((item) => item.id === id);
      if (!stack) return null;
      return (
        <>
          {renderRasterStack(stack)}
          {rasterPresentation.planes.length > 0 && (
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
        </>
      );
    }
    if (kind === "raster") {
      const layer = rasterPresentation.ordinary.find((item) => item.raster_id === id);
      if (!layer) return null;
      return (
              <div key={layer.raster_id}>
              <LayerControl
                label={rasterDisplayLabel(layer)}
                detail={layer.available ? layer.depth ? "Mean projection" : project.depth_axis ? "2D · all depths" : layer.channel_display?.length ? `${layer.channel_display.length} channels` : `${layer.level_count} pyramid levels` : "Unavailable"}
                color="#d49145"
                disabled={!layer.available}
                setting={layerSettings[`raster:${layer.raster_id}`]}
                onChange={(change) => updateLayer(`raster:${layer.raster_id}`, change)}
              />
              {layer.available && (layer.channel_display?.length ?? 0) > 0 && (
                <RasterChannels
                  raster={layer}
                  state={rasterChannelStates[layer.raster_id]}
                  onChange={(state) => setRasterChannelStates((states) => ({ ...states, [layer.raster_id]: state }))}
                />
              )}
              {layer.depth && project.depth_axis && depthPreferences && <LayerDepthControl axis={project.depth_axis} shared={depthPreferences.shared} override={depthPreferences.overrides[`raster:${layer.raster_id}`]} label={layer.label} onChange={range => setLayerDepth(`raster:${layer.raster_id}`, range)} />}
              </div>
      );
    }
    if (kind === "overlay") {
      const layer = project!.overlays.find((item) => item.overlay_id === id);
      if (!layer) return null;
      return <div key={layer.overlay_id}>{workingMode !== "annotation" ? (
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
                panelControl={workingMode === "annotation" && layer.overlay_id === panelOverlay?.overlay_id
                  ? <PanelPicker sync={panelSync} />
                  : undefined}
                panelSummary={workingMode === "annotation" && layer.overlay_id === panelOverlay?.overlay_id
                  ? <PanelSelect sync={panelSync} />
                  : undefined}
                storageLabel={workingMode === "annotation" && layer.overlay_id === panelOverlay?.overlay_id && panelSync.activePanel
                  ? `panel “${panelSync.activePanel.name}”`
                  : undefined}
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
            </div>;
    }
    if (kind === "cells") {
      const spec = (project!.cells ?? []).find((item) => item.layer_id === id);
      const state = cellViewStates[id];
      if (!spec || !state) return null;
      return (
        <CellsControl
          key={spec.layer_id}
          spec={spec}
          setting={layerSettings[`cells:${spec.layer_id}`]}
          viewState={state}
          types={state.color_by ? cellTypes[`${spec.layer_id}/${state.color_by}`] ?? null : null}
          onLayerChange={(change) => updateLayer(`cells:${spec.layer_id}`, change)}
          onViewStateChange={(next) => setCellViewStates((states) => ({ ...states, [spec.layer_id]: next }))}
          embeddingOpen={embeddingOpen?.layerId === spec.layer_id}
          chosen={cellSelection?.layerId === spec.layer_id ? cellSelection.count : 0}
          onClearChosen={() => setCellSelection(null)}
          gene={state.gene ? cellGenes[`${spec.layer_id}/${state.gene}`] ?? null : null}
          onEmbedding={spec.embeddings.length ? () => setEmbeddingOpen(embeddingOpen?.layerId === spec.layer_id ? null : { layerId: spec.layer_id, embeddingId: spec.embeddings[0].embedding_id }) : undefined}
        />
      );
    }
    if (kind === "transcripts") {
      const spec = (project!.transcripts ?? []).find((item) => item.layer_id === id);
      const state = transcriptViewStates[id];
      if (!spec || !state) return null;
      return (
        <TranscriptsControl
          key={spec.layer_id}
          spec={spec}
          setting={layerSettings[`transcripts:${spec.layer_id}`]}
          viewState={state}
          status={punctaStatus[spec.layer_id]}
          onLayerChange={(change) => updateLayer(`transcripts:${spec.layer_id}`, change)}
          onViewStateChange={(next) => setTranscriptViewStates((states) => ({ ...states, [spec.layer_id]: next }))}
        />
      );
    }
    if (kind === "expression") {
      const instance = expressionInstances.find((item) => item.layerId === id);
      if (!instance) return null;
      return (
        <ExpressionControl
          key={instance.layerId}
          expression={instance.expression}
          label={expressionLayerLabel(instance)}
          setting={layerSettings[`expression:${instance.layerId}`]}
          viewState={expressionViewStates[instance.layerId]}
          onLayerChange={(change) => updateLayer(`expression:${instance.layerId}`, change)}
          onViewStateChange={(change) => updateExpression(instance.layerId, change)}
          foldWhenHidden={!isProfile}
          otherColors={expressionInstances
            .filter((item) => item.layerId !== instance.layerId)
            .flatMap((item) => (expressionViewStates[item.layerId]?.genes ?? []).map((gene) => gene.color))}
          onRemove={instance.added ? () => {
            setLayerStack((stack) => removeLayer(stack, key));
            setExpressionViewStates((states) => {
              const next = { ...states };
              delete next[instance.layerId];
              return next;
            });
          } : undefined}
        />
      );
    }
    if (kind === "group") {
      const spec = project!.groups.find((item) => item.group_id === id);
      if (!spec || !(workingMode !== "comparison" || (comparisonView === "type_agreement" ? false : comparisonView === "predicted_types"
              ? spec.group_id === comparisonGroupId : comparisonView === "manual_types"
              ? spec.group_id === comparisonReferenceId : spec.group_id === comparisonGroupId || spec.group_id === comparisonReferenceId))) return null;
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
                  {spec.group_id === profileDocument?.spec.group_id && workingMode !== "comparison" && (
                    <ProfileClassLegend rows={profileClassRows} view={profileClassView} onChange={setProfileClassView} />
                  )}
                  {loadState?.status === "error" && (
                    <div className="operation-error" role="alert">
                      <span>{loadState.error}</span>
                      <Button onClick={() => void loadReferenceGroup(spec)}>Retry loading {spec.label}</Button>
                    </div>
                  )}
                  {spec.group_id === zoneGroupId && (
                    <div className="cell-type-legend zone-legend" aria-label="Zone colours and panels">
                      {zoneVocabulary.map((zone) => (
                        <span key={zone}>
                          <i style={{ backgroundColor: zoneColor(zoneVocabulary, zone) }} />
                          {zone} · {panelSync.zonePanels[zone]?.name ?? "panel outside zones"}
                        </span>
                      ))}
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
    }
    return null;
  }

  return (
    <main className={`workbench ${isProfile ? "profile-workbench" : "studio"} ${workingMode}-workbench${shownBackdrop === "light" ? " light-backdrop" : ""}${embeddingOpen ? " embedding-open" : ""}`}>
      <header className={`workbench-header${headerOpen ? " is-open" : ""}`}>
        <a className="compact-brand" href={`${basePath}/annotations/`} aria-label="Back to Bruegel projects">
          <i className="bi bi-hexagon-half" aria-hidden="true" />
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
          <div className="mode-switch" role="group" aria-label="Working mode">
            {([
              ["exploration", "Explore", "eye", "Look around: read-only, search genes and inspect features"],
              ["annotation", "Annotate", "vector-pen", "Draw and edit annotations"],
              ["comparison", "Compare", "layout-split", "Compare an imported candidate with the reference"]
            ] as Array<[WorkingMode, string, string, string]>)
              .filter(([mode]) => mode !== "comparison" || workingMode === "comparison" || project.groups.some((group) => group.comparison_url))
              .map(([mode, label, icon, help]) => (
                <button
                  key={mode}
                  type="button"
                  title={help}
                  aria-pressed={workingMode === mode}
                  className={workingMode === mode ? "active" : ""}
                  onClick={() => changeWorkingMode(mode)}
                ><i className={`bi bi-${icon}`} aria-hidden="true" />{label}</button>
              ))}
          </div>
          {workingMode !== "comparison" && segmentationGroupId && (cellViewUseful || displayView === "segmentation") && <label>View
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
        <aside className={`layers-panel panel${!isProfile && foldedPanels.layers ? " is-collapsed" : ""}`}>
          <PanelHeader
            title="Layers"
            meta={<AddLayerMenu expressions={project.expressions} onAdd={addLayerOf} />}
            collapse={isProfile ? undefined : { collapsed: Boolean(foldedPanels.layers), onToggle: () => foldPanel("layers") }}
          />
          {comparisonView === "type_agreement" && workingMode === "comparison" && <p>Showing derived type-agreement regions. Use Show to return to individual polygons.</p>}
          <LayerList
            order={layerStack.order}
            labelOf={layerLabel}
            render={renderLayer}
            onMove={(key, to) => setLayerStack((stack) => moveLayer(stack, key, to))}
          />
          {isProfile && <details className="project-note">
            <summary>Coordinate contract</summary>
            <p>{project.coordinate_system}</p>
            <code>{project.width.toLocaleString()} × {project.height.toLocaleString()} px</code>
          </details>}
        </aside>

        <section className="map-column">
          <div className="map-toolbar" aria-label={workingMode === "annotation" ? "Drawing tools" : "Exploration tools"}>
            {workingMode !== "annotation" ? (
              <div className="tool-group">
                {isProfile && <span className="mode-description">Inspect and navigate</span>}
                <ToolChoice label="Select" flat={isProfile} tools={[
                  { key: "single", icon: "select", label: "Single", help: "Select one feature at a time", active: !bulkSelectMode, onClick: () => setBulkSelectMode(false) },
                  { key: "multiple", icon: "bulk", label: "Multiple", help: "Select several features by tapping them", active: bulkSelectMode, onClick: () => setBulkSelectMode(!bulkSelectMode) }
                ]} />
                <ToolButton icon="focus" label="Locate" shortcut="L" help="Zoom to the selection" disabled={selections.length === 0} onClick={() => mapEditorRef.current?.zoomToSelected()} />
                {!isProfile && (project.cells ?? []).some((c) => c.available) && (
                  <ToolButton
                    icon="lasso"
                    label="Choose cells"
                    shortcut="R"
                    help="Draw around cells to choose them, here and in their embedding (Shift: add to those chosen; Alt: take them out); a click chooses one"
                    active={cellLassoMode}
                    aria-pressed={cellLassoMode}
                    onClick={() => setCellLassoMode(!cellLassoMode)}
                  />
                )}
              </div>
            ) : isProfile ? (
              <div className="tool-group profile-tools" ref={profileToolsRef}>
                <div className="profile-tool-cluster" aria-label="Selection tools">
                  <span className="profile-tool-label">Select</span>
                  <div className="profile-tool-actions">
                    <ToolButton
                      icon="select"
                      label="Single"
                      shortcut="V"
                      help="Select and edit one biological unit"
                      active={!drawMode && !lassoMode && !bulkSelectMode && !polygonOperation && !splitNucleusMode && !fillEmptyRegionType && !expandToGapMode && !combineWithMode && !vertexMode}
                      onClick={() => {
                        cancelActiveTool();
                      }}
                    />
                    <ToolButton
                      icon="bulk"
                      label="Multiple"
                      help="Select multiple cells, nuclei, empty regions, or Cellpose proposals"
                      active={bulkSelectMode}
                      aria-pressed={bulkSelectMode}
                      onClick={() => {
                        cancelActiveTool();
                        setBulkSelectMode(!bulkSelectMode);
                      }}
                    />
                    <ToolButton
                      icon="lasso"
                      label="Lasso"
                      shortcut="R"
                      help="Freehand-select fully contained cells"
                      active={lassoMode}
                      onClick={() => {
                        cancelActiveTool();
                        setLassoMode(!lassoMode);
                      }}
                    />
                  </div>
                </div>

                <div className="profile-tool-cluster" aria-label="Drawing tools">
                  <span className="profile-tool-label">Draw</span>
                  <div className="profile-tool-actions">
                    <ToolButton
                      icon="cell"
                      label="Cell"
                      shortcut="C"
                      help="Draw a new cell polygon"
                      active={annotationMode === "cell"}
                      disabled={!canEditProfile}
                      onClick={() => activateAnnotationMode("cell", false)}
                    />
                    <ToolButton
                      icon="nucleus"
                      label="Nucleus"
                      shortcut="N"
                      help="Draw a new nucleus polygon"
                      active={annotationMode === "nucleus"}
                      disabled={!canEditProfile}
                      onClick={() => activateAnnotationMode("nucleus", false)}
                    />
                    {emptyRegionTypes.length > 0 && (
                      <ToolButton
                        icon="empty"
                        label="Empty"
                        shortcut="E"
                        help="Draw a new empty-region polygon"
                        active={annotationMode === "empty"}
                        disabled={!canEditProfile}
                        onClick={() => activateAnnotationMode("empty", false)}
                      />
                    )}
                    {zoneDocument && (
                      <ToolButton
                        icon="zone"
                        label="Zone"
                        help="Draw a histological zone, then choose which zone it is in the inspector"
                        active={Boolean(drawMode === "polygon" && !annotationMode && activeGroupId === zoneGroupId)}
                        disabled={!zoneDocument.spec.editable || zoneDocument.status === "conflict"}
                        onClick={() => {
                          cancelActiveTool();
                          mapEditorRef.current?.clearSelection();
                          setActiveGroupId(zoneDocument.spec.group_id);
                          setDrawMode("polygon");
                          updateLayer(`group:${zoneDocument.spec.group_id}`, { visible: true });
                        }}
                      />
                    )}
                    {supportsTypeRegions && (
                      <ToolButton
                        icon="region"
                        label="Region"
                        help="Draw a typed area without asserting individual cell boundaries"
                        active={annotationMode === "type_region"}
                        disabled={!canEditProfile}
                        onClick={() => activateAnnotationMode("type_region", false)}
                      />
                    )}
                    <ToolButton
                      icon="freehand"
                      label="Freehand"
                      shortcut="H"
                      help="Trace new outlines, and areas to add, cut or intersect, by dragging instead of clicking each point"
                      active={drawingPreferences.freehand}
                      aria-pressed={drawingPreferences.freehand}
                      onClick={() => setDrawingPreferences((current) => ({ ...current, freehand: !current.freehand }))}
                    />
                    <ToolButton
                      icon="autoinclude"
                      label="Auto-include"
                      help={`Grow each new or grown cell over nuclei lying at least ${Math.round(drawingPreferences.includeShare * 100)}% inside it, and grow a cell over a new nucleus lying that far inside it`}
                      active={drawingPreferences.autoInclude}
                      aria-pressed={drawingPreferences.autoInclude}
                      onClick={() => setDrawingPreferences((current) => ({ ...current, autoInclude: !current.autoInclude }))}
                    />
                    <ToolButton
                      icon="autotrim"
                      label="Auto-trim"
                      shortcut="A"
                      help="Cut each new outline back where it overlaps existing cells, nuclei or empty regions; hold Shift as you finish an outline to have it eat into them instead"
                      active={drawingPreferences.autoTrim}
                      aria-pressed={drawingPreferences.autoTrim}
                      onClick={() => setDrawingPreferences((current) => ({ ...current, autoTrim: !current.autoTrim }))}
                    />
                  </div>
                </div>

                <div className="profile-tool-cluster" aria-label="Cell tools">
                  <span className="profile-tool-label">Cells</span>
                  <div className="profile-tool-actions">
                    <ToolButton
                      icon="from-nucleus"
                      label="From nucleus"
                      help="Select one standalone nucleus to create and pair a cell with the same boundary"
                      disabled={!canCreateCellFromNucleus}
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.createCellFromFocusedNucleus();
                      }}
                    />
                    <ToolButton
                      icon="include"
                      label="Include"
                      help="Expand one selected cell to include its linked or separately selected nuclei"
                      disabled={!canIncludeSelectedNuclei}
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.includeSelectedNuclei();
                      }}
                    />
                    <ToolButton
                      icon="expand"
                      label="Grow"
                      help="Select one cell to grow it outward by 5 pixels without crossing cells or empty regions"
                      disabled={!canExpandFocusedCell}
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.expandFocusedCell();
                      }}
                    />
                    <ToolButton
                      icon="grow-to"
                      label="Fill"
                      help="Select one cell, activate this tool, then click an enclosed gap touching it"
                      active={expandToGapMode}
                      disabled={!canExpandFocusedCell}
                      onClick={() => {
                        cancelActiveTool();
                        setExpandToGapMode(!expandToGapMode);
                      }}
                    />
                  </div>
                </div>

                <div className="profile-tool-cluster" aria-label="Combine tools">
                  <span className="profile-tool-label">Combine</span>
                  <div className="profile-tool-actions">
                    <ToolButton
                      icon="union"
                      label="Union"
                      shortcut="U"
                      help="With several cells or standalone nuclei selected, merge them into the focused (or first selected) cell; with one cell selected, click others to merge each into it. The cell keeps its identity and type and takes over their nuclei"
                      active={combineWithMode === "union"}
                      disabled={!combineWithMode && !canCombineSelectedCells && !canCombineWith}
                      onClick={() => combineCells("union")}
                    />
                    <ToolButton
                      icon="subtract"
                      label="Subtract"
                      shortcut="Shift+U"
                      help="With several cells or standalone nuclei selected, cut them out of the focused (or first selected) cell; with one cell selected, click others to cut each out of it"
                      active={combineWithMode === "difference"}
                      disabled={!combineWithMode && !canCombineSelectedCells && !canCombineWith}
                      onClick={() => combineCells("difference")}
                    />
                    <ToolButton
                      icon="add"
                      label="Add"
                      shortcut="D"
                      help="Select one editable polygon, then draw an area to add to it"
                      active={polygonOperation === "union"}
                      disabled={!selectedEditablePolygon}
                      onClick={() => toggleProfilePolygonOperation("union")}
                    />
                    <ToolButton
                      icon="cut"
                      label="Cut"
                      shortcut="Shift+D"
                      help="Select one editable polygon, then draw an area to cut out of it"
                      active={polygonOperation === "difference"}
                      disabled={!selectedEditablePolygon}
                      onClick={() => toggleProfilePolygonOperation("difference")}
                    />
                    <ToolButton
                      icon="intersect"
                      label="Intersect"
                      shortcut="I"
                      help="Select one editable polygon, then draw an area whose overlap should be kept"
                      active={polygonOperation === "intersection"}
                      disabled={!selectedEditablePolygon}
                      onClick={() => toggleProfilePolygonOperation("intersection")}
                    />
                  </div>
                </div>

                <div className="profile-tool-cluster" aria-label="Polygon tools">
                  <span className="profile-tool-label">Shape</span>
                  <div className="profile-tool-actions">
                    {emptyRegionTypes.length > 0 && (
                      <ToolButton
                        icon="fill"
                        label="Fill gap"
                        shortcut="F"
                        help="Click a completely enclosed gap to create an empty region"
                        active={Boolean(fillEmptyRegionType)}
                        disabled={!canEditProfile || !emptyRegionType}
                        onClick={() => {
                          cancelActiveTool();
                          setFillEmptyRegionType(fillEmptyRegionType ? null : emptyRegionType);
                        }}
                      />
                    )}
                    <ToolButton
                      icon="trim"
                      label="Trim"
                      shortcut="X"
                      help="Select one cell, nucleus, empty region, or type region to trim overlaps with other editable boundaries (an empty or type region also gives way to type regions); a nucleus, or a cell's own nuclei, is also cut back to lie inside its cell"
                      disabled={!canRemoveFocusedOverlaps}
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.removeFocusedOverlaps();
                      }}
                    />
                    <ToolButton
                      icon="split"
                      label="Split"
                      shortcut="S"
                      help="Select one cell or nucleus, then draw staged cut paths"
                      active={splitNucleusMode}
                      disabled={!selectedSplittableBoundary}
                      onClick={() => {
                        cancelActiveTool();
                        setSplitNucleusMode(!splitNucleusMode);
                      }}
                    />
                    <ToolButton
                      icon="by-cells"
                      label="By cells"
                      help="Select one nucleus that lies across several cells; cut it along the cell boundaries so each cell gets its own piece as its nucleus"
                      disabled={!(canEditProfile && selectedEditableNucleus && selection?.groupId === profileDocument?.spec.group_id)}
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.splitFocusedNucleusByCells();
                      }}
                    />
                    <ToolButton
                      icon="vertices"
                      label="Vertices"
                      shortcut="M"
                      help="Move, add, or remove the vertices of the selected shape"
                      active={vertexMode === "edit"}
                      onClick={() => toggleVertexMode("edit")}
                    />
                    <ToolButton
                      icon="vertex"
                      label="Delete vertex"
                      help="Select one editable polygon, then click a vertex to remove it"
                      active={vertexMode === "delete"}
                      disabled={!selectedEditablePolygon}
                      onClick={() => toggleVertexMode("delete")}
                    />
                  </div>
                </div>

                <div className="profile-tool-cluster" aria-label="History and deletion tools">
                  <span className="profile-tool-label">Edit</span>
                  <div className="profile-tool-actions">
                    <ToolButton
                      icon="delete"
                      label="Delete"
                      shortcut="Delete"
                      help="Delete the selected biological units or empty regions (Backspace also works)"
                      tone="danger"
                      disabled={editableSelectionCount === 0}
                      onClick={() => {
                        cancelActiveTool();
                        mapEditorRef.current?.deleteSelected();
                      }}
                    />
                    <ToolButton
                      icon="undo"
                      label="Undo"
                      shortcut="Ctrl+Z"
                      help="Undo the last edit (Command+Z on a Mac)"
                      disabled={!canUndo}
                      onClick={() => moveThroughHistory("undo")}
                    />
                    <ToolButton
                      icon="redo"
                      label="Redo"
                      shortcut="Ctrl+Shift+Z"
                      help="Redo the last undone edit (Command+Shift+Z on a Mac)"
                      disabled={!canRedo}
                      onClick={() => moveThroughHistory("redo")}
                    />
                  </div>
                </div>

                <div className="profile-tool-cluster" aria-label="Information tools">
                  <span className="profile-tool-label">Info</span>
                  <div className="profile-tool-actions">
                    <ToolButton
                      icon="genes"
                      label="Top genes"
                      shortcut="G"
                      help="List the genes most enriched in the selected shape"
                      disabled={!(
                        selection?.feature.geometry &&
                        ["Polygon", "MultiPolygon"].includes(selection.feature.geometry.type) &&
                        transcriptOverlay?.transcript_enrichment_url
                      )}
                      onClick={() => setCellGenesOpen(true)}
                    />
                    <Button
                      className="tool-help-button"
                      title="What each tool does"
                      onClick={(event) => {
                        // The help lists the toolbar's own buttons, so it cannot drift from them.
                        const toolbar = event.currentTarget.closest(".profile-tools");
                        setToolHelp([...toolbar?.querySelectorAll<HTMLButtonElement>(".pt-button:not(.tool-help-button)") ?? []].map((button) => ({
                          icon: button.querySelector("svg")?.outerHTML ?? "",
                          name: button.textContent?.trim() ?? "",
                          description: button.dataset.help ?? button.title,
                          shortcut: button.getAttribute("aria-keyshortcuts") ?? undefined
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
                  <ToolChoice label="Draw a cell or nucleus" tools={[
                    { key: "cell", icon: "cell", label: "Cell", shortcut: "C", help: "Draw cells with a visible nucleus; Shift+C changes the selected polygon", active: annotationMode === "cell", onClick: () => activateAnnotationMode("cell", false) },
                    { key: "nucleus", icon: "nucleus", label: "Nucleus", shortcut: "N", help: "Draw nuclei; Shift+N changes the selected polygon", active: annotationMode === "nucleus", onClick: () => activateAnnotationMode("nucleus", false) },
                    { key: "body", icon: "body", label: "No nucleus", shortcut: "B", help: "Draw cells without a visible nucleus; Shift+B changes the selected polygon", active: annotationMode === "body", onClick: () => activateAnnotationMode("body", false) }
                  ]} />
                  {defaultCellType && <span className="next-cell-type">Next: {defaultCellType}</span>}
                </div>
              )}
              <ToolChoice label="Select" tools={[
                {
                  key: "select",
                  icon: "select",
                  label: "Select",
                  shortcut: "V",
                  help: "Select and edit features",
                  active: !drawMode && !polygonOperation && !vertexMode && !bulkSelectMode && !lassoMode && !splitNucleusMode,
                  onClick: cancelActiveTool
                },
                {
                  key: "bulk",
                  icon: "bulk",
                  label: "Bulk select",
                  help: "Toggle several annotations by tapping them; Shift-click works without this mode",
                  active: bulkSelectMode,
                  onClick: () => {
                    const activate = !bulkSelectMode;
                    cancelActiveTool();
                    setBulkSelectMode(activate);
                  }
                },
                {
                  key: "lasso",
                  icon: "lasso",
                  label: "Lasso",
                  shortcut: "R",
                  help: `Draw around shapes of ${activeDocument?.spec.label ?? "the group"} to select those lying fully inside`,
                  active: lassoMode,
                  onClick: () => {
                    const activate = !lassoMode;
                    cancelActiveTool();
                    setLassoMode(activate);
                  }
                }
              ]} />
              <ToolChoice label="Draw" tools={(activeDocument?.spec.geometry_types ?? []).map((kind) => ({
                key: kind,
                icon: kind === "polygon" ? "polygon" as const : kind === "path" ? "path" as const : "point" as const,
                label: kind === "path" ? "Draw path" : `Draw ${kind}`,
                shortcut: kind === "polygon" ? "P" : undefined,
                help: `Draw a ${kind} in ${activeDocument!.spec.label}; Escape cancels`,
                disabled: !activeDocument!.spec.editable || activeDocument!.status === "conflict",
                active: drawMode === kind,
                onClick: () => {
                  const activate = drawMode !== kind;
                  cancelActiveTool();
                  setDrawMode(activate ? kind : null);
                  updateLayer(`group:${activeDocument!.spec.group_id}`, { visible: true });
                }
              }))} />
              {activeDocument?.spec.geometry_types.includes("polygon") && activeDocument.spec.editable && (
                <span className="tool-choice">
                  <ToolButton
                    icon="freehand"
                    label="Freehand"
                    shortcut="H"
                    help="Trace new outlines, and areas to add, cut or intersect, by dragging instead of clicking each point"
                    active={drawingPreferences.freehand}
                    aria-pressed={drawingPreferences.freehand}
                    onClick={() => setDrawingPreferences((current) => ({ ...current, freehand: !current.freehand }))}
                  />
                  <MenuButton
                    className="tool-choice-more"
                    label="How traced outlines are cleaned up"
                    panel={<DrawingCleanup drawing={drawingPreferences} onDrawing={setDrawingPreferences} />}
                  ><svg viewBox="0 0 8 8" aria-hidden="true"><path d="M1.5 5.5 4 3l2.5 2.5" /></svg></MenuButton>
                </span>
              )}
              <ToolChoice label="Vertices" tools={[
                {
                  key: "edit",
                  icon: "vertices",
                  label: "Edit vertices",
                  shortcut: "M",
                  help: "Move, add, or remove the vertices of the selected polygon",
                  active: vertexMode === "edit",
                  onClick: () => {
                    toggleVertexMode("edit");
                    setDrawMode(null);
                    setAnnotationMode(null);
                    setPolygonOperation(null);
                    setOperationError(null);
                    setLassoMode(false);
                    setSplitNucleusMode(false);
                  }
                },
                {
                  key: "delete",
                  icon: "vertex",
                  label: "Remove vertex",
                  help: "Select a polygon, then tap or click one of its red vertex handles",
                  active: vertexMode === "delete",
                  disabled: !selectedEditablePolygon || selectedDocument?.status === "conflict",
                  onClick: () => {
                    toggleVertexMode("delete");
                    setDrawMode(null);
                    setAnnotationMode(null);
                    setPolygonOperation(null);
                    setOperationError(null);
                    setLassoMode(false);
                    setSplitNucleusMode(false);
                  }
                }
              ]} />
            </div>
            <div className="tool-group">
              <ToolChoice label="Combine" tools={[...(["union", "difference", "intersection"] as PolygonOperation[]).map((operation) => ({
                key: operation,
                icon: operation === "intersection" ? "intersect" as const : operation === "difference" ? "subtract" as const : "union" as const,
                label: operation === "intersection" ? "Intersect" : operation === "difference" ? "Subtract" : "Union",
                help: operation === "intersection"
                  ? "Select a polygon, then draw an area whose overlap should be kept"
                  : operation === "difference"
                    ? "Select a polygon, then draw an area to cut out of it"
                    : "Select a polygon, then draw an area to add to it",
                disabled: !selectedEditablePolygon || selectedDocument?.status === "conflict",
                active: polygonOperation === operation,
                onClick: () => {
                  const activate = polygonOperation !== operation;
                  cancelActiveTool();
                  setPolygonOperation(activate ? operation : null);
                }
              })), {
                key: "split",
                icon: "split",
                label: "Split",
                shortcut: "S",
                help: "Select one polygon, then draw lines across it to cut it into pieces; ✓ or Enter applies them",
                active: splitNucleusMode,
                disabled: !selectedSplittableBoundary || selectedDocument?.status === "conflict",
                onClick: () => {
                  const activate = !splitNucleusMode;
                  cancelActiveTool();
                  setSplitNucleusMode(activate);
                }
              }]} />
            </div>
            <div className="tool-group secondary-tools">
              <ToolButton
                icon="undo"
                label="Undo"
                help="Undo the last geometry or field change (Ctrl/Command+Z)"
                disabled={!canUndo}
                onClick={() => moveThroughHistory("undo")}
              />
              <ToolButton
                icon="redo"
                label="Redo"
                help="Redo the last undone change (Ctrl/Command+Shift+Z)"
                disabled={!canRedo}
                onClick={() => moveThroughHistory("redo")}
              />
              <ToolButton
                icon="focus"
                label="Locate"
                shortcut="L"
                help="Zoom to the selection"
                disabled={selections.length === 0}
                onClick={() => mapEditorRef.current?.zoomToSelected()}
              />
              <ToolButton
                icon="delete"
                label={`Delete${editableSelectionCount > 1 ? ` ${editableSelectionCount}` : ""}`}
                help="Delete the selected annotations (Delete or Backspace)"
                tone="danger"
                disabled={editableSelectionCount === 0}
                onClick={() => mapEditorRef.current?.deleteSelected()}
              />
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
              rasterChannelStates={rasterChannelStates}
              transcriptViewStates={transcriptViewStates}
              onTranscriptStatus={(layerId, status) => setPunctaStatus((all) => ({ ...all, [layerId]: status }))}
              cellViewStates={cellViewStates}
              cellTypes={cellTypes}
              cellSelection={cellSelection}
              cellGenes={cellGenes}
              hoverCell={hoverCell}
              cellCentres={cellCentres}
              cellPicking={workingMode === "exploration"}
              cellLasso={cellLassoMode && workingMode === "exploration"}
              onCellHover={(layerId, n) => setHoverCell((current) => n === null ? (current?.layerId === layerId ? null : current) : { layerId, n })}
              onCellChoose={chooseCells}
              expressionLayers={expressionInstances}
              layerZ={mapLayerZ}
              overlayViewStates={mapOverlayViewStates}
              activeGroupId={activeGroupId}
              drawMode={drawMode}
              drawProperties={drawProperties}
              lassoMode={lassoMode}
              splitNucleusMode={splitNucleusMode}
              fillEmptyRegionType={fillEmptyRegionType}
              expandToGapMode={expandToGapMode}
              combineWithMode={combineWithMode}
              polygonOperation={polygonOperation}
              vertexMode={vertexMode}
              vertexPull={drawingPreferences.vertexPull}
              bulkSelectMode={bulkSelectMode}
              profileGroupId={project.annotation_profile?.group_id ?? null}
              zoneGroupId={zoneGroupId}
              onViewCenterChange={zoneGroupId ? setViewCenter : undefined}
              profileDisplayMode={profileDisplayMode}
              profileClassView={profileClassView}
              profileLineWeight={profileLineWeight}
              profileDrawing={drawingPreferences}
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
            {((drawMode === "polygon" && !drawingPreferences.freehand) || polygonOperation) && !splitNucleusMode && (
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
              !lassoMode && !fillEmptyRegionType && !expandToGapMode && !combineWithMode && !vertexMode && (
              <div className="map-fab-group">
                <button
                  type="button"
                  className="map-fab map-fab-pill"
                  title="Select the next cell that is untyped or Uncertain"
                  onClick={() => selectNextUntypedCell(profileDocument!)}
                ><ToolIcon name="next" />{untypedCount} to type</button>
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
                  {vertexMode === "edit" && (
                    <label className="vertex-pull-control" title="Vertices this far along the outline follow a dragged vertex; 0 moves it alone">
                      <span>Pull</span>
                      <input
                        type="range"
                        aria-label="Pull radius, in screen pixels"
                        min="0"
                        max={MAX_VERTEX_PULL}
                        step="5"
                        value={drawingPreferences.vertexPull}
                        onChange={(event) => setDrawingPreferences((current) => ({ ...current, vertexPull: Number(event.target.value) }))}
                      />
                      <output>{drawingPreferences.vertexPull ? `${drawingPreferences.vertexPull} px` : "Off"}</output>
                    </label>
                  )}
                  <Button onClick={cancelActiveTool}>Cancel <kbd>Esc</kbd></Button>
                </div>
              </div>
            )}
            <div className="map-navigation" role="group" aria-label="View">
              <button type="button" title="Zoom in" aria-label="Zoom in" onClick={() => mapEditorRef.current?.zoomBy(2)}><i className="bi bi-plus-lg" aria-hidden="true" /></button>
              <button type="button" title="Zoom out" aria-label="Zoom out" onClick={() => mapEditorRef.current?.zoomBy(0.5)}><i className="bi bi-dash-lg" aria-hidden="true" /></button>
              <button type="button" title="Whole section" aria-label="Show everything" onClick={() => mapEditorRef.current?.fitAll()}><i className="bi bi-bullseye" aria-hidden="true" /></button>
              <button
                type="button"
                title={shownBackdrop === "light" ? "Dark background" : "White background"}
                aria-label={shownBackdrop === "light" ? "Dark background" : "White background"}
                onClick={() => setBackdrop(shownBackdrop === "light" ? "dark" : "light")}
              ><i className="bi bi-circle-half" aria-hidden="true" /></button>
              {window.document.fullscreenEnabled && <FullScreenButton />}
            </div>
            <div className="coordinate-readout" ref={coordinateRef}>x --  y --</div>
            <div className="map-scale-label">full-resolution x/y</div>
          </div>
        </section>

        <aside className={`inspector-panel panel${inspectorIdle ? " is-idle" : ""}${!isProfile && foldedPanels.inspector ? " is-collapsed" : ""}`}>
          <PanelHeader
            title="Inspector"
            collapse={isProfile ? undefined : { collapsed: Boolean(foldedPanels.inspector), onToggle: () => foldPanel("inspector") }}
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
              {isProfile && <div className="inspector-footer">
                <Button disabled={selections.length === 0} onClick={() => mapEditorRef.current?.zoomToSelected()}>Locate selection</Button>
                <Button disabled={selections.length === 0} onClick={() => mapEditorRef.current?.clearSelection()}>Clear selection</Button>
              </div>}
            </>
          ) : isProfile && zoneDocument && selection?.groupId === zoneDocument.spec.group_id && selections.length === 1 ? (
            <FeatureInspector
              selection={selection}
              document={zoneDocument}
              onChange={(name, value) => mapEditorRef.current?.updateSelectedProperty(name, value)}
            />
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
              drawing={drawingPreferences}
              onDrawing={setDrawingPreferences}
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
                  {project.export_label ?? "Export reviewed"}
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

        {workingMode === "annotation" && activeDocument?.spec.editable && (activeDocument.spec.export_url || activeDocument.spec.normalize_polygons_url || canImportInitial) && (
          <div className="studio-save">
            {[exportState, normalizationState, importState].map((state, index) => state?.groupId === activeDocument.spec.group_id && (
              <div key={index} className={state.error ? "export-message error-text" : "export-message"} role="status">
                <MessageWithIds text={state.message} onShow={showAnnotation} isKnown={(id) => Boolean(documentContaining(id))} />
              </div>
            ))}
            {showingGeneratedInitial && <div className="export-message">Generated starting shapes</div>}
            <div className="studio-save-row">
              {(activeDocument.spec.normalize_polygons_url || canImportInitial) && (
                <MenuButton
                  className="studio-save-more"
                  label={`More for ${activeDocument.spec.label}`}
                  items={[
                    ...(canImportInitial ? [{
                      key: "import",
                      label: activeDocument.payload.draft_exists ? "Reset to latest H&E proposals" : "Import H&E proposals",
                      help: activeDocument.status !== "clean"
                        ? "Available once the current changes are resolved"
                        : "Replace the working geometry with the latest full-resolution H&E proposals",
                      disabled: activeDocument.status !== "clean" || importState?.pending === true,
                      onClick: () => void runInitialImport(activeDocument)
                    }] : []),
                    ...(activeDocument.spec.normalize_polygons_url ? [{
                      key: "normalize",
                      label: normalizationState?.pending ? "Normalizing..." : "Normalize draft",
                      help: activeDocument.status !== "clean"
                        ? "Available once the current draft is saved"
                        : "Clip to project bounds, retain largest components, and remove same-kind overlaps from smaller polygons",
                      disabled: activeDocument.status !== "clean" || normalizationState?.pending === true,
                      onClick: () => void runPolygonNormalization(activeDocument)
                    }] : [])
                  ]}
                ><i className="bi bi-three-dots" aria-hidden="true" /></MenuButton>
              )}
              {activeDocument.spec.export_url && (
                <Button
                  tone="primary"
                  disabled={activeDocument.status !== "clean"}
                  title={activeDocument.status !== "clean"
                    ? "Available once the current changes are kept as a draft"
                    : `Validate ${activeDocument.spec.label} and keep it as the reviewed version`}
                  onClick={() => void runExport(activeDocument)}
                >
                  <i className="bi bi-cloud-arrow-up" aria-hidden="true" />
                  {project.export_label ?? "Export reviewed"}
                </Button>
              )}
            </div>
          </div>
        )}

        {embeddingOpen && (() => {
          const spec = (project.cells ?? []).find((c) => c.layer_id === embeddingOpen.layerId);
          if (!spec) return null;
          const by = cellViewStates[spec.layer_id]?.color_by;
          const types = by ? cellTypes[`${spec.layer_id}/${by}`] ?? null : null;
          const byLabel = spec.types.find((t) => t.types_id === by)?.label;
          return (
            <EmbeddingPanel
              label={spec.label}
              embeddings={spec.embeddings}
              embeddingId={embeddingOpen.embeddingId}
              points={cellPoints[`${spec.layer_id}/${embeddingOpen.embeddingId}`] ?? null}
              colors={embeddingColors}
              chosen={cellSelection?.layerId === spec.layer_id ? cellSelection.cells : null}
              chosenCount={cellSelection?.layerId === spec.layer_id ? cellSelection.count : 0}
              hover={hoverCell?.layerId === spec.layer_id ? hoverCell.n : null}
              describe={(n) => {
                const state = cellViewStates[spec.layer_id];
                const geneData = state?.gene ? cellGenes[`${spec.layer_id}/${state.gene}`] : null;
                if (geneData) return `${geneData.gene}: ${geneData.values[n]}`;
                const code = types?.codes[n];
                const name = types && code !== undefined && code !== types.none ? types.categories[code] : null;
                return byLabel ? `${byLabel}: ${name ?? "no type"}` : `Cell ${n + 1}`;
              }}
              onEmbedding={(id) => setEmbeddingOpen({ layerId: spec.layer_id, embeddingId: id })}
              onHover={(n) => setHoverCell(n === null ? null : { layerId: spec.layer_id, n })}
              onChoose={(cells, how) => chooseCells(spec.layer_id, cells, how)}
              onClear={() => setCellSelection(null)}
              onLocate={(cells) => locateCells(spec.layer_id, cells)}
              lasso={cellLassoMode}
              onLasso={setCellLassoMode}
              onClose={() => setEmbeddingOpen(null)}
            />
          );
        })()}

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
            compactWhenClosed={!isProfile}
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
            onShow={(id) => mapEditorRef.current?.selectFeature(activeGroupSpec.group_id, id)}
            onDeleteNucleus={
              activeDocument?.spec.editable && activeDocument.status !== "conflict"
                ? (id) => mapEditorRef.current?.deleteFeature(activeGroupSpec.group_id, id)
                : undefined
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
          panel={markerPanel}
          zonePanels={zoneMarkerPanels}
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
