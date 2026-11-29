from importlib import import_module

_MODULES = {
    "acquisition",
    "annotations",
    "archives",
    "expression_cache",
    "plot",
    "pyramid",
    "qupath",
    "spatial_histology",
    "spatial_mosaic",
    "spatial_report",
    "visium_hd",
}

_EXPORTS: dict[str, tuple[str, str | None]] = {
    "plot": (".plot", None),
    "DownloadSpec": (".acquisition", "DownloadSpec"),
    "acquire_downloads": (".acquisition", "acquire_downloads"),
    "file_md5": (".acquisition", "file_md5"),
    "verify_download": (".acquisition", "verify_download"),
    "Annotation": (".annotations", "Annotation"),
    "AnnotationField": (".annotations", "AnnotationField"),
    "AnnotationSession": (".annotations", "AnnotationSession"),
    "PolygonAnnotation": (".annotations", "PolygonAnnotation"),
    "PolygonNormalizationResult": (".annotations", "PolygonNormalizationResult"),
    "VectorAnnotation": (".annotations", "VectorAnnotation"),
    "annotations_to_geojson": (".annotations", "annotations_to_geojson"),
    "normalize_polygon_annotations": (".annotations", "normalize_polygon_annotations"),
    "read_annotation_geojson": (".annotations", "read_annotation_geojson"),
    "read_annotations_geojson": (".annotations", "read_annotations_geojson"),
    "validate_annotations_geojson": (".annotations", "validate_annotations_geojson"),
    "write_annotation_geojson": (".annotations", "write_annotation_geojson"),
    "write_annotations_geojson": (".annotations", "write_annotations_geojson"),
    "extract_tar_gz": (".archives", "extract_tar_gz"),
    "safe_extract_tar_gz": (".archives", "safe_extract_tar_gz"),
    "build_expression_cache": (".expression_cache", "build_expression_cache"),
    "PYRAMID_MARKER": (".pyramid", "PYRAMID_MARKER"),
    "convert_regions_to_ome_ngff": (".pyramid", "convert_regions_to_ome_ngff"),
    "convert_tiff_to_ome_ngff": (".pyramid", "convert_tiff_to_ome_ngff"),
    "QuPathAnnotation": (".qupath", "QuPathAnnotation"),
    "iter_rasterized_qupath_annotations": (
        ".qupath",
        "iter_rasterized_qupath_annotations",
    ),
    "iter_rasterized_qupath_chunks": (".qupath", "iter_rasterized_qupath_chunks"),
    "rasterize_qupath_annotation": (".qupath", "rasterize_qupath_annotation"),
    "rasterize_qupath_annotations": (".qupath", "rasterize_qupath_annotations"),
    "read_qupath_geojson": (".qupath", "read_qupath_geojson"),
    "validate_qupath_geojson": (".qupath", "validate_qupath_geojson"),
    "HNEVeinRegions": (".spatial_histology", "HNEVeinRegions"),
    "detect_hne_vein_regions": (".spatial_histology", "detect_hne_vein_regions"),
    "detect_nuclear_clusters": (".spatial_histology", "detect_nuclear_clusters"),
    "distance_to_clusters": (".spatial_histology", "distance_to_clusters"),
    "stain_texture_features": (".spatial_histology", "stain_texture_features"),
    "segment_hne_lumen_pixels": (".spatial_histology", "segment_hne_lumen_pixels"),
    "SpatialMosaic": (".spatial_mosaic", "SpatialMosaic"),
    "SpatialMosaicPartition": (".spatial_mosaic", "SpatialMosaicPartition"),
    "assign_spatial_mosaic": (".spatial_mosaic", "assign_spatial_mosaic"),
    "partition_spatial_mosaic": (".spatial_mosaic", "partition_spatial_mosaic"),
    "summarize_mosaic_tiles": (".spatial_mosaic", "summarize_mosaic_tiles"),
    "compute_gene_module_scores": (".spatial_report", "compute_gene_module_scores"),
    "plot_exclusion_support": (".spatial_report", "plot_exclusion_support"),
    "plot_module_grid": (".spatial_report", "plot_module_grid"),
    "plot_mosaic_splits": (".spatial_report", "plot_mosaic_splits"),
    "plot_registered_spatial_categories": (
        ".spatial_report",
        "plot_registered_spatial_categories",
    ),
    "plot_registered_spatial_values": (
        ".spatial_report",
        "plot_registered_spatial_values",
    ),
    "plot_axis_profiles": (".spatial_report", "plot_axis_profiles"),
    "plot_spatial_regions": (".spatial_report", "plot_spatial_regions"),
    "plot_spatial_values": (".spatial_report", "plot_spatial_values"),
    "select_zoom_extent": (".spatial_report", "select_zoom_extent"),
    "align_tissue_positions": (".visium_hd", "align_tissue_positions"),
    "collapse_gene_symbols": (".visium_hd", "collapse_gene_symbols"),
    "load_visium_hd": (".visium_hd", "load_visium_hd"),
    "read_10x_h5": (".visium_hd", "read_10x_h5"),
    "read_tissue_positions": (".visium_hd", "read_tissue_positions"),
}


def __getattr__(name: str):
    if name in _MODULES:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    module = import_module(module_name, __name__)
    value = module if attribute is None else getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _MODULES | set(_EXPORTS))


__all__ = list(_EXPORTS)
