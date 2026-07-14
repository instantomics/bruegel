import scanpy as sc
import pandas as pd
import numpy as np

def get_spatial_gene_sum(adata: sc.AnnData, genes: list, layer: str = None) -> pd.Series:
    """
    Calculates the sum of counts for a list of genes for each observation (bin).

    Parameters
    ----------
    adata
        An AnnData object with spatial information.
    genes
        A list of gene symbols to sum.
    layer
        The layer in adata to use for counts. If None, adata.X is used.

    Returns
    -------
    pd.Series
        A pandas Series containing the sum of counts for the specified genes for each bin.
        The index of the Series corresponds to the observation names in adata.
    """
    var_names_to_use = []
    genes_not_found = []

    # Check for gene symbols in adata.var['symbol'] if it exists
    if 'symbol' in adata.var.columns:
        # Create a mapping from symbol to var_name
        symbol_to_var = pd.Series(adata.var.index, index=adata.var['symbol'])
        for gene in genes:
            if gene in symbol_to_var:
                var_names_to_use.append(symbol_to_var[gene])
            elif gene in adata.var.index:
                var_names_to_use.append(gene)
            elif gene in adata.obs.columns:
                var_names_to_use.append(gene)
            else:
                genes_not_found.append(gene)
    else:
        # Fallback to checking var.index directly
        for gene in genes:
            if gene in adata.var.index:
                var_names_to_use.append(gene)
            elif gene in adata.obs.columns:
                var_names_to_use.append(gene)
            else:
                genes_not_found.append(gene)

    if genes_not_found:
        print(f"Warning: The following genes were not found and will be ignored: {', '.join(genes_not_found)}")

    if not var_names_to_use:
        print("Warning: No valid genes found. Returning a series of zeros.")
        return pd.Series(0, index=adata.obs.index)

    # Get the matrix from the specified layer or .X
    df = sc.get.obs_df(adata, var_names_to_use)
    summed_counts = np.asarray(df.values.sum(axis=1)).flatten()

    return pd.Series(summed_counts, index=adata.obs.index)


def get_spatial_count_matrix(adata: sc.AnnData, genes: list, layer: str = None) -> np.ndarray:
    """
    Creates a 2D spatial matrix of summed gene counts.

    This function calculates the sum of counts for a list of genes for each bin
    and arranges them into a 2D matrix based on their spatial coordinates
    stored in `adata.obsm['spatial']`.

    Parameters
    ----------
    adata
        An AnnData object with spatial information. `adata.obsm['spatial']` is
        expected to contain the grid coordinates.
    genes
        A list of gene symbols to sum.
    layer
        The layer in adata to use for counts. If None, adata.X is used.

    Returns
    -------
    np.ndarray
        A 2D numpy array where rows correspond to the y-axis and columns to
        the x-axis of the spatial grid. Unoccupied grid positions will have a
        value of 0.
    """
    # 1. Get the summed gene counts for each bin
    summed_counts = get_spatial_gene_sum(adata, genes, layer)

    # 2. Get spatial coordinates
    if 'spatial' not in adata.obsm:
        raise ValueError("`adata.obsm['spatial']` not found. This function requires spatial grid coordinates.")
    
    coords = pd.DataFrame(adata.obsm['spatial'], index=adata.obs.index, columns=['y', 'x'])

    # 3. Combine counts and coordinates
    data_df = coords.join(summed_counts.rename('counts'))

    # 4. Determine the dimensions of the output matrix
    min_y, max_y = int(coords['y'].min()), int(coords['y'].max())
    min_x, max_x = int(coords['x'].min()), int(coords['x'].max())

    height = max_y - min_y + 1
    width = max_x - min_x + 1

    # 5. Create and populate the matrix
    matrix = np.zeros((height, width))
    
    # Shift coordinates to be 0-indexed for matrix placement
    y_indices = (data_df['y'] - min_y).astype(int)
    x_indices = (data_df['x'] - min_x).astype(int)
    
    matrix[y_indices, x_indices] = data_df['counts']

    return matrix


def get_spatial_mask_from_polygons(adata: sc.AnnData, polygons: list, image_id: str = 'fullres', spot_to_pixel: str = None) -> np.ndarray:
    """
    Creates a boolean 2D spatial matrix indicating which bins are inside a list of polygons.
    This function uses a rasterization approach for performance.

    Parameters
    ----------
    adata
        An AnnData object with spatial information.
    polygons
        A list of shapely Polygon objects in micrometer coordinates.
    image_id
        The key for the spatial image in `adata.uns['spatial']`.
    spot_to_pixel
        The key in `adata.obsm` for spot coordinates in pixel space. If None, it's inferred.

    Returns
    -------
    np.ndarray
        A 2D boolean numpy array where True indicates a bin is inside (or partially inside)
        one of the polygons.
    """
    try:
        import rasterio.features
        import rasterio.transform
        import shapely.geometry
        from sklearn.linear_model import LinearRegression
    except ImportError:
        raise ImportError("This function requires shapely, rasterio, and scikit-learn. Please install them: pip install shapely rasterio scikit-learn")

    # 1. Get spatial grid coordinates and dimensions
    if 'spatial' not in adata.obsm:
        raise ValueError("`adata.obsm['spatial']` not found. This function requires spatial grid coordinates.")
    
    coords = pd.DataFrame(adata.obsm['spatial'], columns=['y', 'x'])
    min_y, max_y = int(coords['y'].min()), int(coords['y'].max())
    min_x, max_x = int(coords['x'].min()), int(coords['x'].max())
    
    height = max_y - min_y + 1
    width = max_x - min_x + 1

    # 2. Determine the affine transform from grid indices to micrometer coordinates
    image = adata.uns["spatial"]["images"][image_id]
    if spot_to_pixel is None:
        spot_to_pixel = image.get("spot_to_pixel", "image")
    
    spot_micrometer_coords = adata.obsm[spot_to_pixel] * image["scale"] * image["microns_per_pixel"]
    
    # Fit a linear model to find the relationship between grid and micrometer coordinates
    # adata.obsm['spatial'] is (y, x) while spot_micrometer_coords is (x, y)
    reg_x = LinearRegression().fit(coords[['x']], spot_micrometer_coords[:, 0])
    reg_y = LinearRegression().fit(coords[['y']], spot_micrometer_coords[:, 1])

    # The slope is the pixel size in micrometers
    pixel_size_x = reg_x.coef_[0]
    pixel_size_y = reg_y.coef_[0]

    # The intercept gives us the coordinate of grid cell 0.
    # We need the coordinate of the top-left corner of the top-left cell of our matrix (min_x, min_y).
    # The origin for the transform is the corner, not the center.
    radius_x = pixel_size_x / 2.0
    radius_y = pixel_size_y / 2.0
    
    origin_x = reg_x.predict([[min_x]])[0] - radius_x
    origin_y = reg_y.predict([[min_y]])[0] - radius_y

    # Create the affine transform for rasterio
    transform = rasterio.transform.Affine(pixel_size_x, 0, origin_x, 0, pixel_size_y, origin_y)

    # 3. Rasterize the polygons
    shapes = [shapely.geometry.mapping(p) for p in polygons if p.is_valid]
    
    if not shapes:
        print("Warning: No valid polygons provided. Returning an empty mask.")
        return np.zeros((height, width), dtype=bool)

    mask_matrix = rasterio.features.rasterize(
        shapes=shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        default_value=1,
        dtype=np.uint8,
    ).astype(bool)

    return mask_matrix


def get_micrometer_coords_from_matrix_idx(adata: sc.AnnData, y_idx: int, x_idx: int, image_id: str = 'fullres', spot_to_pixel: str = None) -> tuple:
    """
    Converts a matrix index (row, col) back to micrometer coordinates.
    This function uses a linear model to infer coordinates, so it works even
    if no spot is present at the given index.

    Parameters
    ----------
    adata
        An AnnData object with spatial information.
    y_idx, x_idx
        The row and column index in the spatial matrix.
    image_id
        The key for the spatial image in `adata.uns['spatial']`.
    spot_to_pixel
        The key in `adata.obsm` for spot coordinates in pixel space.

    Returns
    -------
    tuple
        A tuple (x, y) of the center of the bin in micrometer coordinates.
    """
    try:
        from sklearn.linear_model import LinearRegression
    except ImportError:
        raise ImportError("This function requires scikit-learn. Please install it: pip install scikit-learn")

    if 'spatial' not in adata.obsm:
        raise ValueError("`adata.obsm['spatial']` not found.")
        
    grid_coords = pd.DataFrame(adata.obsm['spatial'], columns=['y', 'x'])
    
    # Get micrometer coordinates for all spots
    image = adata.uns["spatial"]["images"][image_id]
    if spot_to_pixel is None:
        spot_to_pixel = image.get("spot_to_pixel", "image")
    spot_micrometer_coords = adata.obsm[spot_to_pixel] * image["scale"] * image["microns_per_pixel"]

    # Use a subset of spots to fit the model
    grid_coords_subset = grid_coords.iloc[:10]
    spot_micrometer_coords_subset = spot_micrometer_coords[:10]

    # Fit a linear model to find the relationship between grid and micrometer coordinates
    # grid 'x' maps to micrometer 'x' (coord 0), grid 'y' maps to micrometer 'y' (coord 1)
    reg_x = LinearRegression().fit(grid_coords_subset[['x']], spot_micrometer_coords_subset[:, 0])
    reg_y = LinearRegression().fit(grid_coords_subset[['y']], spot_micrometer_coords_subset[:, 1])

    # Convert matrix index to original grid coordinates
    min_y, min_x = int(grid_coords['y'].min()), int(grid_coords['x'].min())
    grid_y, grid_x = y_idx + min_y, x_idx + min_x
    
    # Predict the micrometer coordinates using the fitted model
    micrometer_x = reg_x.predict([[grid_x]])[0]
    micrometer_y = reg_y.predict([[grid_y]])[0]
    
    return (micrometer_x, micrometer_y)
