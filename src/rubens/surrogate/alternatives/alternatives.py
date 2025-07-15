import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Tuple, Union, Literal, Optional

# Scikit-learn imports
import sklearn.decomposition as sk_decomp
import sklearn.manifold as sk_manifold
from sklearn.linear_model import LinearRegression

# UMAP and SciPy for advanced features
try:
    import umap
except ImportError:
    print("Warning: UMAP not found. Please `pip install umap-learn` to use the UMAP model.")
    umap = None
try:
    from scipy.stats import kurtosis
except ImportError:
    print("Warning: SciPy not found. Please `pip install scipy` to use FastICA significance.")
    kurtosis = None


# ===================================================================
# 1. CONFIGURATION DATACLASSES (WITH PREPROCESSING)
# ===================================================================


@dataclass
class BaseModelConfig:
    """A base class for model configurations with preprocessing options."""

    n_dim: int = 10
    random_state: Optional[int] = 42
    # Flag to center the data (subtract the mean of each gene). Recommended for most models.
    center: bool = True
    # Flag to scale the data to unit variance for each gene.
    scale: bool = True


@dataclass
class PCAConfig(BaseModelConfig):
    type: Literal["pca"] = "pca"
    whiten: bool = False


@dataclass
class SparsePCAConfig(BaseModelConfig):
    type: Literal["sparse_pca"] = "sparse_pca"
    alpha: float = 1.0
    ridge_alpha: float = 0.01


@dataclass
class FactorAnalysisConfig(BaseModelConfig):
    type: Literal["factor_analysis"] = "factor_analysis"
    svd_method: Literal["lapack", "randomized"] = "randomized"
    tol: float = 1e-2


@dataclass
class NMFConfig(BaseModelConfig):
    """NMF requires non-negative data, so centering is disabled by default."""

    type: Literal["nmf"] = "nmf"
    center: bool = False  # Override base default
    init: Literal["random", "nndsvd", "nndsvda", "nndsvdar"] = "nndsvda"
    alpha_W: float = 0.0
    l1_ratio: float = 0.0
    max_iter: int = 500


@dataclass
class TruncatedSVDConfig(BaseModelConfig):
    type: Literal["truncated_svd"] = "truncated_svd"
    algorithm: Literal["arpack", "randomized"] = "randomized"
    n_iter: int = 5


@dataclass
class FastICAConfig(BaseModelConfig):
    type: Literal["fast_ica"] = "fast_ica"
    algorithm: Literal["parallel", "deflation"] = "parallel"
    fun: Literal["logcosh", "exp", "cube"] = "logcosh"
    whiten: Union[bool, Literal["arbitrary-variance"]] = False
    max_iter: int = 200
    tol: float = 1e-4


@dataclass
class KernelPCAConfig(BaseModelConfig):
    type: Literal["kernel_pca"] = "kernel_pca"
    kernel: Literal["linear", "poly", "rbf", "sigmoid", "cosine"] = "rbf"
    gamma: Optional[float] = None
    degree: int = 3
    estimate_loadings_via_regression: bool = True


@dataclass
class UMAPConfig(BaseModelConfig):
    type: Literal["umap"] = "umap"
    n_neighbors: int = 15
    min_dist: float = 0.1
    metric: str = "euclidean"
    estimate_loadings_via_regression: bool = True


ModelConfigType = Union[
    PCAConfig,
    SparsePCAConfig,
    FactorAnalysisConfig,
    NMFConfig,
    TruncatedSVDConfig,
    FastICAConfig,
    KernelPCAConfig,
    UMAPConfig,
]


CONFIG_MAP = {
    "pca": PCAConfig,
    "sparse_pca": SparsePCAConfig,
    "factor_analysis": FactorAnalysisConfig,
    "nmf": NMFConfig,
    "truncated_svd": TruncatedSVDConfig,
    "fast_ica": FastICAConfig,
    "kernel_pca": KernelPCAConfig,
    "umap": UMAPConfig,
}

from rubens.simulate.process import ProcessConfig


@dataclass
class AlternativeApplyConfig:
    model: ModelConfigType = field(
        default_factory=PCAConfig, metadata={"dynamic_class_map": CONFIG_MAP, "type_key": "type"}
    )
    process: ProcessConfig = field(default_factory=ProcessConfig)
    output_folder: str = "alternativesurrogates/test"


# ===================================================================
# 2. THE MODEL IMPLEMENTATION (WITH PREPROCESSING)
# ===================================================================


class SklearnDimensionalityReducer:
    MODEL_MAP = {
        "pca": sk_decomp.PCA,
        "sparse_pca": sk_decomp.SparsePCA,
        "factor_analysis": sk_decomp.FactorAnalysis,
        "nmf": sk_decomp.NMF,
        "truncated_svd": sk_decomp.TruncatedSVD,
        "fast_ica": sk_decomp.FastICA,
        "kernel_pca": sk_decomp.KernelPCA,
        "umap": umap.UMAP if umap else None,
    }

    def __init__(self, config: ModelConfigType):
        self.config = config
        self.model_class = self.MODEL_MAP.get(config.type)
        if self.model_class is None:
            raise ImportError(f"Model {config.type} is not available. Check installations.")
        self.model_kwargs = self._get_model_kwargs()
        print(
            f"Initialized Reducer with model: {self.model_class.__name__}, "
            f"n_dim: {self.config.n_dim}, kwargs: {self.model_kwargs}"
        )

    def _get_model_kwargs(self) -> Dict[str, Any]:
        kwargs = asdict(self.config)
        for key in ["type", "n_dim", "center", "scale", "estimate_loadings_via_regression"]:
            kwargs.pop(key, None)
        if "random_state" in kwargs and kwargs["random_state"] is None:
            kwargs.pop("random_state")
        return kwargs

    def _calculate_projection_variance_ratio(
        self, X: np.ndarray, components: np.ndarray
    ) -> np.ndarray:
        total_variance = np.var(X, ddof=1).sum()  # Use total variance of the (preprocessed) data
        if total_variance == 0:
            return np.zeros(components.shape[0])
        projected_vars = (components @ X.T).var(axis=1, ddof=1)
        return projected_vars / total_variance

    def fit_transform(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not isinstance(X, np.ndarray) or X.ndim != 3:
            raise ValueError(f"Input must be a 3D NumPy array (batch, cell, gene).")

        batch_size = X.shape[0]
        all_cell_embed, all_gene_load, all_comp_sig = [], [], []

        for i in range(batch_size):
            # --- 1. Preprocessing ---
            X_batch = X[i, :, :].copy()  # Work on a copy

            # NMF requires non-negative data, so centering is not allowed.
            if self.config.type == "nmf" and self.config.center:
                raise ValueError(
                    "NMF requires non-negative data. Please set center=False in NMFConfig."
                )

            if self.config.center:
                X_batch -= X_batch.mean(axis=0, keepdims=True)

            if self.config.scale:
                std_devs = X_batch.std(axis=0, keepdims=True)
                std_devs[std_devs == 0] = 1.0  # Avoid division by zero for constant features
                X_batch /= std_devs

            # --- 2. Model Fitting ---
            model = self.model_class(n_components=self.config.n_dim, **self.model_kwargs)
            cell_embeddings = model.fit_transform(X_batch)

            # --- 3. Get Gene Loadings ---
            if hasattr(model, "components_"):
                gene_loadings = model.components_.T
            elif getattr(self.config, "estimate_loadings_via_regression", False):
                reg = LinearRegression().fit(cell_embeddings, X_batch)
                gene_loadings = reg.coef_.T
            else:
                raise AttributeError(f"Could not determine gene loadings for {self.config.type}.")

            # --- 4. Get Component Significance ---
            significance = np.full(self.config.n_dim, np.nan)

            if self.config.type in ["pca", "truncated_svd"]:
                significance = model.explained_variance_ratio_
            elif self.config.type == "kernel_pca" and hasattr(model, "lambdas_"):
                eigenvalues = model.lambdas_
                significance = eigenvalues / eigenvalues.sum()
            elif self.config.type == "fast_ica" and kurtosis:
                significance = kurtosis(cell_embeddings, axis=0)
            elif self.config.type in ["sparse_pca", "factor_analysis", "nmf"]:
                # Pass the PREPROCESSED data to the variance calculation
                significance = self._calculate_projection_variance_ratio(X_batch, model.components_)

            all_cell_embed.append(cell_embeddings)
            all_gene_load.append(gene_loadings)
            all_comp_sig.append(significance)

        return (
            np.stack(all_cell_embed, axis=0).transpose(0, 2, 1)[
                ..., None
            ],  # (batch, process, cell)
            np.stack(all_gene_load, axis=0).transpose(0, 2, 1)[..., None],  # (batch, process, gene)
            np.stack(all_comp_sig, axis=0),
        )


# ===================================================================
# 3. DEMONSTRATION
# ===================================================================

if __name__ == "__main__":
    BATCH_SIZE, N_CELLS, N_GENES = 2, 200, 1000
    # Create non-centered data to properly test the preprocessing steps
    raw_data = np.random.rand(BATCH_SIZE, N_CELLS, N_GENES) * 10 + 5
    print(f"Input data is a {type(raw_data)} with shape {raw_data.shape}\n")

    configs_to_test = [
        PCAConfig(n_dim=10, center=True, scale=True),  # Test with full preprocessing
        SparsePCAConfig(n_dim=10, center=True, scale=False),  # Default preprocessing
        FastICAConfig(n_dim=10, center=True),
        NMFConfig(n_dim=10, center=False),  # Explicitly disable centering for NMF
        UMAPConfig(n_dim=10, center=True),
    ]

    for config in configs_to_test:
        print("-" * 60)
        print(f"Testing Model: {config.type.upper()}")

        # For NMF, ensure data is non-negative
        test_data = raw_data.copy()
        if config.type == "nmf" and test_data.min() < 0:
            print("  Adjusting data for NMF to be non-negative.")
            test_data -= test_data.min()

        model_runner = SklearnDimensionalityReducer(config=config)
        cells, genes, significance = model_runner.fit_transform(test_data)

        print(f"  Output cell embeddings:     {cells.shape}")
        print(f"  Output gene loadings:       {genes.shape}")
        print(f"  Output significance scores: {significance.shape}")

        first_batch_sig = significance[0]
        # Sort and display, handling potential NaNs from UMAP
        if not np.all(np.isnan(first_batch_sig)):
            sorted_indices = np.argsort(-first_batch_sig[~np.isnan(first_batch_sig)])
            sorted_sig = first_batch_sig[sorted_indices]
            print(f"  Significance (1st batch, sorted): {np.round(sorted_sig, 3)}")
        else:
            print(f"  Significance (1st batch): {first_batch_sig}")

        assert cells.shape == (BATCH_SIZE, N_CELLS, config.n_dim)
        assert genes.shape == (BATCH_SIZE, N_GENES, config.n_dim)
        assert significance.shape == (BATCH_SIZE, config.n_dim)
        print(f"✅ {config.type.upper()} test successful!\n")
