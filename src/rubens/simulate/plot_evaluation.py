import textwrap
from typing import List, Optional, Union

import matplotlib as mpl
import numpy as np
import pandas as pd
import polyptich as pp  # Assuming 'pp' is the alias for the proplot library
import torch

# ==============================================================================
# Data Type Conversion Utilities
# ==============================================================================

def _to_numpy(data: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Safely convert a PyTorch Tensor or NumPy array to a NumPy array."""
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    return np.asarray(data)

def _sigmoid_to_numpy(data: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Apply sigmoid and convert to a NumPy array, regardless of input type."""
    if isinstance(data, torch.Tensor):
        return torch.sigmoid(data).detach().cpu().numpy()
    # NumPy equivalent of sigmoid
    return 1 / (1 + np.exp(-np.asarray(data)))

# ==============================================================================
# Helper functions for individual plots
# ==============================================================================

def _plot_loss_bars(ax, eval_row, loss_columns, max_loss):
    """Plots the normalized loss bars."""
    losses_values = eval_row[loss_columns]
    normalized_losses = losses_values / max_loss
    loss_labels = ["z", "a", "p"]
    colors = [mpl.colormaps["Blues"](200), mpl.colormaps["Reds"](200), mpl.colormaps["Greens"](200)]

    ax.bar(loss_labels, normalized_losses, color=colors, width=0.95)
    ax.set_ylim(1.05, 0)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=9, length=0)
    ax.spines["top"].set_linewidth(0.5)

    wrapped_label = "\n".join(textwrap.wrap(str(eval_row["label"]), width=10))
    ax.set_title(wrapped_label, fontsize=6, pad=3)

def _plot_cost_matrix(ax, cost_matrix, matchings):
    """Plots the cost matrix and highlights the selected matches."""
    ax.matshow(_to_numpy(cost_matrix).T, cmap="Greens_r", aspect="auto")
    ax.scatter(matchings, np.arange(len(matchings)), color="white", edgecolor="black", s=20, lw=0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(-0.5, cost_matrix.shape[1] - 0.5)

def _plot_matching_probabilities(ax, p_row, matchings):
    """Plots the ground truth matching (P) vs. predicted probabilities (p)."""
    plotdata = pd.DataFrame({
        "P": np.isin(np.arange(len(_to_numpy(p_row))), matchings).astype(int),
        "p": _sigmoid_to_numpy(p_row),
    })
    ax.matshow(plotdata.T, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])

def _plot_attribute_predictions(ax, A_row_i, a_row_matched):
    """Plots ground truth attributes (A) vs. predicted attributes (a)."""
    plotdata = np.stack([
        _to_numpy(A_row_i),
        _sigmoid_to_numpy(a_row_matched),
    ])
    ax.matshow(plotdata, cmap="Reds", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])

def _plot_feature_scatter(ax, z_row_matched, Z_row_i, Z_weight_row_i=None):
    """Plots a scatter of predicted features (z) vs. ground truth (Z)."""
    plotdata = pd.DataFrame({
        "z": _to_numpy(z_row_matched),
        "Z": _to_numpy(Z_row_i),
    })
    
    alpha = 1.0
    if Z_weight_row_i is not None:
        weights = _to_numpy(Z_weight_row_i)
        alpha = np.minimum(weights + 0.1, 1)

    ax.scatter(plotdata["Z"], plotdata["z"], alpha=alpha, s=2, lw=0)
    ax.set_xticks([])
    ax.set_yticks([])

# ==============================================================================
# Main plotting function
# ==============================================================================

DataType = Union[torch.Tensor, np.ndarray]

def plot_evaluation(
    evaluation_df: pd.DataFrame,
    P: DataType,
    A: DataType,
    Z: DataType,
    p: DataType,
    a: DataType,
    z: DataType,
    Z_weight: Optional[DataType] = None,
    loss_columns: List[str] = ["loss_z_attr", "loss_a_attr", "loss_class"],
    max_loss: float = 0.5,
    fig_padding: tuple = (0.02, 0.1),
) -> pp.grid.Figure:
    """
    Creates a detailed grid figure visualizing model predictions against ground truth.

    Accepts both PyTorch Tensors and NumPy arrays as input for data arguments.

    Args:
        evaluation_df (pd.DataFrame): DataFrame with eval results ('label', 'matchings', 'cost').
        P (DataType): Ground truth selection tensor/array. Shape: (n_samples, n_items).
        Z (DataType): Ground truth feature tensor/array. Shape: (n_samples, n_selected, n_features).
        p (DataType): Model's raw predictions for item selection (logits).
        a (DataType): Model's raw predictions for attributes (logits).
        z (DataType): Model's predicted features.
        A (DataType): Ground truth attribute tensor/array.
        Z_weight (Optional[DataType], optional): Weights for ground truth features. If None,
            scatter plot points will be fully opaque. Defaults to None.
        loss_columns (List[str], optional): Names of loss columns in `evaluation_df`.
        max_loss (float, optional): Max loss for normalizing the loss bar chart. Defaults to 0.5.
        fig_padding (tuple, optional): (width, height) padding for the main figure grid.

    Returns:
        pp.grid.Figure: The generated proplot Figure object.
    """
    fig = pp.grid.Figure(pp.grid.Grid(padding_width=fig_padding[0], padding_height=fig_padding[1]))

    if "label" not in evaluation_df.columns:
        evaluation_df["label"] = evaluation_df.index.astype(str)

    for ix, eval_row in evaluation_df.iterrows():
        P_row = P[ix]
        num_selected = int(np.sum(_to_numpy(P_row)))

        if num_selected == 0:
            continue

        grid = fig.main.add_right(pp.grid.Grid(padding_width=0.0, padding_height=0.0))
        
        # Plot 1: Loss Bars
        ax = grid.add_under(pp.grid.Panel((0.5, 0.2)))
        _plot_loss_bars(ax, eval_row, loss_columns, max_loss)

        # Plot 2: Cost Matrix
        cost_mask = _to_numpy(P_row).astype(bool)
        cost = eval_row["cost"][:, cost_mask]
        matchings = eval_row["matchings"][:num_selected]
        ax = grid.add_under(pp.grid.Panel((0.5, 0.5)))
        _plot_cost_matrix(ax, cost, matchings)

        # Plot 3: Matching Probabilities
        ax = grid.add_under(pp.grid.Panel((0.5, 0.2)))
        _plot_matching_probabilities(ax, p[ix], matchings)

        # Plots 4 & 5: Loop through each matched item
        for i in range(num_selected):
            if i >= len(matchings):
                continue

            matched_idx = matchings[i]
            
            # Plot 4: Attribute Predictions (A vs a)
            ax = grid.add_under(pp.grid.Panel((0.5, 0.2)))
            _plot_attribute_predictions(ax, A[ix][i], a[ix][matched_idx])
            
            # Plot 5: Feature Scatter (Z vs z)
            Z_weight_row_i = Z_weight[ix][i] if Z_weight is not None else None
            ax = grid.add_under(pp.grid.Panel((0.5, 0.5)))
            _plot_feature_scatter(ax, z[ix][matched_idx], Z[ix][i], Z_weight_row_i)

    return fig
