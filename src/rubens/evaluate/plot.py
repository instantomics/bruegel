import torch
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import polyptich as pp
import textwrap
from typing import Dict, Any

# =============================================================================
# Helper Plotting Functions
# =============================================================================

def plot_loss_bars(ax: mpl.axes.Axes, losses: pd.Series, max_losses: pd.Series, label: str):
    """Plots a bar chart of normalized sample losses."""
    normalized_losses = losses / max_losses
    loss_labels = ["Z", "A", "P"]
    colors = [mpl.colormaps["Blues"](0.7), mpl.colormaps["Reds"](0.7), mpl.colormaps["Greens"](0.7)]

    ax.bar(loss_labels, normalized_losses, color=colors, width=0.95)
    
    # Style the plot for clarity
    ax.set_ylim(0, 1.05)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=9, length=0)
    
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_linewidth(1.2)
    
    wrapped_label = "\n".join(textwrap.wrap(str(label), width=15))
    ax.set_title(wrapped_label, fontsize=8, pad=3)

def plot_cost_matrix(ax: mpl.axes.Axes, cost: np.ndarray, matchings: np.ndarray, n_gt: int):
    """Plots the cost matrix and highlights the optimal matching."""
    ax.matshow(cost.T, cmap="Greens_r", aspect="auto")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(-0.5, n_gt - 0.5)

    # Add rectangles for matched items
    for i, match_col in enumerate(matchings):
        rect = mpl.patches.Rectangle(
            (match_col - 0.5, i - 0.5), 1, 1,
            fill=False, edgecolor="red", lw=0.5
        )
        # Add a white outline to make the red line more visible
        rect.set_path_effects([
            mpl.patheffects.Stroke(linewidth=1.5, foreground="white"),
            mpl.patheffects.Stroke(linewidth=0.5, foreground="black")
        ])
        ax.add_patch(rect)

def plot_attribute_comparison(ax: mpl.axes.Axes, A_gt_obj: np.ndarray, a_pred_obj: np.ndarray):
    """Plots a side-by-side matrix of ground truth vs predicted attributes for one object."""
    plotdata = np.stack([A_gt_obj[..., 0], a_pred_obj[..., 0]])
    ax.matshow(plotdata, cmap="Reds", aspect="auto", vmin=0)
    ax.set_xticks([])
    ax.set_yticks([])

def plot_embedding_scatter(ax: mpl.axes.Axes, Z_gt_obj: np.ndarray, z_pred_obj: np.ndarray, loss_value: float):
    """Plots a scatter of ground truth vs predicted embeddings for one object."""
    plotdata = pd.DataFrame({"Z_gt": Z_gt_obj[..., 0], "z_pred": z_pred_obj[..., 0]})
    ax.scatter(plotdata["Z_gt"], plotdata["z_pred"], s=10)
    ax.set_xticks([])
    ax.set_yticks([])
    pp.annot.annotate_corner(ax, f"{loss_value:.2f}", fontsize=8, color="black")
    
def plot_probability_comparison(ax: mpl.axes.Axes, P_gt: np.ndarray, p_pred: np.ndarray):
    """Plots ground truth vs predicted probabilities for all matched objects."""
    plotdata = pd.DataFrame({"P_gt": P_gt, "p_pred": p_pred})
    ax.matshow(plotdata, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_probability_all(ax: mpl.axes.Axes, p_pred: np.ndarray):
    """Plots ground truth vs predicted probabilities for all matched objects."""
    plotdata = pd.DataFrame({"p_pred": p_pred}).T
    ax.matshow(plotdata, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])

# =============================================================================
# Main Plotting Function for a Single Sample
# =============================================================================

def plot_sample_evaluation(
    grid: pp.grid.Grid,
    evaluation_row: pd.Series,
    P_sample: torch.Tensor,
    Z_sample: torch.Tensor,
    A_sample: torch.Tensor,
    p_sample: torch.Tensor,
    z_sample: torch.Tensor,
    a_sample: torch.Tensor,
    max_losses: pd.Series,
):
    """
    Creates a detailed grid of plots for a single sample's evaluation results.

    Args:
        grid: The polyptich grid object to draw on.
        evaluation_row: A row from the evaluation DataFrame for one sample.
        P_sample, Z_sample, A_sample: Ground truth tensors for the sample.
        p_sample, z_sample, a_sample: Prediction tensors for the sample.
        max_losses: A Series containing the max loss value for each loss type.
    """
    n_gt = int((P_sample[..., 0] > 0).sum().item())
    if n_gt == 0:
        return  # Skip samples with no ground truth objects

    # --- Extract data for this sample from the evaluation row ---
    matchings = evaluation_row["matchings"][:n_gt]
    cost = evaluation_row["cost"]
    loss_columns = ["loss_z", "loss_a", "loss_p"]
    sample_losses = evaluation_row[loss_columns]
    
    # Create a new vertical grid for this sample to keep plots aligned
    sample_grid = grid.add_right(pp.grid.Grid(padding_width=0.0, padding_height=0.0))

    # --- Plot 1: Loss Summary Bar Chart ---
    ax_loss = sample_grid.add_under(pp.grid.Panel((0.5, 0.2)))
    plot_loss_bars(ax_loss, sample_losses, max_losses, evaluation_row["label"])

    # --- Plot 2: Cost Matrix with Matches ---
    ax_cost = sample_grid.add_under(pp.grid.Panel((0.5, 0.5)))
    plot_cost_matrix(ax_cost, cost, matchings, n_gt)
    
    # --- Plot 3: Probability Comparison (GT vs Pred) ---
    ax_prob = sample_grid.add_right(pp.grid.Panel((0.2, 0.5)), row=ax_cost)
    P_gt_matched = P_sample[:n_gt, 0].detach().cpu().numpy()
    p_pred_matched = p_sample[matchings, 0].detach().cpu().numpy()
    plot_probability_comparison(ax_prob, P_gt_matched, p_pred_matched)

    ax_prob = sample_grid.add_under(pp.grid.Panel((0.5, 0.1)))
    plot_probability_all(ax_prob, p_sample[:, 0].detach().cpu().numpy())

    # --- Plots 4 & 5: Per-Object Attribute and Embedding Plots ---
    # This loop iterates through the ground truth objects for the sample
    for i in range(n_gt):
        if i >= len(matchings): continue # Safety check
        matched_pred_idx = matchings[i]

        # Plot 4a: Attribute comparison (A vs a)
        ax_attr = sample_grid.add_under(pp.grid.Panel((0.5, 0.2)))
        plot_attribute_comparison(
            ax=ax_attr,
            A_gt_obj=A_sample[i].detach().cpu().numpy(),
            a_pred_obj=a_sample[matched_pred_idx].detach().cpu().numpy()
        )

        # Plot 4b: Embedding scatter plot (Z vs z)
        ax_embed = sample_grid.add_under(pp.grid.Panel((0.5, 0.5)))
        loss_z_obj = evaluation_row["loss_z_per_process"][i]
        plot_embedding_scatter(
            ax=ax_embed,
            Z_gt_obj=Z_sample[i].detach().cpu().numpy(),
            z_pred_obj=z_sample[matched_pred_idx].detach().cpu().numpy(),
            loss_value=loss_z_obj
        )

def plot_evaluation(
    evaluation: pd.DataFrame,
    sample,
    p: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor
):
    """
    Main function to plot the evaluation results for all samples.

    Args:
        evaluation: DataFrame containing evaluation results.
        P, Z, A: Ground truth tensors for the samples.
        p, z, a: Prediction tensors for the samples.
    """
    # Prepare the main figure
    fig = pp.grid.Figure(pp.grid.Grid(padding_width=0.02, padding_height=0.1))

    if "label" not in evaluation.columns:
        evaluation["label"] = evaluation.index.astype(str)
    
    # Loop through each sample in the evaluation DataFrame
    for ix, evaluation_row in evaluation.iterrows():
        plot_sample_evaluation(
            grid=fig.main,
            evaluation_row=evaluation_row,
            P_sample=sample.P[ix], Z_sample=sample.Z[ix], A_sample=sample.A[ix],
            p_sample=p[ix], z_sample=z[ix], a_sample=a[ix],
            max_losses=evaluation[["loss_z", "loss_a", "loss_p"]].max(0)
        )
    
    return fig


# =============================================================================
# Main Execution Script
# =============================================================================
# This is how you would use the new functions.
# You need to provide your 'sample' object and the 'evaluation' DataFrame.

# Assume 'sample' and 'evaluation' are pre-loaded as in your original script
# For demonstration, I will create dummy data.
def create_dummy_data(n_samples=5, n_queries=10, n_cells=50, n_attrs=4):
    sample = type('Sample', (), {})() # Empty object
    sample.P = torch.rand(n_samples, n_queries, 1)
    sample.P[sample.P < 0.7] = 0 # Make some inactive
    sample.Z = torch.randn(n_samples, n_queries, n_cells, 1)
    sample.A = torch.rand(n_samples, n_queries, n_attrs, 1)
    
    p = torch.rand(n_samples, n_queries, 1)
    z = torch.randn(n_samples, n_queries, n_cells, 1)
    a = torch.rand(n_samples, n_queries, n_attrs, 1)
    
    # Create a dummy evaluation DataFrame
    data = []
    for i in range(n_samples):
        n_gt = (sample.P[i, ..., 0] > 0).sum().item()
        matchings = np.random.permutation(n_queries)[:n_gt]
        data.append({
            "loss_z": np.random.rand(),
            "loss_a": np.random.rand(),
            "loss_p": np.random.rand(),
            "loss_z_per_object": np.random.rand(n_gt),
            "matchings": matchings,
            "cost": np.random.rand(n_queries, n_gt),
            "label": f"Sample_{i}"
        })
    evaluation = pd.DataFrame(data)
    return sample, p, z, a, evaluation

# --- Main script using the refactored functions ---
if __name__ == '__main__':
    # 1. Load or create your data
    sample, p, z, a, evaluation = create_dummy_data()
    P, Z, A = sample.P, sample.Z, sample.A
    
    # 2. Prepare data for plotting
    loss_columns = ["loss_z", "loss_a", "loss_p"]
    max_losses = evaluation[loss_columns].max(0) # Calculate max once
    if "label" not in evaluation.columns:
        evaluation["label"] = evaluation.index.astype(str)

    # 3. Initialize the main figure
    fig = pp.grid.Figure(pp.grid.Grid(padding_width=0.02, padding_height=0.1))

    # 4. Loop through samples and call the main plotting function
    for ix, evaluation_row in evaluation.iterrows():
        plot_sample_evaluation(
            grid=fig.main,
            evaluation_row=evaluation_row,
            P_sample=P[ix], Z_sample=Z[ix], A_sample=A[ix],
            p_sample=p[ix], z_sample=z[ix], a_sample=a[ix],
            max_losses=max_losses
        )

    # 5. Display the final figure
    # fig.display() # Use in interactive environments like Jupyter
    plt.show() # Use for script-based execution