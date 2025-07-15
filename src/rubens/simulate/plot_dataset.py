import polyptich as pp
import numpy as np
import matplotlib as mpl
import matplotlib.patheffects as PathEffects

def _add_heatmap(
    container,
    data,
    gene_order,
    title=None,
    gene_labels=None,
    cmap="viridis",
    **matshow_kwargs,
):
    """
    Adds a heatmap panel to the container, optionally with a gene label bar.
    
    This helper function abstracts the repetitive logic of creating a main heatmap
    and a corresponding strip for gene cluster labels.
    """
    # If gene_labels are provided, create a sub-grid to hold the heatmap and the label bar
    if gene_labels is not None:
        heatmap_grid = container.add(pp.grid.Grid(padding_height=0))
        ax = heatmap_grid.add(pp.grid.Panel((1, 1)))
        
        # Add the gene label bar underneath the main plot
        label_ax = heatmap_grid.add_under(pp.grid.Panel((1, 0.1)))
        label_ax.axis("off")
        label_ax.matshow(
            gene_labels[gene_order].reshape(1, -1), cmap="tab20", aspect="auto"
        )
    else:
        # Otherwise, just add a single panel for the heatmap
        ax = container.add(pp.grid.Panel((1, 1)))

    ax.axis("off")
    ax.matshow(data, cmap=cmap, aspect="auto", **matshow_kwargs)
    
    if title:
        ax.annotate(
            title,
            xy=(0.5, 1.0),
            xycoords="axes fraction",
            ha="center",
            va="bottom",
            fontsize=6,
        )


def plot_dataset(
    A,
    X,
    Z,
    P,
    X_umap=None,
    X_emb=None,
    cell_clustering=None,
    gene_clustering=None,
    z = None,
):
    """
    Generates a comprehensive plot summarizing the dataset and model components.

    Args:
        A (np.ndarray): The process-gene matrix.
        X (np.ndarray): The cell-gene expression matrix.
        Z (np.ndarray): The cell-process matrix.
        X_umap (np.ndarray, optional): 2D UMAP embedding of cells.
        labels (np.ndarray, optional): Cluster labels for each cell.
        gene_labels (np.ndarray, optional): Cluster labels for each gene.
    """

    if "llr_removal" in A.coords["gene_feature"]:
        llr_pg = A.sel(gene_feature="llr_removal").values
    else:
        llr_pg = None
    if "llr_removal" in P.coords["process_feature"]:
        llr_p = P.sel(process_feature="llr_removal").values
    else:
        llr_p = None

    # --- 1. Initial Setup ---
    fig = pp.grid.Figure(pp.grid.Grid(padding_width=0, padding_height=0.1))
    main_wrap = fig.main.add_under(pp.grid.Wrap(padding_width=0.1, padding_height=0.1))

    n_processes = int(P.sel(process_feature = "active").sum().item())
    gene_order = np.arange(A.shape[1])
    if gene_clustering is not None:
        gene_order = np.argsort(gene_clustering)

    # Normalize expression data for visualization

    X_norm = X[..., 0].values
    X_norm = X_norm / X_norm.sum(axis=1, keepdims=True)
    X_norm = X_norm - X_norm.min(0, keepdims=True)
    X_norm = X_norm / (X_norm.max(0, keepdims=True) + 1e-10)

    # --- 2. Plot Process Heatmaps (Sorted Expression) ---
    for i in range(n_processes):
        title = f"z{i+1}"
        if llr_p is not None:
            title += f" ({llr_p[i]:.2f})"
        
        X_sorted = X_norm[np.argsort(Z[i][..., 0])][:, gene_order]
        # Use imshow here as it's typically faster for raw data than matshow
        _add_heatmap(main_wrap, X_sorted, gene_order, title, gene_clustering, cmap="Blues")


    # --- 3. Plot Model Component Heatmaps (A and LLRs) ---
    _add_heatmap(
        main_wrap, A[:n_processes, gene_order, 0], gene_order, "A", gene_clustering
    )

    if llr_pg is not None:
        log_llrs = np.log(np.clip(llr_pg[:, gene_order], 0.01, None))
        _add_heatmap(
            main_wrap,
            log_llrs,
            gene_order,
            "Gene LLRs (log)",
            gene_clustering,
            vmin=np.log(0.01),
        )

    if X_emb is None:
        X_emb = {}
    
    if X_umap is not None:
        X_emb["umap"] = X_umap


    # --- 4. Plot UMAP Embeddings ---
    for name, X_emb_ in X_emb.items():
        aspect = (X_emb_[:, 1].max() - X_emb_[:, 1].min()) / (X_emb_[:, 0].max() - X_emb_[:, 0].min())
        # Plot UMAP colored by each process weight Z
        for i in range(n_processes):
            ax = main_wrap.add(pp.grid.Panel((1, 1*aspect)))
            ax.axis("off")
            ax.set_aspect("equal")
            ax.scatter(X_emb_[:, 0], X_emb_[:, 1], c=Z[i, ..., 0], cmap="viridis", s=7, lw=0, vmin = 0, vmax=1)
            
            title = f"{name} z{i+1}"
            if llr_p is not None:
                title += f" ({llr_p[i]:.2f})"
            ax.annotate(
                title,
                xy=(0.5, 1.0),
                xycoords="axes fraction",
                ha="center",
                va="bottom",
                fontsize=6,
            )

        # Plot UMAP colored by cell cluster labels
        if cell_clustering is not None:
            ax = main_wrap.add(pp.grid.Panel((1, 1*aspect)))
            ax.axis("off")
            ax.set_aspect("equal")
            ax.scatter(
                X_emb_[:, 0], X_emb_[:, 1], c=cell_clustering, cmap="tab20", s=1, alpha=1.
            )
            # Overlay cluster centroids
            cluster_means = np.array(
                [X_emb_[cell_clustering == i].mean(axis=0) for i in np.unique(cell_clustering)]
            )
            sc = ax.scatter(
                cluster_means[:, 0],
                cluster_means[:, 1],
                c=np.unique(cell_clustering),
                cmap="tab20",
                marker="s",
                s=5,
                lw = 0
            )
            sc.set_path_effects([PathEffects.Normal(), PathEffects.withStroke(linewidth=1, foreground='white')])
            ax.annotate(
                "Cluster centroids",
                xy=(0.5, 1.0),
                xycoords="axes fraction",
                ha="center",
                va="bottom",
                fontsize=6,
            )


    # --- 5. Plot UMAPs colored by mean expression of gene sets ---
    if X_umap is not None and gene_clustering is not None:
        unique_gene_labels = np.unique(gene_clustering)
        gene_set_wrap = fig.main.add_under(
            pp.grid.Wrap(padding_width=0.05, padding_height=0.05, ncol=11)
        )
        for i, label in enumerate(unique_gene_labels):
            ax = gene_set_wrap.add(pp.grid.Panel((0.5, 0.5 * aspect)))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")
            
            mean_expr = X[:, gene_clustering == label].mean(axis=1)
            ax.scatter(X_umap[:, 0], X_umap[:, 1], c=mean_expr, cmap="Blues", s=2.5, lw=0, vmin = 0, vmax = 1)
            
            # Add a colored border and background to identify the plot
            color = mpl.cm.tab20(i / (len(unique_gene_labels) - 1))
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
            rect = mpl.patches.Rectangle(
                (0, 0), 1, 1, transform=ax.transAxes, color=color, alpha=0.2, zorder=-5
            )
            ax.add_patch(rect)

    return fig