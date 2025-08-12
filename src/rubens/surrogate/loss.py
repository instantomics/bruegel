import numpy as np
import pandas as pd
import scipy
import scipy.optimize
import torch


def pearson_distance(x, y, dim=1, epsilon=1e-8, weight=None):
    """
    Calculates the (weighted) Pearson distance (1 - Pearson Correlation) between two tensors.

    Args:
        x (torch.Tensor): The first tensor.
        y (torch.Tensor): The second tensor, must be broadcastable to the shape of x.
        dim (int): The dimension along which to compute the correlation.
        epsilon (float): A small value to add to the denominator for numerical stability.
        weight (torch.Tensor, optional): Weights for each element along the specified dimension.
                                         Must be broadcastable to x and y.

    Returns:
        torch.Tensor: The Pearson distance.
    """
    eps = max(torch.finfo(x.dtype).eps, epsilon)

    if weight is not None:
        weight = weight / (torch.sum(weight, dim=dim, keepdim=True) + eps)  # normalize weights

        # Compute weighted means
        x_mean = torch.sum(weight * x, dim=dim, keepdim=True)
        y_mean = torch.sum(weight * y, dim=dim, keepdim=True)

        # Centered vectors
        x_centered = x - x_mean
        y_centered = y - y_mean

        # Weighted covariance and variances
        covariance = torch.sum(weight * x_centered * y_centered, dim=dim)
        x_var = torch.sum(weight * x_centered**2, dim=dim)
        y_var = torch.sum(weight * y_centered**2, dim=dim)
    else:
        # Unweighted version
        x_mean = torch.mean(x, dim=dim, keepdim=True)
        y_mean = torch.mean(y, dim=dim, keepdim=True)
        x_centered = x - x_mean
        y_centered = y - y_mean

        covariance = torch.sum(x_centered * y_centered, dim=dim)
        x_var = torch.sum(x_centered**2, dim=dim)
        y_var = torch.sum(y_centered**2, dim=dim)

    # Standard deviations
    x_std = torch.sqrt(x_var + eps)
    y_std = torch.sqrt(y_var + eps)

    # Correlation
    correlation = covariance / (x_std * y_std + eps)

    # Pearson distance
    return torch.clip(1 - correlation, 0, 2)


def loss_fn_row_pearson(z, Z, reduce=True, weight=None, dim=-1):
    """
    Calculates loss based on the minimum Pearson distance.
    Handles multi-dimensional features by calculating Pearson over the last dimension
    and averaging over the preceding feature dimension(s).

    Args:
        z (torch.Tensor): Predicted tensor, e.g., shape (N, cell, cell_feature).
        Z (torch.Tensor): Ground truth tensor, e.g., shape (N, cell, cell_feature).
    """
    dist1 = pearson_distance(z, Z, dim=dim, weight=weight)  # Result shape: (N, cell_feature)
    dist2 = pearson_distance(z, 1 - Z, dim=dim, weight=weight)  # Result shape: (N, cell_feature)

    loss = torch.minimum(dist1, dist2)

    if reduce:
        return loss.mean()  # Average over all N objects
    return loss


def calculate_matching(
    Z,
    z,
    A,
    a,
    P,
    p,
    weight_z=1.0,
    weight_p=1.0,
    weight_a=0.0,
    return_cost=False,
    match_highest=False,
    P_objectness_dim=0,
    P_class_dim=1,
):
    """
    Calculates the optimal matching (assignment) using a cost matrix derived from
    all attribute and classification costs. This version correctly handles variable
    numbers of ground truth objects.

    Args:
        match_highest (bool): If True, only considers the top-k most certain predictions
                              for matching, where k is the number of ground truth objects
                              in the sample. This mimics a real-world scenario.

    Z = batch, process, cell, cell_feature
    A = batch, process, gene, gene_feature
    P = batch, process, process_feature  (P[:,:,0] > 0 indicates a real object)
    z = batch, query, cell, cell_feature
    a = batch, query, gene, gene_feature
    p = batch, query, process_feature (p[:,:,0] is the predicted logit for presence)
    """
    num_gt = Z.shape[1]
    num_queries = z.shape[1]

    if num_gt > num_queries:
        raise ValueError(
            f"Number of queries ({num_queries}) must be greater than or equal to the number of ground truth objects ({num_gt})."
        )

    # --- Cost for z attributes ---
    z_broadcast = z.unsqueeze(2)
    Z_broadcast = Z.unsqueeze(1)
    dist1 = pearson_distance(z_broadcast, Z_broadcast, dim=-2).mean(dim=-1)
    dist2 = pearson_distance(z_broadcast, 1 - Z_broadcast, dim=-2).mean(dim=-1)
    cost_z = torch.minimum(dist1, dist2)

    # --- Cost for a attributes ---
    a_broadcast = a.unsqueeze(2)
    A_broadcast = A.unsqueeze(1)
    a_broadcast, A_broadcast = torch.broadcast_tensors(a_broadcast, A_broadcast)
    cost_a = torch.nn.functional.mse_loss(a_broadcast, A_broadcast, reduction="none").mean(
        dim=(-1, -2)
    )

    # --- ADJUSTMENT START: Cost for p (classification) ---
    p_broadcast = p.unsqueeze(2)  # Shape: (B, Q, 1, P_feat)
    P_broadcast = P.unsqueeze(1)  # Shape: (B, 1, G, P_feat)

    # Convert ground truth log-likelihoods to binary {0, 1} class labels.
    P_target_broadcast = (P_broadcast[:, :, :, [P_class_dim]] > 0).float()

    p_broadcast, P_target_broadcast = torch.broadcast_tensors(
        p_broadcast, P_target_broadcast
    )  # Ensure shapes match: (B, Q, G, P_feat)
    
    # p_broadcast and P_target_broadcast are auto-broadcast to (B, Q, G, P_feat).
    # Calculate element-wise loss, then average over the feature dimension
    # to get a cost for each (query, gt) pair.
    cost_p = torch.nn.functional.binary_cross_entropy_with_logits(
        p_broadcast, P_target_broadcast, reduction="none"
    ).mean(dim=-1) # Resulting shape: (B, Q, G)
    # --- ADJUSTMENT END ---

    # --- Total Cost ---
    # Cost matrix shape: (B, Q, P)
    cost = cost_z * weight_z + cost_p * weight_p + cost_a * weight_a

    if torch.isnan(cost).any():
        which = {
            "A": A.isnan().any(),
            "Z": Z.isnan().any(),
            "P": P.isnan().any(),
            "a": a.isnan().any(),
            "z": z.isnan().any(),
            "p": p.isnan().any(),
            "cost_z": cost_z.isnan().any(),
            "cost_a": cost_a.isnan().any(),
            "cost_p": cost_p.isnan().any(),
            "cost": cost.isnan().any(),
            "cost where": torch.where(cost.isnan()),
        }
        raise ValueError("Cost matrix contains NaN values. Check your inputs.", which)

    # --- Handle variable number of GT objects ---
    # Scipy expects a cost matrix of (n_gt, n_queries). Our cost is (B, n_queries, n_gt).
    # We transpose the last two dimensions for the assignment.
    cost_for_assignment = cost.transpose(1, 2).detach().cpu()

    # Create a mask for valid (real) ground truth objects.
    valid_gt_mask = P[:, :, P_objectness_dim] > 0.0  # Shape: (B, n_gt)
    valid_gt_mask = valid_gt_mask.cpu()

    batch_size = cost_for_assignment.shape[0]
    all_col_indices = []

    for i in range(batch_size):
        sample_cost = cost_for_assignment[i]
        sample_valid_mask = valid_gt_mask[i]
        num_real_gt = sample_valid_mask.sum().item()

        if num_real_gt == 0:
            col_indices = np.zeros(num_gt, dtype=int)
            all_col_indices.append(col_indices)
            continue

        # Filter the cost matrix to only include rows for real GT objects
        valid_cost_matrix = sample_cost[sample_valid_mask]  # Shape: (num_real_gt, n_queries)

        if match_highest:
            # New logic: only match the top-k most certain predictions
            k = num_real_gt
            if num_queries < k:
                raise ValueError(
                    f"For match_highest, num_queries ({num_queries}) must be >= num_real_gt ({k}) in sample {i}."
                )

            # Get the indices of the top k predictions based on their certainty score (logits) p[:,:,0]
            _, top_k_query_indices = torch.topk(p[i, :, 0], k, largest=True)

            # Reduce the cost matrix to only include columns for the top k predictions
            reduced_cost_matrix = valid_cost_matrix[:, top_k_query_indices.cpu()]

            # Run Hungarian algorithm on the smaller (k x k) cost matrix
            row_ind, col_ind_reduced = scipy.optimize.linear_sum_assignment(
                reduced_cost_matrix.numpy()
            )

            # Map them back to the original query indices.
            matched_query_indices = (
                top_k_query_indices[col_ind_reduced[np.argsort(row_ind)]].cpu().numpy()
            )

        else:
            # Original logic: match against all predictions
            row_ind, col_ind = scipy.optimize.linear_sum_assignment(valid_cost_matrix.numpy())
            matched_query_indices = col_ind[np.argsort(row_ind)]

        # Create a full-size result tensor for this sample
        final_col_indices = np.zeros(num_gt, dtype=int) - 1
        original_gt_indices = np.where(sample_valid_mask.cpu().numpy())[0]
        final_col_indices[original_gt_indices] = matched_query_indices

        all_col_indices.append(final_col_indices)

    matchings = torch.from_numpy(np.stack(all_col_indices)).to(Z.device)

    if return_cost:
        return matchings, cost

    return matchings


def calculate_loss(Z, A, P, z, a, p, return_matching=False, P_objectness_dim=0, P_class_dim=1):
    """
    Calculates a generalized loss for object detection.

    Args:
        Z (torch.Tensor): (B, n_gt, C, C_feat)
        A (torch.Tensor): (B, n_gt, G, G_feat)
        P (torch.Tensor): (B, n_gt, P_feat) - GT labels. Assumes P[:,:,0] is objectness.
        z (torch.Tensor): (B, n_pred, C, C_feat)
        a (torch.Tensor): (B, n_pred, G, G_feat)
        p (torch.Tensor): (B, n_pred, P_feat) - Predicted logits.
        return_matching (bool): If True, also returns the matching tensor.
    """
    # match dtypes, could be float32 or float16
    Z = Z.to(z.dtype)
    A = A.to(a.dtype)
    P = P.to(p.dtype)

    # --- Step 1: Match predictions to ground truth ---
    matchings = calculate_matching(Z, z, A, a, P, p)

    B, n_pred, _, _ = z.shape
    device = z.device

    # --- Step 2: Calculate Classification Loss (p vs P) ---
    # Target p should have the same shape as predicted p: (B, n_pred, P_feat)
    # For classification, the target should be binary {0, 1}.
    # We initialize the target with all "no-object" labels (0.0).
    target_p = torch.zeros_like(p)

    # Identify which GT objects are real.
    # Assumption: P[:,:,0] > 0 indicates an object.
    valid_gt_mask = P[:, :, P_objectness_dim] > 0.0  # Shape: (B, n_gt)

    # Create batch indices to assign GT features to the matched predictions
    batch_idx = torch.arange(B, device=device).unsqueeze(1).expand_as(matchings)

    # Get the batch and prediction indices for valid matches
    pred_idx_for_valid_matches = matchings[valid_gt_mask]

    # If there are any valid matches, populate the target tensor
    if pred_idx_for_valid_matches.numel() > 0:
        batch_idx_for_valid_matches = batch_idx[valid_gt_mask]
        
        # Get the GT feature vectors for the valid objects
        P_filtered = P[valid_gt_mask]
        
        # Convert GT log-likelihoods to binary {0, 1} class labels for classification loss
        P_target_filtered = (P_filtered[:, [P_class_dim]] > 0).to(target_p.dtype)
        
        # Assign these binary GT labels to the corresponding locations in the target tensor.
        # Unmatched predictions will keep their target of 0 (no-object).
        target_p[batch_idx_for_valid_matches, pred_idx_for_valid_matches] = P_target_filtered

    # Calculate the classification loss over all n_pred predictions.
    # We use binary_cross_entropy_with_logits which is standard for binary classification.
    # It expects raw logits (from `p`) and class labels {0, 1} (from `target_p`).
    loss_p = torch.nn.functional.binary_cross_entropy_with_logits(p, target_p, reduction="mean")

    # --- Step 3: Calculate Attribute Losses (Z and A) on Matched Pairs ---
    num_real_gt_objects = valid_gt_mask.sum()

    if num_real_gt_objects > 0:
        # Gather the predictions that correspond to each ground truth object
        # `matched_z/a` will have shape (B, n_gt, *dims), aligned with Z/A.
        matched_z = z[batch_idx, matchings]
        matched_a = a[batch_idx, matchings]

        # Filter all tensors to only include the real, existing objects
        Z_filtered = Z[valid_gt_mask]
        A_filtered = A[valid_gt_mask]
        matched_z_filtered = matched_z[valid_gt_mask]
        matched_a_filtered = matched_a[valid_gt_mask]

        # Calculate losses on the filtered, valid pairs
        loss_z = loss_fn_row_pearson(matched_z_filtered, Z_filtered, reduce=True, dim=-2)
        loss_a = torch.nn.MSELoss(reduction="mean")(matched_a_filtered, A_filtered)
    else:
        loss_z = torch.tensor(0.0, device=device)
        loss_a = torch.tensor(0.0, device=device)

    if return_matching:
        return loss_p, loss_z, loss_a, matchings

    return loss_p, loss_z, loss_a


def _calculate_per_sample_losses(
    Z: torch.Tensor,
    A: torch.Tensor,
    P: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    p: torch.Tensor,
    matchings: torch.Tensor,
    Z_weight: torch.Tensor = None,
    P_objectness_dim: int = 0,
    P_class_dim: int = 1,
):
    """Helper to compute losses for each sample in the batch."""
    n_samples, _, _, _ = z.shape
    device = z.device

    # --- ADJUSTMENT START: Define loss functions ---
    # Use BCEWithLogitsLoss for classification, with reduction='none' for per-sample calculation.
    loss_fn_p = lambda pred, target: torch.nn.functional.binary_cross_entropy_with_logits(pred, target, reduction='none')
    loss_fn_a = torch.nn.MSELoss(reduction="none")
    # --- ADJUSTMENT END ---

    # --- 1. Classification Loss (per-sample) ---
    # For classification, the target should be binary {0, 1}.
    target_p = torch.zeros_like(p)
    valid_gt_mask = P[:, :, P_objectness_dim] > 0.0
    batch_idx = torch.arange(n_samples, device=device).unsqueeze(1).expand_as(matchings)
    
    # Check if there are any valid GT objects in the batch
    if valid_gt_mask.any():
        batch_idx_valid = batch_idx[valid_gt_mask]
        pred_idx_valid = matchings[valid_gt_mask]
    
        if batch_idx_valid.numel() > 0:
            # --- ADJUSTMENT: Convert GT to binary labels ---
            # Get the GT values and convert them to binary labels {0, 1}
            P_filtered_target = (P[valid_gt_mask] > 0).float()
            target_p[batch_idx_valid, pred_idx_valid] = P_filtered_target[..., [P_class_dim]]
            # --- ADJUSTMENT END ---

    # Avg loss over query and feature dimensions for each batch sample
    per_sample_loss_p = loss_fn_p(p, target_p).mean(dim=(1, 2)).cpu().numpy()

    # --- 2. Attribute Losses (Z and A) ---
    per_sample_loss_z = []
    per_sample_loss_a = []
    per_samplexprocess_loss_z = []
    per_samplexprocess_loss_a = []

    for i in range(n_samples):
        sample_valid_gt_mask = valid_gt_mask[i]
        num_valid_objects = sample_valid_gt_mask.sum().item()

        if num_valid_objects > 0:
            Z_sample_valid = Z[i, sample_valid_gt_mask]
            A_sample_valid = A[i, sample_valid_gt_mask]
            matched_pred_indices = matchings[i, sample_valid_gt_mask]
            z_pred_matched = z[i, matched_pred_indices]
            a_pred_matched = a[i, matched_pred_indices]

            # Calculate and average losses for this sample's valid objects
            sample_z_weight = Z_weight[i, sample_valid_gt_mask] if Z_weight is not None else None
            loss_z = loss_fn_row_pearson(
                z_pred_matched, Z_sample_valid, reduce=False, weight=sample_z_weight, dim=-2
            )
            loss_a = loss_fn_a(a_pred_matched, A_sample_valid)

            per_sample_loss_z.append(loss_z.mean().item())
            per_samplexprocess_loss_z.append(loss_z.mean(dim=-1).cpu().numpy())
            per_sample_loss_a.append(loss_a.mean().item())
            per_samplexprocess_loss_a.append(loss_a.mean(dim=-1).mean(-1).cpu().numpy())
        else:
            per_sample_loss_z.append(0.0)
            per_sample_loss_a.append(0.0)
            per_samplexprocess_loss_z.append(np.zeros(Z.shape[2]))
            per_samplexprocess_loss_a.append(np.zeros(A.shape[2]))

    return {
        "loss_p": np.array(per_sample_loss_p),
        "loss_z": np.array(per_sample_loss_z),
        "loss_a": np.array(per_sample_loss_a),
        "loss_z_per_process": per_samplexprocess_loss_z,
        "loss_a_per_process": per_samplexprocess_loss_a,
    }


def evaluate(
    Z: torch.Tensor,
    A: torch.Tensor,
    P: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    p: torch.Tensor,
    Z_weight: torch.Tensor = None,
    pred_threshold: float = 0.0,
    P_objectness_dim: int = 0,
    P_class_dim: int = 1,
) -> pd.DataFrame:
    """
    Evaluates model predictions against ground truth and returns a detailed DataFrame.
    """
    with torch.no_grad():
        Z, A, P, z, a, p = Z.detach(), A.detach(), P.detach(), z.detach(), a.detach(), p.detach()

        # Get Optimal Matching
        matchings, cost = calculate_matching(
            Z,
            z,
            A,
            a,
            P,
            p,
            return_cost=True,
        )

        # Calculate Per-Sample Losses
        per_sample_losses = _calculate_per_sample_losses(
            Z, A, P, z, a, p, matchings, Z_weight=Z_weight, P_objectness_dim=P_objectness_dim, P_class_dim=P_class_dim
        )

        # Get highest matching
        matchings_highest, cost_highest = calculate_matching(
            Z, z, A, a, P, p, match_highest=True, return_cost=True
        )
        per_sample_losses_highest = _calculate_per_sample_losses(
            Z, A, P, z, a, p, matchings_highest, Z_weight=Z_weight, P_objectness_dim=P_objectness_dim, P_class_dim=P_class_dim
        )
        per_sample_losses_highest = {
            k + "_highest": v for k, v in per_sample_losses_highest.items()
        }

        # --- Calculate Additional Metrics ---
        n_gt_objects = (P[:, :, P_objectness_dim] > 0.0).sum(dim=1).cpu().numpy()
        n_class_objects = (P[:, :, P_class_dim] > 0.0).sum(dim=1).cpu().numpy()

        n_pred_objects = (p[:, :, 0] > pred_threshold).sum(dim=1).cpu().numpy()

        # --- Assemble the DataFrame ---
        df = pd.DataFrame(per_sample_losses | per_sample_losses_highest)
        df["n_gt"] = n_gt_objects
        df["n_pred"] = n_pred_objects
        df["n_class"] = n_class_objects

        # --- ADJUSTMENT: Convert logits to probabilities for readability ---
        # Store GT binary labels {0, 1}
        df["P_ground_truth"] = list((P > 0).int().cpu().numpy())
        # Since p contains logits, convert to probabilities using sigmoid for better interpretability
        df["p_predicted_probs"] = list(torch.sigmoid(p).cpu().numpy().round(3))
        # --- ADJUSTMENT END ---
        
        df["matchings"] = list(matchings.cpu().numpy())
        df["cost"] = list(cost.cpu().numpy())

        return df