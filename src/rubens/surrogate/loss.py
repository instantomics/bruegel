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
    weight_p=0.0,
    weight_a=0.0,
    return_cost=False,
    match_highest=False,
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
    p = batch, query, process_feature (p[:,:,0] is the certainty/ranking)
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

    # --- Cost for p (classification) ---
    p_broadcast = p.unsqueeze(2)
    P_broadcast = P.unsqueeze(1)
    p_broadcast, P_broadcast = torch.broadcast_tensors(p_broadcast, P_broadcast)
    cost_class = torch.nn.functional.mse_loss(p_broadcast, P_broadcast, reduction="none").mean(
        dim=-1
    )

    # --- Total Cost ---
    # Cost matrix shape: (B, Q, P)
    cost = cost_z * weight_z + cost_class * weight_p + cost_a * weight_a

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
            "cost_class": cost_class.isnan().any(),
            "cost": cost.isnan().any(),
            "cost where": torch.where(cost.isnan()),
        }
        raise ValueError("Cost matrix contains NaN values. Check your inputs.", which)

    # --- Handle variable number of GT objects ---
    # Scipy expects a cost matrix of (n_gt, n_queries). Our cost is (B, n_queries, n_gt).
    # We transpose the last two dimensions for the assignment.
    cost_for_assignment = cost.transpose(1, 2).detach().cpu()

    # Create a mask for valid (real) ground truth objects.
    valid_gt_mask = P[:, :, 0] > 0.0  # Shape: (B, n_gt)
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

        # --- MODIFICATION START ---
        if match_highest:
            # New logic: only match the top-k most certain predictions
            k = num_real_gt
            if num_queries < k:
                raise ValueError(
                    f"For match_highest, num_queries ({num_queries}) must be >= num_real_gt ({k}) in sample {i}."
                )

            # Get the indices of the top k predictions based on their certainty score p[:,:,0]
            # p[i, :, 0] has shape (num_queries,)
            _, top_k_query_indices = torch.topk(p[i, :, 0], k, largest=True)

            # Reduce the cost matrix to only include columns for the top k predictions
            # The new cost matrix will have shape (num_real_gt, k)
            reduced_cost_matrix = valid_cost_matrix[:, top_k_query_indices.cpu()]

            # Run Hungarian algorithm on the smaller (k x k) cost matrix
            row_ind, col_ind_reduced = scipy.optimize.linear_sum_assignment(
                reduced_cost_matrix.numpy()
            )

            # IMPORTANT: The returned col_ind_reduced are indices into the top_k_query_indices tensor.
            # We must map them back to the original query indices.
            # We sort by row_ind to ensure the order of assignments matches the order of GTs.
            matched_query_indices = (
                top_k_query_indices[col_ind_reduced[np.argsort(row_ind)]].cpu().numpy()
            )

        else:
            # Original logic: match against all predictions
            row_ind, col_ind = scipy.optimize.linear_sum_assignment(valid_cost_matrix.numpy())
            # Here, col_ind directly corresponds to the original query indices
            matched_query_indices = col_ind[np.argsort(row_ind)]
        # --- MODIFICATION END ---

        # Create a full-size result tensor for this sample
        final_col_indices = np.zeros(num_gt, dtype=int) - 1
        original_gt_indices = np.where(sample_valid_mask.cpu().numpy())[0]
        final_col_indices[original_gt_indices] = matched_query_indices

        all_col_indices.append(final_col_indices)

    matchings = torch.from_numpy(np.stack(all_col_indices)).to(Z.device)

    if return_cost:
        return matchings, cost

    return matchings


def calculate_loss(Z, A, P, z, a, p, return_matching=False):
    """
    Calculates a generalized loss for object detection.

    Args:
        Z (torch.Tensor): (B, n_gt, C, C_feat)
        A (torch.Tensor): (B, n_gt, G, G_feat)
        P (torch.Tensor): (B, n_gt, P_feat) - GT labels. Assumes P[:,:,0] is objectness (1=obj, 0=no-obj).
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
    target_p = torch.zeros_like(p)

    # Identify which GT objects are real.
    # Assumption: The first feature in P is the objectness label.
    valid_gt_mask = P[:, :, 0] > 0.0  # Shape: (B, n_gt)

    # Create batch indices to assign GT features to the matched predictions
    batch_idx = torch.arange(B, device=device).unsqueeze(1).expand_as(matchings)

    # Get the batch and prediction indices for valid matches
    batch_idx_for_valid_matches = batch_idx[valid_gt_mask]
    pred_idx_for_valid_matches = matchings[valid_gt_mask]

    # If there are any valid matches, populate the target tensor
    if batch_idx_for_valid_matches.numel() > 0:
        # Get the GT feature vectors for the valid objects
        P_filtered = P[valid_gt_mask]  # Shape: (num_valid_objects, P_feat)
        # Assign these GT features to the corresponding locations in the target tensor
        target_p[batch_idx_for_valid_matches, pred_idx_for_valid_matches] = P_filtered

    # Calculate the classification loss over all n_pred predictions
    # loss_p = sigmoid_focal_loss(p, target_p, alpha=0.25, gamma=2.0, reduction='mean')
    loss_p = torch.nn.MSELoss(reduction="mean")(p, target_p)  # Using MSE for classification loss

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
):
    """Helper to compute losses for each sample in the batch."""
    n_samples, _, _, _ = z.shape
    device = z.device

    # loss_fn_p = functools.partial(sigmoid_focal_loss, alpha=0.25, gamma=2.0, reduction='none')
    # loss_fn_a = torch.nn.BCEWithLogitsLoss(reduction='none')
    loss_fn_p = torch.nn.MSELoss(reduction="none")  # Using MSE for classification loss
    loss_fn_a = torch.nn.MSELoss(reduction="none")  # Using BCE for attribute loss

    # --- 1. Classification Loss (per-sample) ---
    target_p = torch.zeros_like(p)
    valid_gt_mask = P[:, :, 0] > 0.0
    batch_idx = torch.arange(n_samples, device=device).unsqueeze(1).expand_as(matchings)
    batch_idx_valid = batch_idx[valid_gt_mask]
    pred_idx_valid = matchings[valid_gt_mask]

    if batch_idx_valid.numel() > 0:
        P_filtered = P[valid_gt_mask]
        target_p[batch_idx_valid, pred_idx_valid] = P_filtered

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
            Z, A, P, z, a, p, matchings, Z_weight=Z_weight
        )

        # Get highest matching
        matchings_highest, cost_highest = calculate_matching(
            Z, z, A, a, P, p, match_highest=True, return_cost=True
        )
        per_sample_losses_highest = _calculate_per_sample_losses(
            Z, A, P, z, a, p, matchings_highest, Z_weight=Z_weight
        )
        per_sample_losses_highest = {
            k + "_highest": v for k, v in per_sample_losses_highest.items()
        }

        # --- Calculate Additional Metrics ---
        n_gt_objects = (P[:, :, 0] > 0.0).sum(dim=1).cpu().numpy()

        n_pred_objects = (p[:, :, 0] > pred_threshold).sum(dim=1).cpu().numpy()

        # --- Assemble the DataFrame ---
        df = pd.DataFrame(per_sample_losses | per_sample_losses_highest)
        df["n_gt"] = n_gt_objects
        df["n_pred"] = n_pred_objects

        df["P_ground_truth"] = list(P.cpu().numpy())
        df["p_predicted_probs"] = list(np.round(p.cpu().numpy(), 2))
        df["matchings"] = list(matchings.cpu().numpy())
        df["cost"] = list(cost.cpu().numpy())

        return df
