import torch
import scipy
import numpy
import numpy as np
import scipy.optimize
import pandas as pd
import torch
import pandas as pd
from torchvision.ops import sigmoid_focal_loss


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
    if weight is not None:
        weight = weight / (torch.sum(weight, dim=dim, keepdim=True) + epsilon)  # normalize weights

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
    x_std = torch.sqrt(x_var + epsilon)
    y_std = torch.sqrt(y_var + epsilon)

    # Correlation
    correlation = covariance / (x_std * y_std + epsilon)

    # Pearson distance
    return torch.clip(1 - correlation, 0, 2)

# Loss Functions
loss_fn_global = torch.nn.BCEWithLogitsLoss()  # For global binary classification

loss_fn_col = torch.nn.BCEWithLogitsLoss()  # For column binary classification


def loss_fn_row_pearson(z, Z, reduce=True, weight=None):
    """
    Calculates loss based on the minimum Pearson distance between z and Z,
    or z and the inverted (1-Z).
    """
    # Calculate Pearson distance between z and Z
    dist1 = pearson_distance(z, Z, dim=1, weight=weight)

    # Calculate Pearson distance between z and the inverted Z
    dist2 = pearson_distance(z, 1 - Z, dim=1, weight=weight)

    # The loss is the minimum of the two distances
    loss = torch.minimum(dist1, dist2)

    if reduce:
        return loss.mean()
    return loss


def calculate_matching(Z, z, A, a, P, p, weight_z = 1.0, weight_class = 0.5, weight_a = 1.0, return_cost = False, match_highest=False):
    """
    Calculates the optimal matching (assignment) using a cost matrix derived from
    Pearson distance for (z, Z), loss_fn_col for (a, A), and objectness cost.
    """

    if P.shape[1] > p.shape[1]:
        raise ValueError(f"P must have less or equal number of objects than p, {P.shape[1]=} vs {p.shape[1]=}")

    # Use broadcasting to prepare for pairwise distance calculation
    # z shape: (batch, num_z, features) -> (batch, num_z, 1, features)
    # Z shape: (batch, num_Z, features) -> (batch, 1, num_Z, features)
    # The pearson_distance function will then operate on the last dimension.
    z_broadcast = z[:, :, None, :]
    Z_broadcast = Z[:, None, :, :]

    # Calculate pairwise Pearson distance between each z and Z
    cost1 = pearson_distance(z_broadcast, Z_broadcast, dim=-2)

    # Calculate pairwise Pearson distance between each z and the inverted Z
    cost2 = pearson_distance(z_broadcast, 1 - Z_broadcast, dim=-2)

    cost_z = torch.minimum(cost1, cost2)

    # Calculate pairwise cost for attributes (a, A)
    a_broadcast = a[:, :, None, :].expand(-1, -1, A.shape[1], -1) # (B, Q, 1->Objects, a_dim)
    A_broadcast = A[:, None, :, :].expand(-1, a.shape[1], -1, -1) # (B, 1->Q, Objects, a_dim)
    cost_a = torch.nn.functional.binary_cross_entropy_with_logits(
        a_broadcast, A_broadcast, reduction='none'
    ).mean(dim=-1)

    # Calculate pairwise objectness cost
    # Cost: -[y*log_sig(l) + (1-y)*log_sig(-l)]
    p_broadcast = p.unsqueeze(-1) # (B, Q, 1)
    P_broadcast = P.unsqueeze(-2) # (B, 1, Objects)

    cost_class = -(
        P_broadcast * torch.nn.functional.logsigmoid(p_broadcast) +
        (1 - P_broadcast) * torch.nn.functional.logsigmoid(-p_broadcast)
    )

    cost = cost_z * weight_z + cost_class * weight_class# + cost_a * weight_a

    # check cost for invalid items
    if torch.isnan(cost).any():
        raise ValueError("Cost matrix contains NaN values. Check your inputs.", cost)

    matchings = torch.from_numpy(
        np.stack(
            [scipy.optimize.linear_sum_assignment(c.T)[1] for c in cost.detach().cpu().numpy()]
        ).astype(int),
    ).to(Z.device)

    if return_cost:
        return matchings, cost

    return matchings


def calculate_loss(Z, A, P, z, a, p, return_matching=False):
    """
    Calculates a generalized loss for object detection with n objects.

    Args:
        Z (torch.Tensor): Ground truth Z values. Shape: (B, n_gt, z_dim).
        A (torch.Tensor): Ground truth A values. Shape: (B, n_gt, a_dim).
        P (torch.Tensor): Ground truth object existence mask (boolean). Shape: (B, n_gt).
        z (torch.Tensor): Predicted z values. Shape: (B, n_pred, z_dim).
        a (torch.Tensor): Predicted a values. Shape: (B, n_pred, a_dim).
        p (torch.Tensor): Predicted object existence probabilities. Shape: (B, n_pred).
        return_matching (bool): If True, also returns the matching tensor.

    Returns:
        Tuple of losses: (loss_p, loss_z, loss_a) and optionally the matchings tensor.
    """
    # --- Step 1: Match predictions to ground truth ---
    # `matchings` has shape (B, n_gt) and contains prediction indices.
    matchings = calculate_matching(Z, z, A, a, P, p)

    # Get key dimensions
    B, n_pred, _ = z.shape
    device = z.device

    # --- Step 2: Calculate Classification Loss (Generalized "Global Loss") ---
    # The goal is to create a target tensor of shape (B, n_pred) that says
    # which predictions should be "object" (1) and which should be "no-object" (0).

    # Start with a target where all predictions are "no-object"
    target_p = torch.zeros_like(p)

    # Create batch indices to help assign the "object" class to matched predictions
    # batch_idx will be [[0,0,0...], [1,1,1...], [2,2,2...]]
    batch_idx = torch.arange(B, device=device).unsqueeze(1).expand_as(matchings)

    # Use the `P` mask to identify which GT objects are real.
    # We only want to assign a "1" to predictions matched to a REAL GT object.
    # `P` has shape (B, n_gt), so we can use it to filter the indices.
    valid_gt_mask = P > 0

    # Get the batch and prediction indices for valid matches
    batch_idx_for_valid_matches = batch_idx[valid_gt_mask]
    pred_idx_for_valid_matches = matchings[valid_gt_mask]

    # Set the target to 1 for these valid, matched predictions
    target_p[batch_idx_for_valid_matches, pred_idx_for_valid_matches] = 1.0

    # Calculate the classification loss over all n_pred predictions
    # loss_p = torch.nn.functional.binary_cross_entropy_with_logits(p, target_p)
    loss_p = sigmoid_focal_loss(p, target_p, alpha=0.25, gamma=2.0, reduction='mean') # New

    # --- Step 3: Calculate Attribute Losses (for Z and A) on Matched Pairs ---

    # Count the total number of real ground truth objects across the batch
    num_real_gt_objects = valid_gt_mask.sum()

    # If there are no real objects in the batch, these losses are 0
    if num_real_gt_objects > 0:
        # Gather the predictions that correspond to each ground truth object
        # `matched_z` and `matched_a` will have shape (B, n_gt, dim)
        # This aligns them perfectly with Z and A for comparison.
        matched_z = z[batch_idx, matchings]
        matched_a = a[batch_idx, matchings]

        # Now, filter all tensors to only include the real, existing objects
        # The result will be a flattened tensor of shape (num_real_gt_objects, dim)
        Z_filtered = Z[valid_gt_mask]
        A_filtered = A[valid_gt_mask]
        matched_z_filtered = matched_z[valid_gt_mask]
        matched_a_filtered = matched_a[
            valid_gt_mask
        ]  # More explicit way of writing matched_z[valid_gt_mask]

        # Calculate the losses on the filtered, valid pairs
        loss_z = loss_fn_row_pearson(matched_z_filtered, Z_filtered)
        loss_a = loss_fn_col(matched_a_filtered, A_filtered)

    else:
        # No GT objects, so attribute losses are zero.
        # Ensure they are tensors on the correct device.
        loss_z = torch.tensor(0.0, device=device)
        loss_a = torch.tensor(0.0, device=device)

    if return_matching:
        return loss_p, loss_z, loss_a, matchings

    return loss_p, loss_z, loss_a


def _calculate_per_sample_losses(
    Z: torch.Tensor, A: torch.Tensor, P: torch.Tensor,
    z: torch.Tensor, a: torch.Tensor, p: torch.Tensor,
    matchings: torch.Tensor,
    Z_weight: torch.Tensor = None,
):
    """Helper to compute losses for each sample in the batch."""
    B, n_pred, _ = z.shape
    device = z.device
    
    # Use loss functions with no reduction to get per-element losses
    import functools
    loss_fn_p = functools.partial(sigmoid_focal_loss, alpha=0.25, gamma=2.0, reduction='none')
    loss_fn_a = torch.nn.BCEWithLogitsLoss(reduction='none')
    
    # 1. Classification Loss (per-sample)
    target_p = torch.zeros_like(p)
    batch_idx = torch.arange(B, device=device).unsqueeze(1).expand_as(matchings)
    valid_gt_mask = P > 0
    batch_idx_valid = batch_idx[valid_gt_mask]
    pred_idx_valid = matchings[valid_gt_mask]
    target_p[batch_idx_valid, pred_idx_valid] = 1.0
    
    # Calculate the classification loss over all n_pred predictions
    per_sample_loss_p = loss_fn_p(p, target_p).cpu().numpy().mean(1)

    # 2. Attribute Losses (Z and A)
    per_sample_loss_z = []
    per_sample_loss_a = []
    
    # Iterate over batch because number of valid objects per sample can vary
    for i in range(B):
        sample_valid_gt_mask = valid_gt_mask[i]
        num_valid_objects = sample_valid_gt_mask.sum().item()

        if num_valid_objects > 0:
            # Get GT data for this sample's valid objects
            Z_sample_valid = Z[i, sample_valid_gt_mask]
            A_sample_valid = A[i, sample_valid_gt_mask]
            
            # Get the indices of the predictions matched to these valid objects
            matched_pred_indices = matchings[i, sample_valid_gt_mask]
            
            # Gather the corresponding predictions
            z_pred_matched = z[i, matched_pred_indices]
            a_pred_matched = a[i, matched_pred_indices]
            
            # Calculate losses for this sample and average them
            loss_z = loss_fn_row_pearson(z_pred_matched, Z_sample_valid, reduce=False, weight = Z_weight[i] if Z_weight is not None else None).mean()
            # Assuming a is multi-dimensional, average over feature dim, then over objects
            loss_a = loss_fn_a(a_pred_matched, A_sample_valid).mean()
            
            per_sample_loss_z.append(loss_z.item())
            per_sample_loss_a.append(loss_a.item())
        else:
            # If no GT objects, loss is 0
            per_sample_loss_z.append(0.0)
            per_sample_loss_a.append(0.0)
            
    return {
        "loss_class": per_sample_loss_p,
        "loss_z_attr": np.array(per_sample_loss_z),
        "loss_a_attr": np.array(per_sample_loss_a),
    }


def evaluate(
    Z: torch.Tensor, A: torch.Tensor, P: torch.Tensor,
    z: torch.Tensor, a: torch.Tensor, p: torch.Tensor,
    Z_weight: torch.Tensor = None,
    pred_threshold: float = 0.5,
    match_highest: bool = False,
) -> pd.DataFrame:
    """
    Evaluates model predictions against ground truth for n objects and returns a detailed DataFrame.

    Args:
        Z, A, P: Ground truth tensors.
        z, a, p: Prediction tensors.
        pred_threshold (float): The probability threshold to count a prediction as "positive".

    Returns:
        pd.DataFrame: A DataFrame with per-sample evaluation metrics and losses.
    """
    # Ensure no gradients are computed during evaluation
    Z, A, P, z, a, p = Z.detach(), A.detach(), P.detach(), z.detach(), a.detach(), p.detach()
    
    # --- Step 1: Get Optimal Matching ---
    matchings, cost = calculate_matching(Z, z, A, a, P, p, return_cost=True, match_highest=True)
    
    # --- Step 2: Calculate Per-Sample Losses ---
    per_sample_losses = _calculate_per_sample_losses(Z, A, P, z, a, p, matchings, Z_weight=Z_weight)
    
    # --- Step 3: Calculate Additional Metrics ---
    # Count of actual ground truth objects per sample
    n_gt_objects = P.sum(dim=1).cpu().numpy()
    
    # Count of predicted objects above the threshold
    p_probs = p.sigmoid()
    n_pred_objects = (p_probs > pred_threshold).sum(dim=1).cpu().numpy()
    
    # --- Step 4: Assemble the DataFrame ---
    df = pd.DataFrame(per_sample_losses)
    
    # Add metrics
    df['n_gt'] = n_gt_objects
    df['n_pred'] = n_pred_objects
    
    # Add raw data for easy inspection (storing arrays in cells)
    df['P_ground_truth'] = list(P.cpu().numpy().astype(int))
    df['p_predicted_probs'] = list(np.round(p_probs.cpu().numpy(), 2))
    df['matchings'] = list(matchings.cpu().numpy())
    df['cost'] = list(cost.cpu().numpy())
    
    # Reorder columns for better readability
    cols_order = [
        'n_gt', 'n_pred', 'loss_class', 'loss_z_attr', 'loss_a_attr',
        'P_ground_truth', 'p_predicted_probs', 'matchings', 'cost'
    ]
    
    return df[cols_order]