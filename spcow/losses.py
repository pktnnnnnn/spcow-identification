from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def pairwise_distance_matrix(
    embeddings: torch.Tensor,
    squared: bool = False,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Compute pairwise Euclidean distance matrix.

    Args:
        embeddings: Tensor of shape [B, D]
        squared: If True, return squared Euclidean distance
        eps: numerical stability

    Returns:
        dist: Tensor of shape [B, B]
    """
    # ||a - b||^2 = ||a||^2 - 2 a.b + ||b||^2
    dot_product = embeddings @ embeddings.t()
    sq_norm = torch.diag(dot_product)

    dist_sq = sq_norm.unsqueeze(1) - 2.0 * dot_product + sq_norm.unsqueeze(0)
    dist_sq = torch.clamp(dist_sq, min=0.0)

    if squared:
        return dist_sq

    dist = torch.sqrt(dist_sq + eps)

    # keep diagonal exactly zero
    dist = dist * (1.0 - torch.eye(dist.size(0), device=dist.device, dtype=dist.dtype))
    return dist


class BatchHardTripletLoss(nn.Module):
    """
    Batch-hard triplet loss.

    For each anchor:
      - hardest positive = farthest sample with same label
      - hardest negative = closest sample with different label

    Loss_i = relu(d(ap) - d(an) + margin)

    Expects:
      embeddings: [B, D]
      labels: [B]
    """

    def __init__(
        self,
        margin: float = 0.2,
        squared: bool = False,
    ) -> None:
        super().__init__()
        self.margin = margin
        self.squared = squared

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        Returns:
            loss: scalar tensor
            stats: dict with useful logging numbers
        """
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must have shape [B, D], got {embeddings.shape}")
        if labels.ndim != 1:
            raise ValueError(f"labels must have shape [B], got {labels.shape}")
        if embeddings.size(0) != labels.size(0):
            raise ValueError("embeddings and labels batch size must match")

        device = embeddings.device
        batch_size = embeddings.size(0)

        dist_mat = pairwise_distance_matrix(embeddings, squared=self.squared)

        labels = labels.view(-1)
        same = labels.unsqueeze(0) == labels.unsqueeze(1)   # [B, B]
        diff = ~same

        # exclude self-comparison from positives
        eye = torch.eye(batch_size, device=device, dtype=torch.bool)
        pos_mask = same & ~eye
        neg_mask = diff

        # hardest positive: max distance among positives
        pos_dist = dist_mat.masked_fill(~pos_mask, float("-inf"))
        hardest_pos, _ = pos_dist.max(dim=1)

        # hardest negative: min distance among negatives
        neg_dist = dist_mat.masked_fill(~neg_mask, float("inf"))
        hardest_neg, _ = neg_dist.min(dim=1)

        # valid anchors must have at least one positive and one negative
        valid_pos = pos_mask.any(dim=1)
        valid_neg = neg_mask.any(dim=1)
        valid = valid_pos & valid_neg

        if not valid.any():
            loss = embeddings.sum() * 0.0
            stats = {
                "loss": 0.0,
                "mean_hardest_pos": 0.0,
                "mean_hardest_neg": 0.0,
                "num_valid_anchors": 0,
                "frac_nonzero_loss": 0.0,
            }
            return loss, stats

        hardest_pos = hardest_pos[valid]
        hardest_neg = hardest_neg[valid]

        triplet_losses = F.relu(hardest_pos - hardest_neg + self.margin)
        loss = triplet_losses.mean()

        stats = {
            "loss": float(loss.detach().item()),
            "mean_hardest_pos": float(hardest_pos.detach().mean().item()),
            "mean_hardest_neg": float(hardest_neg.detach().mean().item()),
            "num_valid_anchors": int(valid.sum().item()),
            "frac_nonzero_loss": float((triplet_losses > 0).float().mean().item()),
        }
        return loss, stats