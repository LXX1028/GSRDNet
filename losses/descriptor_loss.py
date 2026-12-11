"""Descriptor sampling and contrastive descriptor loss for GSRD-Net."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from utils.geometry import pixel_to_normalized


def sample_scalar_map(
    scalar_map: torch.Tensor,
    points_xy: torch.Tensor,
    image_size: tuple[int, int] = (256, 256),
    align_corners: bool = True,
) -> torch.Tensor:
    """Sample BxN values from a Bx1xHxW scalar map at image-coordinate points."""
    if scalar_map.ndim != 4 or scalar_map.shape[1] != 1:
        raise ValueError("scalar_map must be shaped Bx1xHxW")
    if points_xy.ndim != 3 or points_xy.shape[-1] != 2:
        raise ValueError("points_xy must be shaped BxNx2")
    height, width = image_size
    grid = pixel_to_normalized(points_xy.to(scalar_map.dtype), height, width, align_corners).unsqueeze(2)
    sampled = F.grid_sample(scalar_map, grid, mode="bilinear", padding_mode="zeros", align_corners=align_corners)
    return sampled.squeeze(1).squeeze(-1)


def sample_descriptors(
    feature_map: torch.Tensor,
    points_xy: torch.Tensor,
    image_size: tuple[int, int] = (256, 256),
    align_corners: bool = True,
) -> torch.Tensor:
    """Sample BxNxC descriptors from a BxCxHxW feature map."""
    if feature_map.ndim != 4:
        raise ValueError("feature_map must be shaped BxCxHxW")
    if points_xy.ndim != 3 or points_xy.shape[-1] != 2:
        raise ValueError("points_xy must be shaped BxNx2")
    height, width = image_size
    grid = pixel_to_normalized(points_xy.to(feature_map.dtype), height, width, align_corners).unsqueeze(2)
    sampled = F.grid_sample(feature_map, grid, mode="bilinear", padding_mode="zeros", align_corners=align_corners)
    sampled = sampled.squeeze(-1).transpose(1, 2).contiguous()
    return F.normalize(sampled, p=2, dim=-1)


def bidirectional_contrastive_loss(
    descriptors_ir: torch.Tensor,
    descriptors_vis: torch.Tensor,
    valid: torch.Tensor,
    temperature: float = 0.05,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Average symmetric InfoNCE over image pairs with at least two valid points."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    valid = valid.bool()
    losses = []
    matched_values = []
    negative_values = []
    acc_ir = []
    acc_vis = []
    for batch in range(descriptors_ir.shape[0]):
        keep = torch.nonzero(valid[batch], as_tuple=False).flatten()
        # A pair needs at least one positive and one in-image negative.
        if keep.numel() < 2:
            continue
        ir = F.normalize(descriptors_ir[batch, keep], p=2, dim=-1)
        vis = F.normalize(descriptors_vis[batch, keep], p=2, dim=-1)
        logits = ir @ vis.t() / temperature
        labels = torch.arange(keep.numel(), device=logits.device)
        losses.append(0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)))
        sim = logits.detach() * temperature
        matched = sim.diag()
        negative = sim.masked_fill(torch.eye(len(sim), dtype=torch.bool, device=sim.device), -1e4).max(dim=1).values
        matched_values.append(matched.mean())
        negative_values.append(negative.mean())
        acc_ir.append((sim.argmax(dim=1) == labels).float().mean())
        acc_vis.append((sim.argmax(dim=0) == labels).float().mean())
    if not losses:
        zero = (descriptors_ir.sum() + descriptors_vis.sum()) * 0.0
        metrics = {
            "matched_similarity": zero.detach(),
            "hard_negative_similarity": zero.detach(),
            "similarity_margin": zero.detach(),
            "acc_ir_to_vis": zero.detach(),
            "acc_vis_to_ir": zero.detach(),
        }
        return zero, metrics
    # Eligible image pairs receive equal weight, regardless of valid-point count.
    loss = torch.stack(losses).mean()
    matched = torch.stack(matched_values).mean()
    negative = torch.stack(negative_values).mean()
    metrics = {
        "matched_similarity": matched.detach(),
        "hard_negative_similarity": negative.detach(),
        "similarity_margin": (matched - negative).detach(),
        "acc_ir_to_vis": torch.stack(acc_ir).mean().detach(),
        "acc_vis_to_ir": torch.stack(acc_vis).mean().detach(),
    }
    return loss, metrics


class DescriptorLoss(nn.Module):
    """Return unweighted InfoNCE; its coefficient is applied by the trainer."""

    def __init__(self, temperature: float = 0.05) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, descriptors_ir: torch.Tensor, descriptors_vis: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
        loss_contrastive, metrics = bidirectional_contrastive_loss(descriptors_ir, descriptors_vis, valid, self.temperature)
        return {"loss_descriptor": loss_contrastive, "loss_contrastive": loss_contrastive, **metrics}
