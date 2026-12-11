"""Structure targets and losses; proxy targets are used only during training."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from utils.geometry import warp_image


def _safe_unit(value: torch.Tensor, epsilon: float = 1e-6, for_prediction: bool = False) -> torch.Tensor:
    value = torch.nan_to_num(value, nan=0.0, posinf=1.0, neginf=0.0)
    if for_prediction:
        return value.clamp(epsilon, 1.0 - epsilon)
    return value.clamp(0.0, 1.0)


def grayscale(image: torch.Tensor) -> torch.Tensor:
    if image.ndim != 4 or image.shape[1] not in (1, 3):
        raise ValueError("image must be shaped Bx1xHxW or Bx3xHxW")
    if image.shape[1] == 1:
        return image
    return 0.299 * image[:, :1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]


def _gaussian_kernel(size: int, sigma: float, device, dtype) -> torch.Tensor:
    if size < 3 or size % 2 == 0:
        raise ValueError("gaussian_size must be an odd integer >= 3")
    if sigma <= 0:
        raise ValueError("gaussian_sigma must be positive")
    offset = torch.arange(size, device=device, dtype=dtype) - size // 2
    kernel_1d = torch.exp(-(offset * offset) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(1e-12)
    return (kernel_1d[:, None] * kernel_1d[None, :]).view(1, 1, size, size)


def normalized_sobel_response(
    image: torch.Tensor,
    gaussian_size: int = 5,
    gaussian_sigma: float = 1.0,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Return detached Bx1xHxW Sobel responses scaled by each image maximum."""
    gray = grayscale(image)
    kernel = _gaussian_kernel(gaussian_size, gaussian_sigma, gray.device, gray.dtype)
    pad = gaussian_size // 2
    smooth = F.conv2d(F.pad(gray, (pad, pad, pad, pad), mode="reflect"), kernel)
    gx = smooth.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3) / 8.0
    gy = smooth.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3) / 8.0
    padded = F.pad(smooth, (1, 1, 1, 1), mode="reflect")
    dx = F.conv2d(padded, gx)
    dy = F.conv2d(padded, gy)
    magnitude = torch.sqrt(dx.square() + dy.square() + epsilon * epsilon)
    high = magnitude.flatten(1).max(dim=1, keepdim=True).values.view(-1, 1, 1, 1)
    return _safe_unit(magnitude / high.clamp_min(epsilon), epsilon).detach()


def balanced_bce(prediction: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """BCE with per-image foreground/background balancing for sparse structure maps."""
    prediction = _safe_unit(prediction, epsilon, for_prediction=True)
    target = _safe_unit(target, epsilon)
    foreground = target.mean(dim=(-2, -1), keepdim=True).clamp(0.01, 0.99)
    weights = target * (0.5 / foreground) + (1.0 - target) * (0.5 / (1.0 - foreground))
    weights = weights / weights.mean(dim=(-2, -1), keepdim=True).clamp_min(epsilon)
    return (F.binary_cross_entropy(prediction, target, reduction="none") * weights).mean()


def dice_loss(prediction: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    prediction = _safe_unit(prediction, epsilon)
    target = _safe_unit(target, epsilon)
    intersection = (prediction * target).sum(dim=(-2, -1))
    denominator = prediction.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return (1.0 - (2.0 * intersection + epsilon) / (denominator + epsilon)).mean()


def masked_l1(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return (prediction - target).abs().mean()
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)
    mask = mask.to(dtype=prediction.dtype).expand_as(prediction)
    return ((prediction - target).abs() * mask).sum() / mask.sum().clamp_min(1.0)


class StructureLoss(nn.Module):
    """BCE/Dice co-response supervision with aligned response consistency."""

    def __init__(
        self,
        alpha: float = 1.0,
        consistency_weight: float = 0.5,
        dice_weight: float = 0.3,
        bce_weight: float = 1.0,
        gaussian_size: int = 5,
        gaussian_sigma: float = 1.0,
        epsilon: float = 1e-6,
        enabled: bool = True,
        target_type: str = "normalized_sobel",
        external_prior_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.consistency_weight = float(consistency_weight)
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.gaussian_size = int(gaussian_size)
        self.gaussian_sigma = float(gaussian_sigma)
        self.epsilon = float(epsilon)
        self.enabled = bool(enabled)
        self.target_type = str(target_type)
        self.external_prior_enabled = bool(external_prior_enabled)
        if self.target_type != "normalized_sobel":
            raise ValueError("The final prior is normalized_sobel (per-image maximum).")

    def _edge(self, image: torch.Tensor) -> torch.Tensor:
        return normalized_sobel_response(
            image, gaussian_size=self.gaussian_size,
            gaussian_sigma=self.gaussian_sigma, epsilon=self.epsilon,
        )

    def forward(
        self,
        structure_ir: torch.Tensor,
        structure_vis_t: torch.Tensor,
        image_ir: torch.Tensor,
        image_vis_t: torch.Tensor,
        transform: torch.Tensor,
        inverse_transform: torch.Tensor,
        valid_back_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        structure_ir = _safe_unit(structure_ir, self.epsilon)
        structure_vis_t = _safe_unit(structure_vis_t, self.epsilon)

        if valid_back_mask is not None and valid_back_mask.ndim == 3:
            valid_back_mask = valid_back_mask.unsqueeze(1)
        valid_back = None if valid_back_mask is None else valid_back_mask.to(structure_ir.dtype)

        structure_vis_back = warp_image(structure_vis_t, inverse_transform, align_corners=True)
        loss_consistency = masked_l1(structure_ir, structure_vis_back, valid_back_mask)

        external_active = self.enabled and self.external_prior_enabled
        if external_active:
            edge_ir = self._edge(image_ir)
            edge_vis_t = self._edge(image_vis_t)
            edge_vis_back = warp_image(edge_vis_t, inverse_transform, align_corners=True)
            edge_ir_to_vis = warp_image(edge_ir, transform, align_corners=True)

            prior_ir = torch.sqrt((edge_ir * edge_vis_back).clamp_min(0.0))
            # Mask the IR target only; BCE/Dice still average over the full maps.
            if valid_back is not None:
                prior_ir = prior_ir * valid_back
            prior_vis_t = torch.sqrt((edge_vis_t * edge_ir_to_vis).clamp_min(0.0))

            shared_bce = 0.5 * (
                balanced_bce(structure_ir, prior_ir, self.epsilon)
                + balanced_bce(structure_vis_t, prior_vis_t, self.epsilon)
            )
            shared_dice = 0.5 * (
                dice_loss(structure_ir, prior_ir, self.epsilon)
                + dice_loss(structure_vis_t, prior_vis_t, self.epsilon)
            )
            shared_bce_weighted = self.bce_weight * shared_bce
            loss_shared = shared_bce_weighted + self.dice_weight * shared_dice

        else:
            zero = structure_ir.sum() * 0.0
            edge_ir = torch.zeros_like(structure_ir).detach()
            edge_vis_t = torch.zeros_like(structure_vis_t).detach()
            prior_ir = torch.zeros_like(structure_ir).detach()
            prior_vis_t = torch.zeros_like(structure_vis_t).detach()
            loss_shared = zero
            shared_bce = zero
            shared_bce_weighted = zero
            shared_dice = zero

        if self.enabled:
            loss = self.alpha * loss_shared + self.consistency_weight * loss_consistency
        else:
            loss = structure_ir.sum() * 0.0
        return {
            "loss_structure": loss,
            "loss_shared": loss_shared,
            "loss_shared_bce": shared_bce_weighted,
            "loss_shared_bce_raw": shared_bce,
            "loss_shared_dice": shared_dice,
            "loss_consistency": loss_consistency,
            "shared_prior_ir": prior_ir.detach(),
            "shared_prior_vis_t": prior_vis_t.detach(),
            "edge_ir": edge_ir.detach(),
            "edge_vis_t": edge_vis_t.detach(),
            "structure_vis_back": structure_vis_back.detach(),
            "structure_ir_mean": structure_ir.mean().detach(),
            "structure_ir_std": structure_ir.std(unbiased=False).detach(),
            "structure_vis_mean": structure_vis_t.mean().detach(),
            "structure_vis_std": structure_vis_t.std(unbiased=False).detach(),
            "shared_prior_mean": prior_ir.mean().detach(),
            "shared_prior_std": prior_ir.std(unbiased=False).detach(),
        }
