import torch
from torch import nn
import torch.nn.functional as F
from typing import Optional


def _valid_group_count(channels: int, max_groups: int = 8) -> int:
    """Choose the largest safe GroupNorm group count up to max_groups."""
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvNormAct(nn.Module):
    """Conv2d followed by GroupNorm and SiLU activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.GroupNorm(_valid_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Stem(nn.Module):
    """Modality-specific shallow feature extractor."""

    def __init__(self, in_channels: int, out_channels: int = 32) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            ConvNormAct(in_channels, out_channels, kernel_size=3),
            ConvNormAct(out_channels, out_channels, kernel_size=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ResBlock(nn.Module):
    """Two-layer residual block with optional channel projection."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(in_channels, out_channels, kernel_size=3)
        self.conv2 = ConvNormAct(out_channels, out_channels, kernel_size=3)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x)) + self.shortcut(x)


class Downsample(nn.Module):
    """Downsample spatial size by 2 while changing channel width."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.down = ConvNormAct(in_channels, out_channels, kernel_size=3, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)


class LKA(nn.Module):
    """Large-kernel spatial context enhancement block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=7, padding=9, dilation=3, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.attention(x)


class ResidualLKA(nn.Module):
    """Residual context enhancement: x + gamma * LKA(x), gamma initialized to 0.1."""

    def __init__(self, channels: int, use_lka: bool = True) -> None:
        super().__init__()
        self.use_lka = bool(use_lka)
        self.lka = LKA(channels) if self.use_lka else nn.Identity()
        if self.use_lka:
            self.gamma = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
        else:
            self.register_parameter("gamma", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_lka:
            return x
        return x + self.gamma * self.lka(x)


class UpConcatBlock(nn.Module):
    """Decoder upsample, skip concatenation, and convolutional fusion."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = ConvNormAct(in_channels + skip_channels, out_channels, kernel_size=3)
        self.res = ResBlock(out_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.res(self.conv(x))
