import torch
from torch import nn
import torch.nn.functional as F
from typing import Dict

from .blocks import Downsample, ResBlock, ResidualLKA, Stem, UpConcatBlock


class GSRDNet(nn.Module):
    """Modality-specific stems and a shared encoder-decoder with two heads."""

    def __init__(
        self,
        ir_channels: int = 1,
        rgb_channels: int = 3,
        base_channels: int = 32,
        descriptor_dim: int = 128,
        use_lka: bool = True,
    ) -> None:
        super().__init__()
        self.use_lka = bool(use_lka)

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 6

        self.ir_stem = Stem(ir_channels, c1)
        self.rgb_stem = Stem(rgb_channels, c1)

        self.enc1 = ResBlock(c1, c1)
        self.down1 = Downsample(c1, c2)
        self.enc2 = ResBlock(c2, c2)
        self.down2 = Downsample(c2, c3)
        self.enc3 = nn.Sequential(ResBlock(c3, c3), ResidualLKA(c3, use_lka=self.use_lka))
        self.down3 = Downsample(c3, c4)
        self.enc4 = nn.Sequential(ResBlock(c4, c4), ResidualLKA(c4, use_lka=self.use_lka))

        self.dec3 = UpConcatBlock(c4, c3, c3)
        self.dec2 = UpConcatBlock(c3, c2, c2)
        self.dec1 = UpConcatBlock(c2, c1, c1)

        self.structure_head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.descriptor_head = nn.Sequential(
            nn.Conv2d(c3, c3, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c3, descriptor_dim, kernel_size=1),
        )

    def _select_stem(self, modality: str) -> nn.Module:
        modality = modality.lower()
        if modality == "ir":
            return self.ir_stem
        if modality == "rgb":
            return self.rgb_stem
        raise ValueError(f"Unsupported modality: {modality}. Expected 'ir' or 'rgb'.")

    def _encode_to_e3_input(self, x: torch.Tensor, modality: str):
        stem = self._select_stem(modality)
        x = stem(x)
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3_input = self.down2(e2)
        return e1, e2, e3_input

    def _decode_heads(
        self,
        e1: torch.Tensor,
        e2: torch.Tensor,
        e3: torch.Tensor,
        e4: torch.Tensor,
        return_intermediate: bool = False,
    ) -> Dict[str, torch.Tensor]:
        d4 = e4
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        # D1 is full resolution; D3 retains quarter-resolution descriptor features.
        structure_map = self.structure_head(d1)
        feature_map = self.descriptor_head(d3)
        feature_map = F.normalize(feature_map, p=2, dim=1)

        output = {"structure": structure_map, "feature": feature_map}
        if return_intermediate:
            output.update({"e2": e2, "e3": e3, "e4": e4, "d3": d3})
        return output

    def forward(self, x: torch.Tensor, modality: str, return_intermediate: bool = False) -> Dict[str, torch.Tensor]:
        e1, e2, e3_input = self._encode_to_e3_input(x, modality)
        e3 = self.enc3(e3_input)
        e4 = self.enc4(self.down3(e3))
        return self._decode_heads(e1, e2, e3, e4, return_intermediate=return_intermediate)

    def forward_pair(self, ir: torch.Tensor, vis: torch.Tensor, return_intermediate: bool = False):
        # Both images use the same backbone and heads, without feature fusion.
        return {
            "ir": self.forward(ir, "ir", return_intermediate=return_intermediate),
            "vis": self.forward(vis, "rgb", return_intermediate=return_intermediate),
        }
