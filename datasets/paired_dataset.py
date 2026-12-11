
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class PairedImageDataset(Dataset):
    """Load aligned IR/RGB pairs with common filename stems from root/split."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        image_size: int = 256,
        irr_folder: str = "irr",
        rgb_folder: str = "rgb",
        match_by_name: bool = True,
    ) -> None:
        super().__init__()

        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.irr_folder = irr_folder
        self.rgb_folder = rgb_folder
        self.match_by_name = match_by_name

        self.split_dir = self.root / split
        self.irr_dir = self.split_dir / irr_folder
        self.rgb_dir = self.split_dir / rgb_folder

        if not self.irr_dir.exists():
            raise FileNotFoundError(f"IRR directory not found: {self.irr_dir}")

        if not self.rgb_dir.exists():
            raise FileNotFoundError(f"RGB directory not found: {self.rgb_dir}")

        self.samples = self._build_pairs()

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No paired samples found in split: {self.split_dir}"
            )

        print(
            f"[PairedImageDataset] split={split}, "
            f"samples={len(self.samples)}, "
            f"irr_dir={self.irr_dir}, rgb_dir={self.rgb_dir}"
        )

    @staticmethod
    def _is_image_file(path: Path) -> bool:
        return path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]

    def _list_images(self, folder: Path) -> List[Path]:
        files = [p for p in folder.iterdir() if p.is_file() and self._is_image_file(p)]
        return sorted(files)

    def _build_pairs(self) -> List[Dict[str, Path]]:
        irr_files = self._list_images(self.irr_dir)
        rgb_files = self._list_images(self.rgb_dir)

        if self.match_by_name:
            irr_dict = {p.stem: p for p in irr_files}
            rgb_dict = {p.stem: p for p in rgb_files}

            common_names = sorted(list(set(irr_dict.keys()) & set(rgb_dict.keys())))

            samples = []
            for name in common_names:
                samples.append(
                    {
                        "name": name,
                        "irr": irr_dict[name],
                        "rgb": rgb_dict[name],
                    }
                )

            return samples

        min_len = min(len(irr_files), len(rgb_files))
        samples = []
        for i in range(min_len):
            samples.append(
                {
                    "name": irr_files[i].stem,
                    "irr": irr_files[i],
                    "rgb": rgb_files[i],
                }
            )

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _load_irr(self, path: Path) -> torch.Tensor:
        """Return a grayscale float tensor [1, H, W] in [0, 1]."""
        img = Image.open(path).convert("L")

        if self.image_size > 0:
            img = img.resize(
                (self.image_size, self.image_size),
                Image.BILINEAR,
            )

        arr = np.array(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0)

        return tensor

    def _load_rgb(self, path: Path) -> torch.Tensor:
        """Return an RGB float tensor [3, H, W] in [0, 1]."""
        img = Image.open(path).convert("RGB")

        if self.image_size > 0:
            img = img.resize(
                (self.image_size, self.image_size),
                Image.BILINEAR,
            )

        arr = np.array(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        return tensor

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        item = self.samples[idx]

        irr = self._load_irr(item["irr"])
        rgb = self._load_rgb(item["rgb"])

        return {
            "irr": irr,
            "rgb": rgb,
            "name": item["name"],
            "irr_path": str(item["irr"]),
            "rgb_path": str(item["rgb"]),
        }
