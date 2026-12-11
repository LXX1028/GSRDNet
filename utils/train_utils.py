"""Training configuration, seeds, batches and running statistics."""
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.totals = {}
        self.count = 0

    def update(self, values):
        self.count += 1
        for key, value in values.items():
            if value is None:
                continue
            self.totals[key] = self.totals.get(key, 0.0) + float(value)

    def average(self):
        if self.count == 0:
            return {}
        return {key: value / self.count for key, value in self.totals.items()}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

def load_yaml(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)

def ensure_dirs(output_dir):
    output_dir = Path(output_dir)
    checkpoints = output_dir / "checkpoints"
    visualizations = output_dir / "visualizations"
    logs = output_dir / "logs"
    for path in (output_dir, checkpoints, visualizations, logs):
        path.mkdir(parents=True, exist_ok=True)
    return {"root": output_dir, "checkpoints": checkpoints, "visualizations": visualizations, "logs": logs}

def prepare_pair_batch(batch, device, image_size=256):
    if isinstance(batch, dict):
        ir = batch.get("irr", batch.get("ir"))
        vis = batch.get("rgb", batch.get("vis", batch.get("visible")))
    elif isinstance(batch, (list, tuple)) and len(batch) >= 2:
        ir, vis = batch[0], batch[1]
    else:
        raise ValueError("Unsupported dataset batch format")
    if ir is None or vis is None:
        raise ValueError("Batch must contain IR and VIS tensors")
    ir = ir.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    vis = vis.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    if ir.ndim == 3:
        ir = ir.unsqueeze(0)
    if vis.ndim == 3:
        vis = vis.unsqueeze(0)
    if ir.shape[1] == 3:
        ir = ir.mean(dim=1, keepdim=True)
    if vis.shape[1] == 1:
        vis = vis.repeat(1, 3, 1, 1)
    if ir.shape[-2:] != (image_size, image_size):
        ir = F.interpolate(ir, size=(image_size, image_size), mode="bilinear", align_corners=False)
    if vis.shape[-2:] != (image_size, image_size):
        vis = F.interpolate(vis, size=(image_size, image_size), mode="bilinear", align_corners=False)
    if ir.shape[1] != 1 or vis.shape[1] != 3:
        raise ValueError(f"Expected IR Bx1xHxW and VIS Bx3xHxW, got {tuple(ir.shape)} and {tuple(vis.shape)}")
    return ir.contiguous(), vis.contiguous()
