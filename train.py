"""Train GSRD-Net with joint structure and descriptor supervision."""
from __future__ import annotations

import argparse
import csv
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets import PairedImageDataset
from losses import DescriptorLoss, StructureLoss, sample_descriptors
from models import GSRDNet
from utils.train_utils import AverageMeter, set_seed, load_yaml, ensure_dirs, prepare_pair_batch
from utils.run_tracking import freeze_run_state
from utils.visualization import save_png
from utils.geometry import (
    get_valid_correspondence_mask,
    random_affine_warp,
    sample_random_points,
    transform_points,
    warp_image,
)












CSV_FIELDS = [
    "epoch", "split", "phase", "descriptor_weight", "loss", "loss_structure", "loss_descriptor",
    "loss_shared", "loss_shared_bce", "loss_shared_dice", "loss_consistency",
    "loss_contrastive", "matched_similarity", "hard_negative_similarity", "similarity_margin",
    "acc_ir_to_vis", "acc_vis_to_ir", "structure_ir_mean", "structure_ir_std", "structure_vis_mean",
    "structure_vis_std", "shared_prior_mean", "shared_prior_std", "num_valid_points",
    "shared_encoder_grad_norm", "shared_decoder_grad_norm", "structure_head_grad_norm",
    "descriptor_head_grad_norm", "lr", "use_lka", "consistency_weight",
    "lambda_structure", "dice_weight", "bce_weight", "contrastive_weight", "temperature",
    "best_updated", "checkpoint_saved", "seconds",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GSRD-Net")
    parser.add_argument("--config", default="configs/gsrd_net.yaml")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--num_points", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--grad_clip", type=float, default=None)
    parser.add_argument("--save_interval", type=int, default=None)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_val_batches", type=int, default=None)
    parser.add_argument("--resume", default=None, help="Optional checkpoint to resume optimizer/model state.")
    parser.add_argument("--data_root", default=None, help="Paired dataset root with train/val splits.")
    return parser.parse_args()


def scalar(value) -> float:
    if torch.is_tensor(value):
        return float(value.detach().float().cpu())
    return float(value)


def append_csv(path: Path, row: dict) -> None:
    exists = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})


def append_text_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(text.rstrip() + "\n")


def build_model(config: dict, device: torch.device) -> GSRDNet:
    model_cfg = config.get("model", {})
    network_cfg = config.get("network", {})
    return GSRDNet(
        ir_channels=int(model_cfg.get("ir_channels", 1)),
        rgb_channels=int(model_cfg.get("rgb_channels", 3)),
        base_channels=int(model_cfg.get("base_channels", 32)),
        descriptor_dim=int(model_cfg.get("descriptor_dim", 128)),
        use_lka=bool(network_cfg.get("use_lka", True)),
    ).to(device)


def validate_loss_config(config: dict) -> None:
    """Reject unsupported nonzero Nonshared loss settings."""
    weight = config.get("loss", {}).get("structure", {}).get("nonshared_weight", 0.0)
    if float(weight) != 0.0:
        raise ValueError(
            "Nonshared loss has been removed. Only a missing or zero "
            "nonshared_weight is compatible; use archived code for nonzero historical experiments."
        )


def build_criteria(config: dict, device: torch.device):
    validate_loss_config(config)
    loss_cfg = config.get("loss", {})
    structure_cfg = loss_cfg.get("structure", {})
    descriptor_cfg = loss_cfg.get("descriptor", {})
    total_cfg = loss_cfg.get("total", {})
    structure = StructureLoss(
        alpha=float(structure_cfg.get("alpha", 1.0)),
        consistency_weight=float(structure_cfg.get("consistency_weight", 0.5)),
        dice_weight=float(structure_cfg.get("dice_weight", 0.3)),
        bce_weight=float(structure_cfg.get("bce_weight", 1.0)),
        gaussian_size=int(structure_cfg.get("gaussian_size", 5)),
        gaussian_sigma=float(structure_cfg.get("gaussian_sigma", 1.0)),
        epsilon=float(structure_cfg.get("epsilon", 1e-6)),
        enabled=bool(structure_cfg.get("enabled", True)),
        target_type=str(structure_cfg.get("target_type", "normalized_sobel")),
        external_prior_enabled=bool(structure_cfg.get("external_prior_enabled", True)),
    ).to(device)
    descriptor = DescriptorLoss(
        temperature=float(descriptor_cfg.get("temperature", 0.05)),
    ).to(device)
    weights = {
        "lambda_structure": float(total_cfg.get("lambda_structure", 1.0)),
        "lambda_contrastive": float(descriptor_cfg.get("contrastive_weight", 0.5)),
    }
    return structure, descriptor, weights


def print_environment(device: torch.device) -> None:
    conda_env = os.environ.get("CONDA_DEFAULT_ENV", "")
    cuda_available = torch.cuda.is_available()
    info = [
        f"conda_env={conda_env}",
        f"python={sys.executable}",
        f"python_version={platform.python_version()}",
        f"torch={torch.__version__}",
        f"cuda_available={cuda_available}",
        f"torch_cuda={torch.version.cuda}",
        f"device={torch.cuda.get_device_name(0) if cuda_available else 'CPU'}",
        f"cwd={Path.cwd()}",
    ]
    for line in info:
        print(line)
    if device.type == "cuda" and not cuda_available:
        raise RuntimeError("CUDA training requested but torch.cuda.is_available() is False")


def module_grad_norm(model: torch.nn.Module, prefixes: tuple[str, ...]) -> float:
    total = 0.0
    found = False
    for name, parameter in model.named_parameters():
        if not any(name.startswith(prefix) for prefix in prefixes):
            continue
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach()
        if not torch.isfinite(grad).all():
            return float("inf")
        total += float(grad.float().pow(2).sum().cpu())
        found = True
    return total ** 0.5 if found else 0.0


def collect_grad_norms(model: torch.nn.Module) -> dict:
    return {
        "shared_encoder_grad_norm": module_grad_norm(model, ("enc", "down")),
        "shared_decoder_grad_norm": module_grad_norm(model, ("dec",)),
        "structure_head_grad_norm": module_grad_norm(model, ("structure_head",)),
        "descriptor_head_grad_norm": module_grad_norm(model, ("descriptor_head",)),
    }


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, global_step: int,
                    best_val_loss: float, config: dict, metrics: dict, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_loss": float(best_val_loss),
        "config": config,
        "metrics": metrics,
        "seed": int(seed),
    }, path)


def load_resume(path: Path, model, optimizer, scheduler, device) -> tuple[int, int, float]:
    checkpoint = torch.load(str(path), map_location=device)
    if "config" not in checkpoint:
        raise ValueError("Resume checkpoint lacks its training config; loss identity cannot be verified.")
    validate_loss_config(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return int(checkpoint.get("epoch", 0)), int(checkpoint.get("global_step", 0)), float(checkpoint.get("best_val_loss", float("inf")))


def zero_descriptor_result(reference: torch.Tensor) -> dict:
    zero = reference.sum() * 0.0
    return {
        "loss_descriptor": zero,
        "loss_contrastive": zero,
        "matched_similarity": zero.detach(),
        "hard_negative_similarity": zero.detach(),
        "similarity_margin": zero.detach(),
        "acc_ir_to_vis": zero.detach(),
        "acc_vis_to_ir": zero.detach(),
        "num_valid_points": zero.detach(),
    }


def forward_registration_pair(model, ir: torch.Tensor, vis_t: torch.Tensor):
    return model(ir, "ir"), model(vis_t, "rgb")


def make_batch_result(model, criteria, batch, config, device, num_points: int, descriptor_weight: float) -> dict:
    structure_criterion, descriptor_criterion, loss_weights = criteria
    image_size = int(config.get("data", {}).get("image_size", 256))
    geometry = config.get("geometry", {})
    ir, vis = prepare_pair_batch(batch, device, image_size)
    warped = random_affine_warp(
        vis,
        rotation_degrees=float(geometry.get("rotation_degrees", 10.0)),
        translation_pixels=float(geometry.get("translation_pixels", 25.6)),
        scale_range=(float(geometry.get("scale_min", 0.88)), float(geometry.get("scale_max", 1.12))),
        align_corners=True,
    )
    vis_t = warped["warped"]
    transform = warped["transform"]
    inverse = warped["inverse_transform"]
    valid = warped["valid_mask"]
    valid_back = warp_image(valid.float(), inverse, mode="nearest", align_corners=True) > 0.5
    out_ir, out_vis = forward_registration_pair(model, ir, vis_t)
    structure_result = structure_criterion(
        structure_ir=out_ir["structure"],
        structure_vis_t=out_vis["structure"],
        image_ir=ir,
        image_vis_t=vis_t,
        transform=transform,
        inverse_transform=inverse,
        valid_back_mask=valid_back,
    )

    if descriptor_weight > 0.0:
        points_ir = sample_random_points(ir.shape[0], num_points, image_size, image_size, border=8, device=device, dtype=ir.dtype)
        points_vis = transform_points(points_ir, transform)
        # Training GT supplies corresponding positions, not detector predictions.
        valid_points = get_valid_correspondence_mask(
            points_ir, points_vis, image_size, image_size, border=8,
            warped_valid_mask=valid, align_corners=True,
        )
        descriptors_ir = sample_descriptors(out_ir["feature"], points_ir, (image_size, image_size))
        descriptors_vis = sample_descriptors(out_vis["feature"], points_vis, (image_size, image_size))
        descriptor_result = descriptor_criterion(descriptors_ir, descriptors_vis, valid_points)
        descriptor_result["num_valid_points"] = valid_points.sum().detach()
    else:
        descriptor_result = zero_descriptor_result(out_ir["feature"])

    result = {**structure_result, **descriptor_result}
    result["loss"] = (
        loss_weights["lambda_structure"] * result["loss_structure"]
        + descriptor_weight * loss_weights["lambda_contrastive"] * result["loss_descriptor"]
    )
    result["_visual"] = {
        "ir": ir.detach(),
        "vis_t": vis_t.detach(),
        "structure_ir": out_ir["structure"].detach(),
        "structure_vis_t": out_vis["structure"].detach(),
        "shared_prior_ir": result["shared_prior_ir"].detach(),
        "structure_vis_back": result["structure_vis_back"].detach(),
    }
    return result


def run_epoch(model, loader, criteria, optimizer, config, device, num_points: int,
              descriptor_weight: float, train: bool, max_batches=None, grad_clip: float = 5.0):
    model.train(train)
    meter = AverageMeter()
    last_visual = None
    first_grad_norms = None
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        with torch.set_grad_enabled(train):
            result = make_batch_result(model, criteria, batch, config, device, num_points, descriptor_weight)
            loss = result["loss"]
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if first_grad_norms is None:
                    first_grad_norms = collect_grad_norms(model)
                optimizer.step()
        values = {key: scalar(value) for key, value in result.items() if key in CSV_FIELDS and torch.is_tensor(value)}
        if train and first_grad_norms is not None:
            values.update(first_grad_norms)
        values["descriptor_weight"] = descriptor_weight
        meter.update(values)
        last_visual = result.get("_visual")
    averages = meter.average()
    if not averages:
        raise RuntimeError("No batches were processed")
    return averages, last_visual


def save_training_visuals(output_dir: Path, epoch: int, visual: dict | None) -> None:
    if visual is None:
        return
    epoch_dir = output_dir / "visualizations" / f"epoch_{epoch:03d}"
    save_png(epoch_dir / "ir.png", visual["ir"])
    save_png(epoch_dir / "vis_transformed.png", visual["vis_t"])
    save_png(epoch_dir / "structure_ir.png", visual["structure_ir"])
    save_png(epoch_dir / "structure_vis_transformed.png", visual["structure_vis_t"])
    save_png(epoch_dir / "structure_vis_back.png", visual["structure_vis_back"])
    shared_prior = visual.get("shared_prior_ir")
    if shared_prior is not None and torch.is_tensor(shared_prior) and float(shared_prior.abs().sum().cpu()) > 0.0:
        save_png(epoch_dir / "shared_prior_ir.png", shared_prior)
    else:
        (epoch_dir / "external_prior.txt").write_text("external_prior_enabled=false or target_type=none\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    validate_loss_config(config)
    if args.data_root:
        config["data"]["root"] = args.data_root
    train_cfg = config.get("training", {})
    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    print_environment(device)

    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 200))
    structure_only_epochs = int(train_cfg.get("structure_only_epochs", 0))
    if structure_only_epochs != 0 or train_cfg.get("training_strategy") != "single_stage_joint":
        raise ValueError("This release supports single-stage joint training only.")
    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg.get("batch_size", 8))
    num_workers = int(args.num_workers if args.num_workers is not None else train_cfg.get("num_workers", 4))
    lr = float(args.lr if args.lr is not None else train_cfg.get("learning_rate", 1e-4))
    weight_decay = float(args.weight_decay if args.weight_decay is not None else train_cfg.get("weight_decay", 1e-4))
    num_points = int(args.num_points if args.num_points is not None else train_cfg.get("num_points", 256))
    grad_clip = float(args.grad_clip if args.grad_clip is not None else train_cfg.get("grad_clip", 5.0))
    save_interval = int(args.save_interval if args.save_interval is not None else train_cfg.get("save_interval", 5))
    output_dir = Path(args.output_dir or train_cfg.get("output_dir", "results/final_framework/train"))
    final_best = Path(train_cfg.get("best_weight", "weights/final_framework/best.pth"))
    final_latest = Path(train_cfg.get("latest_weight", "weights/final_framework/latest.pth"))
    diagnostic_run = (
        epochs != int(train_cfg.get("epochs", 200))
        or structure_only_epochs != int(train_cfg.get("structure_only_epochs", 0))
        or args.max_train_batches is not None
        or args.max_val_batches is not None
    )

    if not diagnostic_run and not args.resume:
        for export in (final_best, final_latest):
            if export.exists():
                raise FileExistsError(f"Refusing to overwrite existing weights: {export}")
    dirs = ensure_dirs(output_dir)
    log_path = dirs["root"] / "train.log"
    metrics_path = dirs["root"] / "metrics.csv"
    if metrics_path.exists() or log_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing training outputs in {dirs['root']}")
    freeze_run_state(ROOT, dirs["root"], args.config, None, None, experiment_name=dirs["root"].name, method_name="GSRD-Net", command=" ".join(sys.argv), extra_metadata={"mode": "train", "seed": seed, "epochs": epochs, "structure_only_epochs": structure_only_epochs, "num_points": num_points})

    data_cfg = config["data"]
    image_size = int(data_cfg.get("image_size", 256))
    train_dataset = PairedImageDataset(data_cfg["root"], data_cfg.get("train_split", "train"), image_size)
    val_dataset = PairedImageDataset(data_cfg["root"], data_cfg.get("val_split", "val"), image_size)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=device.type == "cuda", drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device.type == "cuda", drop_last=False)

    model = build_model(config, device)
    criteria = build_criteria(config, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=float(train_cfg.get("min_learning_rate", 1e-6)))

    start_epoch = 0
    global_step = 0
    best_val = float("inf")
    best_epoch = 0
    if args.resume:
        start_epoch, global_step, best_val = load_resume(Path(args.resume), model, optimizer, scheduler, device)
        print(f"Resumed from {args.resume} at epoch {start_epoch}")
    else:
        print("Training from scratch; no initial checkpoint is loaded.")

    structure_cfg = config.get("loss", {}).get("structure", {})
    descriptor_cfg = config.get("loss", {}).get("descriptor", {})
    header = (
        f"Training GSRD-Net | device={device} | epochs={epochs} | "
        f"structure_only={structure_only_epochs} | batch={batch_size} | lr={lr:g} | output={dirs['root']}"
    )
    print(header)
    print(
        f"initialization={'resume' if args.resume else 'random'} | "
        f"target_type={structure_cfg.get('target_type', 'normalized_sobel')} | "
        f"external_prior_enabled={structure_cfg.get('external_prior_enabled', True)} | "
        f"use_lka={config.get('network', {}).get('use_lka', True)}"
    )
    append_text_log(log_path, header)

    last_val_metrics = {}
    for epoch in range(start_epoch + 1, epochs + 1):
        started = time.time()
        descriptor_weight = 0.0 if epoch <= structure_only_epochs else 1.0
        phase_name = "structure" if descriptor_weight == 0.0 else "joint"
        train_metrics, _ = run_epoch(model, train_loader, criteria, optimizer, config, device, num_points, descriptor_weight, True, args.max_train_batches, grad_clip)
        val_metrics, val_visual = run_epoch(model, val_loader, criteria, optimizer, config, device, num_points, descriptor_weight, False, args.max_val_batches, grad_clip)
        for metric_name in ("loss", "loss_structure"):
            metric_value = train_metrics.get(metric_name, float("nan"))
            if not torch.isfinite(torch.tensor(metric_value)) or metric_value <= 0:
                raise RuntimeError(f"Invalid {metric_name} at epoch {epoch}: {metric_value}")
        scheduler.step()
        global_step += len(train_loader)
        seconds = time.time() - started
        lr_now = optimizer.param_groups[0]["lr"]
        last_val_metrics = val_metrics

        improved = phase_name == "joint" and val_metrics["loss"] < best_val
        if improved:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            save_checkpoint(dirs["checkpoints"] / "best.pth", model, optimizer, scheduler, epoch, global_step, best_val, config, val_metrics, seed)
        checkpoint_saved = epoch % save_interval == 0 or epoch == epochs
        if checkpoint_saved:
            save_checkpoint(dirs["checkpoints"] / "latest.pth", model, optimizer, scheduler, epoch, global_step, best_val, config, val_metrics, seed)
            save_training_visuals(dirs["root"], epoch, val_visual)

        shared_row = {
            "use_lka": config.get("network", {}).get("use_lka", True),
            "consistency_weight": structure_cfg.get("consistency_weight", 0.5),
            "lambda_structure": config.get("loss", {}).get("total", {}).get("lambda_structure", 1.0),
            "dice_weight": structure_cfg.get("dice_weight", 0.3),
            "bce_weight": structure_cfg.get("bce_weight", 1.0),
            "contrastive_weight": descriptor_cfg.get("contrastive_weight", 0.5),
            "temperature": descriptor_cfg.get("temperature", 0.05),
            "best_updated": improved,
            "checkpoint_saved": checkpoint_saved,
        }
        train_row = {"epoch": epoch, "split": "train", "phase": phase_name, "lr": lr_now, "seconds": seconds, **shared_row, **train_metrics}
        val_row = {"epoch": epoch, "split": "val", "phase": phase_name, "lr": lr_now, "seconds": seconds, **shared_row, **val_metrics}
        append_csv(metrics_path, train_row)
        append_csv(metrics_path, val_row)

        mark = "*" if improved else " "
        best_text = "NA" if best_epoch == 0 else f"{best_val:.4f}"
        line = (
            f"Epoch {epoch:03d}/{epochs:03d}{mark} [{phase_name}] | "
            f"train={train_metrics['loss']:.4f} | val={val_metrics['loss']:.4f} | "
            f"struct={val_metrics.get('loss_structure', 0.0):.4f} | "
            f"desc={val_metrics.get('loss_descriptor', 0.0):.4f} | "
            f"desc_w={descriptor_weight:.1f} | lr={lr_now:.6g} | "
            f"use_lka={config.get('network', {}).get('use_lka', True)} | "
            f"joint_best={best_text} | {seconds:.1f}s"
        )
        print(line)
        append_text_log(log_path, line)

    best_path = dirs["checkpoints"] / "best.pth"
    latest_path = dirs["checkpoints"] / "latest.pth"
    if not latest_path.exists():
        save_checkpoint(latest_path, model, optimizer, scheduler, epochs, global_step, best_val, config, last_val_metrics, seed)
    if not best_path.exists():
        best_path = latest_path
        best_epoch = epochs
        best_val = last_val_metrics.get("loss", best_val)
    if diagnostic_run:
        print("Diagnostic/smoke run detected; final configured weights are not updated.")
    else:
        final_best.parent.mkdir(parents=True, exist_ok=True)
        final_latest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best_path, final_best)
        shutil.copyfile(latest_path, final_latest)

    summary = dirs["root"] / "run_summary.txt"
    summary.write_text(
        "GSRD-Net training summary\n"
        f"epochs: {epochs}\n"
        f"structure_only_epochs: {structure_only_epochs}\n"
        f"joint_epochs: {max(0, epochs - structure_only_epochs)}\n"
        f"batch_size: {batch_size}\n"
        f"target_type: {structure_cfg.get('target_type', 'normalized_sobel')}\n"
        f"external_prior_enabled: {structure_cfg.get('external_prior_enabled', True)}\n"
        f"bce_weight: {structure_cfg.get('bce_weight', 1.0)}\n"
        f"dice_weight: {structure_cfg.get('dice_weight', 0.3)}\n"
        f"consistency_weight: {structure_cfg.get('consistency_weight', 0.5)}\n"
        f"contrastive_weight: {descriptor_cfg.get('contrastive_weight', 0.5)}\n"
        f"use_lka: {config.get('network', {}).get('use_lka', True)}\n"
        f"best_epoch: {best_epoch}\n"
        f"best_val_loss: {best_val:.6f}\n"
        f"best_checkpoint: {best_path}\n"
        f"latest_checkpoint: {latest_path}\n"
        f"diagnostic_run: {diagnostic_run}\n"
        f"best_weight: {'not updated during diagnostic run' if diagnostic_run else final_best}\n"
        f"latest_weight: {'not updated during diagnostic run' if diagnostic_run else final_latest}\n"
        f"metrics_csv: {metrics_path}\n"
        f"train_log: {log_path}\n",
        encoding="utf-8",
    )
    if diagnostic_run:
        print(f"Training finished | joint_best={best_val:.4f} | diagnostic_checkpoint={latest_path}")
    else:
        print(f"Training finished | joint_best={best_val:.4f} | saved={final_best}")


if __name__ == "__main__":
    main()
