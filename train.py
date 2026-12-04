"""Custom CNN detector, manual training loop, LR schedule, early stopping and tracking.

Nothing here uses pretrained weights or a ``Trainer`` wrapper. Typical use::

    python train.py --coco data/annotations.json --images data/images --epochs 40

Outputs (under ``<runs-dir>/<run-name>/``): ``metrics.jsonl`` (one JSON line per
epoch), ``summary.json``, ``checkpoints/{last,best}.pt`` and TensorBoard / W&B logs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR

from dataset import PreprocessConfig, build_dataloaders, denormalize_image, draw_boxes
from detection import DetectionLoss, compute_map, postprocess

logger = logging.getLogger("train")


# =========================================================================== model
class ConvBNAct(nn.Sequential):
    """Conv (no bias) -> BatchNorm -> SiLU."""

    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, d: int = 1) -> None:
        pad = d * (k - 1) // 2
        super().__init__(
            nn.Conv2d(cin, cout, k, stride=s, padding=pad, dilation=d, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    """Two 3x3 convs with an identity / 1x1-projection skip connection.

    The skip lets gradients bypass the convolutions, which keeps a from-scratch
    network of this depth trainable on a few hundred images.
    """

    def __init__(self, cin: int, cout: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(cin, cout, 3, stride, dilation)
        self.conv2 = nn.Sequential(
            nn.Conv2d(cout, cout, 3, padding=dilation, dilation=dilation, bias=False), nn.BatchNorm2d(cout)
        )
        self.skip: nn.Module = (
            nn.Identity()
            if (cin == cout and stride == 1)
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class DetectorNet(nn.Module):
    """Stride-16 residual CNN with a 1x1 detection head (see README for rationale).

    ``stem`` 5x5/s2 -> ``stage1..3`` (each opens with a stride-2 residual block) ->
    ``stage4`` dilated residual block (larger receptive field, no extra downsampling)
    -> 3x3 conv -> 1x1 head producing ``5 + num_classes`` channels per grid cell.
    """

    STRIDE = 16

    def __init__(self, num_classes: int, base_channels: int = 32, blocks: Sequence[int] = (1, 2, 2)) -> None:
        super().__init__()
        c = base_channels
        self.num_classes = num_classes
        self.stem = ConvBNAct(3, c, k=5, s=2)

        def stage(cin: int, cout: int, n: int) -> nn.Sequential:
            layers = [ResidualBlock(cin, cout, stride=2)] + [ResidualBlock(cout, cout) for _ in range(n - 1)]
            return nn.Sequential(*layers)

        self.stage1 = stage(c, 2 * c, blocks[0])
        self.stage2 = stage(2 * c, 4 * c, blocks[1])
        self.stage3 = stage(4 * c, 8 * c, blocks[2])
        self.stage4 = ResidualBlock(8 * c, 8 * c, dilation=2)
        self.neck = ConvBNAct(8 * c, 4 * c, k=3)
        self.head = nn.Conv2d(4 * c, 5 + num_classes, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Focal-loss prior: start with ~1% objectness so early loss is not dominated by negatives.
        nn.init.constant_(self.head.bias[0], -4.6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage3(self.stage2(self.stage1(x)))
        return self.head(self.neck(self.stage4(x)))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =========================================================================== config
@dataclass
class TrainConfig:
    coco: str = os.environ.get("AUGLE_COCO", "data/annotations.json")
    images: str = os.environ.get("AUGLE_IMAGES", "data/images")
    runs_dir: str = os.environ.get("AUGLE_RUNS_DIR", "runs")
    run_name: str = "run"
    epochs: int = 40
    batch_size: int = 8
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    grad_clip: float = 5.0
    img_size: int = 256
    base_channels: int = 32
    val_fraction: float = 0.2
    num_workers: int = 0
    patience: int = 8
    min_delta: float = 1e-3
    monitor: str = "val_loss"  # or val_map50
    seed: int = 42
    device: str = "auto"
    tracker: str = "tensorboard"  # tensorboard | wandb | none
    wandb_project: str = os.environ.get("WANDB_PROJECT", "augle-robot-arm")
    resume: Optional[str] = None
    n_log_images: int = 4
    deterministic: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


# =========================================================================== utilities
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed python/numpy/torch and (optionally) force deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return dev


class EarlyStopping:
    """Stops when the monitored value has not improved by ``min_delta`` for ``patience`` epochs."""

    def __init__(self, patience: int, min_delta: float, mode: str) -> None:
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience, self.min_delta, self.mode = patience, min_delta, mode
        self.best: Optional[float] = None
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        """Record an epoch; returns True if ``value`` is a new best."""
        if not np.isfinite(value):
            improved = False
        elif self.best is None:
            improved = True
        elif self.mode == "min":
            improved = value < self.best - self.min_delta
        else:
            improved = value > self.best + self.min_delta
        if improved:
            self.best, self.bad_epochs = float(value), 0
        else:
            self.bad_epochs += 1
            self.should_stop = self.bad_epochs >= self.patience
        return improved

    def state_dict(self) -> dict[str, Any]:
        return {"best": self.best, "bad_epochs": self.bad_epochs, "should_stop": self.should_stop}

    def load_state_dict(self, s: dict[str, Any]) -> None:
        self.best, self.bad_epochs, self.should_stop = s["best"], s["bad_epochs"], s["should_stop"]


def build_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int) -> LRScheduler:
    """Linear warm-up followed by cosine decay to 1% of the base LR (stepped once per epoch)."""
    base_lr = optimizer.param_groups[0]["lr"]
    cosine = CosineAnnealingLR(optimizer, T_max=max(epochs - warmup_epochs, 1), eta_min=base_lr * 0.01)
    if warmup_epochs <= 0:
        return cosine
    warm = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
    return SequentialLR(optimizer, [warm, cosine], milestones=[warmup_epochs])


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    epoch: int,
    early: EarlyStopping,
    cfg: TrainConfig,
    class_names: Sequence[str],
) -> None:
    """Atomic checkpoint write (temp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "early_stopping": early.state_dict(),
        "config": asdict(cfg),
        "class_names": list(class_names),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(
    path: Path | str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[LRScheduler] = None,
    early: Optional[EarlyStopping] = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore state in-place; returns the full payload (epoch, config, class_names, ...)."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if early is not None:
        early.load_state_dict(ckpt["early_stopping"])
    return ckpt


# =========================================================================== tracking
class Tracker:
    """Thin facade over TensorBoard and Weights & Biases (or nothing)."""

    def __init__(self, kind: str, run_dir: Path, run_name: str, config: dict[str, Any], wandb_project: str) -> None:
        self.kind, self._tb, self._wandb = kind, None, None
        if kind == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(log_dir=str(run_dir / "tb"))
        elif kind == "wandb":
            try:
                import wandb
            except ImportError as exc:
                raise RuntimeError("tracker=wandb needs `pip install wandb` and WANDB_API_KEY") from exc
            wandb.init(project=wandb_project, name=run_name, config=config, dir=str(run_dir))
            self._wandb = wandb
        elif kind != "none":
            raise ValueError(f"unknown tracker '{kind}'")

    def scalars(self, values: dict[str, float], step: int) -> None:
        clean = {k: v for k, v in values.items() if v is not None and np.isfinite(v)}
        if self._tb:
            for k, v in clean.items():
                self._tb.add_scalar(k, v, step)
        if self._wandb:
            self._wandb.log(clean, step=step)

    def image(self, tag: str, rgb_hwc: np.ndarray, step: int) -> None:
        if self._tb:
            self._tb.add_image(tag, rgb_hwc, step, dataformats="HWC")
        if self._wandb:
            self._wandb.log({tag: self._wandb.Image(rgb_hwc)}, step=step)

    def close(self) -> None:
        if self._tb:
            self._tb.flush()
            self._tb.close()
        if self._wandb:
            self._wandb.finish()


def tile_images(images: Sequence[np.ndarray], ncols: int = 4) -> np.ndarray:
    """Tile equally-sized HWC images into a single grid image."""
    rows = []
    for r in range(0, len(images), ncols):
        row = list(images[r : r + ncols])
        row += [np.zeros_like(images[0])] * (ncols - len(row))
        rows.append(np.concatenate(row, axis=1))
    return np.concatenate(rows, axis=0)


# =========================================================================== loops
def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: DetectionLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
) -> dict[str, float]:
    """One pass over ``loader`` with explicit zero_grad / backward / clip / step."""
    model.train()
    sums = {"obj": 0.0, "box": 0.0, "cls": 0.0, "total": 0.0}
    n_batches, grad_norm_sum = 0, 0.0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        out = model(images)
        loss, parts = criterion(out, batch["boxes"], batch["labels"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss: {parts}")
        loss.backward()
        grad_norm_sum += float(nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
        optimizer.step()
        for k in sums:
            sums[k] += parts[k]
        n_batches += 1
    metrics = {f"train_{k}": v / max(n_batches, 1) for k, v in sums.items()}
    metrics["train_grad_norm"] = grad_norm_sum / max(n_batches, 1)
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: DetectionLoss,
    device: torch.device,
    img_size: int,
    num_classes: int,
    keep_first_batch: bool = False,
) -> tuple[dict[str, float], Optional[dict[str, Any]]]:
    """Validation loss + mAP. Optionally returns the first batch (images, predictions) for logging."""
    model.eval()
    sums = {"obj": 0.0, "box": 0.0, "cls": 0.0, "total": 0.0}
    preds, gts, first = [], [], None
    n_batches = 0
    for batch in loader:
        out = model(batch["image"].to(device, non_blocking=True))
        _, parts = criterion(out, batch["boxes"], batch["labels"])
        for k in sums:
            sums[k] += parts[k]
        batch_preds = postprocess(out, img_size)
        preds.extend(batch_preds)
        gts.extend({"boxes": bx, "labels": lb} for bx, lb in zip(batch["boxes"], batch["labels"]))
        if keep_first_batch and first is None:
            first = {
                "images": batch["image"].cpu(),
                "preds": batch_preds,
                "boxes": batch["boxes"],
                "labels": batch["labels"],
            }
        n_batches += 1
    metrics = {f"val_{k}": v / max(n_batches, 1) for k, v in sums.items()}
    metrics.update({f"val_{k}": v for k, v in compute_map(preds, gts, num_classes).items()})
    return metrics, first


def log_sample_images(
    tracker: Tracker,
    train_batch: dict[str, Any],
    val_first: Optional[dict[str, Any]],
    pre: PreprocessConfig,
    names: Sequence[str],
    epoch: int,
    n: int,
) -> None:
    """Augmented training samples with GT boxes, and validation predictions vs GT."""
    imgs = [
        draw_boxes(
            denormalize_image(train_batch["image"][i], pre),
            train_batch["boxes"][i].numpy(),
            train_batch["labels"][i].numpy(),
            names,
        )
        for i in range(min(n, len(train_batch["image"])))
    ]
    tracker.image("samples/train_augmented_with_gt", tile_images(imgs), epoch)
    if val_first is not None:
        vis = []
        for i in range(min(n, len(val_first["images"]))):
            rgb = denormalize_image(val_first["images"][i], pre)
            rgb = draw_boxes(
                rgb, val_first["boxes"][i].numpy(), val_first["labels"][i].numpy(), names, color=(0, 200, 90)
            )
            p = val_first["preds"][i]
            rgb = draw_boxes(
                rgb, p["boxes"].numpy(), p["labels"].numpy(), names, p["scores"].numpy(), color=(230, 60, 60)
            )
            vis.append(rgb)
        tracker.image("samples/val_gt_green_pred_red", tile_images(vis), epoch)


# =========================================================================== main
def run_training(cfg: TrainConfig) -> dict[str, Any]:
    """Full training run. Returns the summary dict that is also written to summary.json."""
    set_seed(cfg.seed, cfg.deterministic)
    device = get_device(cfg.device)
    run_dir = Path(cfg.runs_dir) / cfg.run_name
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)

    pre = PreprocessConfig(img_size=cfg.img_size)
    train_loader, val_loader, index = build_dataloaders(
        cfg.coco, cfg.images, pre, cfg.batch_size, cfg.val_fraction, cfg.seed, cfg.num_workers
    )
    names, num_classes = index.cat_names, len(index.cat_names)

    model = DetectorNet(num_classes, cfg.base_channels).to(device)
    criterion = DetectionLoss(cfg.img_size)
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = build_scheduler(optimizer, cfg.epochs, cfg.warmup_epochs)
    mode = "min" if cfg.monitor == "val_loss" else "max"
    monitor_key = "val_total" if cfg.monitor == "val_loss" else "val_map50"
    early = EarlyStopping(cfg.patience, cfg.min_delta, mode)

    start_epoch = 1
    metrics_path = run_dir / "metrics.jsonl"
    if cfg.resume:
        ckpt = load_checkpoint(cfg.resume, model, optimizer, scheduler, early, map_location=device)
        start_epoch = ckpt["epoch"] + 1
        logger.info("Resumed from %s at epoch %d", cfg.resume, start_epoch)
    elif metrics_path.exists():
        metrics_path.unlink()

    tracker = Tracker(cfg.tracker, run_dir, cfg.run_name, asdict(cfg), cfg.wandb_project)
    logger.info(
        "Device=%s params=%s classes=%s monitor=%s(%s)",
        device,
        f"{count_parameters(model):,}",
        names,
        monitor_key,
        mode,
    )

    t0, stop_reason, best_epoch, last_metrics = time.time(), "max_epochs", None, {}
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_loader.dataset.set_epoch(epoch)  # new augmentation draw each epoch, still reproducible
        tr = train_one_epoch(model, train_loader, criterion, optimizer, device, cfg.grad_clip)
        va, val_first = evaluate(model, val_loader, criterion, device, cfg.img_size, num_classes, keep_first_batch=True)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        row = {"epoch": epoch, "lr": lr, "elapsed_s": round(time.time() - t0, 2), **tr, **va}
        last_metrics = row
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in row.items()})
                + "\n"
            )
        tracker.scalars(
            {
                f"{k.split('_', 1)[0]}/{k.split('_', 1)[1]}" if k.startswith(("train_", "val_")) else k: v
                for k, v in row.items()
                if k not in ("epoch", "elapsed_s")
            },
            epoch,
        )
        log_sample_images(tracker, next(iter(train_loader)), val_first, pre, names, epoch, cfg.n_log_images)

        improved = early.step(row[monitor_key])
        save_checkpoint(ckpt_dir / "last.pt", model, optimizer, scheduler, epoch, early, cfg, names)
        if improved:
            best_epoch = epoch
            save_checkpoint(ckpt_dir / "best.pt", model, optimizer, scheduler, epoch, early, cfg, names)
        logger.info(
            "epoch %3d | train %.4f | val %.4f | mAP50 %.4f | lr %.2e%s",
            epoch,
            tr["train_total"],
            va["val_total"],
            va["val_map50"],
            lr,
            " *best*" if improved else "",
        )
        if early.should_stop:
            stop_reason = f"early_stopping(patience={cfg.patience})"
            logger.info("Early stopping at epoch %d", epoch)
            break
    tracker.close()

    summary = {
        "config": asdict(cfg),
        "device": str(device),
        "parameters": count_parameters(model),
        "class_names": names,
        "n_train": len(train_loader.dataset),
        "n_val": len(val_loader.dataset),
        "epochs_run": int(last_metrics.get("epoch", start_epoch - 1)),
        "best_epoch": best_epoch,
        "best_monitor_value": early.best,
        "monitor": cfg.monitor,
        "stop_reason": stop_reason,
        "final_metrics": last_metrics,
        "wall_time_s": round(time.time() - t0, 1),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> TrainConfig:
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, value in asdict(d).items():
        if name == "extra":
            continue
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=value)
        else:
            p.add_argument(flag, type=type(value) if value is not None else str, default=value)
    return TrainConfig(**{k: v for k, v in vars(p.parse_args(argv)).items()})


def main(argv: Optional[Sequence[str]] = None) -> dict[str, Any]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return run_training(parse_args(argv))


if __name__ == "__main__":
    main()
