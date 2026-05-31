"""Train the ExoMamba world model on Kepler light curves.

This script defines the training logic. For GPU training, use the
notebook notebooks/02_train_world_model.ipynb on the data lab.

Usage (local CPU, small test):
    python scripts/train_world_model.py --epochs 5 --device cpu

Usage (GPU):
    python scripts/train_world_model.py --epochs 100 --device cuda
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("exomamba")


def create_world_model(config: dict, device: torch.device):
    """Create the world model from config."""
    from exomamba.models.world_model import TransformerWorldModel

    model = TransformerWorldModel(
        d_model=config.get("d_model", 128),
        n_heads=config.get("n_heads", 8),
        n_layers=config.get("n_layers", 4),
        d_ff=config.get("d_ff", 512),
        dropout=config.get("dropout", 0.1),
        max_seq_len=config.get("max_seq_len", 4096),
        use_detrending=config.get("use_detrending", True),
        detrend_downsample=config.get("detrend_downsample", 16),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model created: {n_params:,} parameters")
    return model


def create_dataloaders(data_dir: Path, config: dict):
    """Create train/val dataloaders from preprocessed light curves."""
    from exomamba.data.dataset import LightCurveDataset

    train_ds = LightCurveDataset(
        data_dir=data_dir,
        split="train",
        window_size=config.get("window_size", 2048),
        stride=config.get("stride", 512),
        include_unlabeled=True,
    )
    val_ds = LightCurveDataset(
        data_dir=data_dir,
        split="val",
        window_size=config.get("window_size", 2048),
        stride=config.get("stride", 512),
        include_unlabeled=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.get("batch_size", 64),
        shuffle=True,
        num_workers=config.get("num_workers", 0),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.get("batch_size", 64),
        shuffle=False,
        num_workers=config.get("num_workers", 0),
        pin_memory=True,
    )

    return train_loader, val_loader


def train_one_epoch(model, loader, optimizer, loss_fn, device, grad_clip=1.0):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    total_mse = 0
    n_batches = 0

    for batch in loader:
        input_flux = batch["input_flux"].to(device)
        target_flux = batch["target_flux"].to(device)
        time_vals = batch["time"].to(device)
        mask = batch["padding_mask"].to(device)

        # Forward
        output = model(input_flux, time_vals, mask)
        pred = output["pred_flux"]
        log_var = output["log_var"]

        # Loss
        loss = loss_fn(pred, target_flux, log_var, mask)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        # Metrics
        with torch.no_grad():
            mse = ((pred - target_flux) ** 2 * mask.float()).sum() / mask.float().sum()

        total_loss += loss.item()
        total_mse += mse.item()
        n_batches += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "mse": total_mse / max(n_batches, 1),
        "rmse": (total_mse / max(n_batches, 1)) ** 0.5,
    }


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    total_mse = 0
    n_batches = 0

    for batch in loader:
        input_flux = batch["input_flux"].to(device)
        target_flux = batch["target_flux"].to(device)
        time_vals = batch["time"].to(device)
        mask = batch["padding_mask"].to(device)

        output = model(input_flux, time_vals, mask)
        pred = output["pred_flux"]
        log_var = output["log_var"]

        loss = loss_fn(pred, target_flux, log_var, mask)
        mse = ((pred - target_flux) ** 2 * mask.float()).sum() / mask.float().sum()

        total_loss += loss.item()
        total_mse += mse.item()
        n_batches += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "mse": total_mse / max(n_batches, 1),
        "rmse": (total_mse / max(n_batches, 1)) ** 0.5,
    }


def train(config: dict):
    """Full training loop with early stopping and checkpointing."""
    from exomamba.models.world_model import GaussianNLLLoss
    from exomamba.utils.reproducibility import get_device, set_seed

    # Setup
    seed = config.get("seed", 42)
    set_seed(seed)
    device = torch.device(config.get("device", "cpu"))
    if config.get("device") == "auto":
        device = get_device()
    logger.info(f"Device: {device}, Seed: {seed}")

    # Paths
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data" / "processed"
    checkpoint_dir = project_root / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Model
    model = create_world_model(config, device)

    # Data
    train_loader, val_loader = create_dataloaders(data_dir, config)
    logger.info(f"Train: {len(train_loader)} batches, Val: {len(val_loader)} batches")

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get("lr", 1e-4),
        weight_decay=config.get("weight_decay", 1e-5),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.get("epochs", 100),
        eta_min=config.get("lr", 1e-4) * 0.01,
    )

    # Loss
    loss_fn = GaussianNLLLoss(var_regularization=config.get("var_reg", 0.01))

    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    patience = config.get("patience", 10)
    history = []

    logger.info(f"Starting training for {config.get('epochs', 100)} epochs...")

    for epoch in range(config.get("epochs", 100)):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device,
            grad_clip=config.get("grad_clip", 1.0),
        )

        val_metrics = validate(model, val_loader, loss_fn, device)

        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        # Log
        logger.info(
            f"Epoch {epoch + 1:3d} | "
            f"Train Loss: {train_metrics['loss']:.6f} RMSE: {train_metrics['rmse']:.6f} | "
            f"Val Loss: {val_metrics['loss']:.6f} RMSE: {val_metrics['rmse']:.6f} | "
            f"LR: {lr:.2e} | {elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_rmse": train_metrics["rmse"],
            "val_loss": val_metrics["loss"],
            "val_rmse": val_metrics["rmse"],
            "lr": lr,
            "time": elapsed,
        })

        # Checkpointing
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "config": config,
            }, checkpoint_dir / "best_world_model.pt")
            logger.info(f"  ↳ New best model saved (val_loss={best_val_loss:.6f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch + 1} (patience={patience})")
                break

    # Save training history
    with open(checkpoint_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info(f"\nTraining complete. Best val loss: {best_val_loss:.6f}")
    logger.info(f"Checkpoint saved to {checkpoint_dir / 'best_world_model.pt'}")

    return model, history


def main():
    parser = argparse.ArgumentParser(description="Train ExoMamba world model")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--window_size", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = vars(args)
    config["d_ff"] = config["d_model"] * 4
    config["max_seq_len"] = config["window_size"]
    config["use_detrending"] = True
    config["detrend_downsample"] = 16
    config["weight_decay"] = 1e-5
    config["grad_clip"] = 1.0
    config["var_reg"] = 0.01
    config["num_workers"] = 0

    train(config)


if __name__ == "__main__":
    main()
