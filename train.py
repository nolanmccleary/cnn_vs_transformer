import argparse
import dataclasses
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

import wandb
from config import device, get_config
from dataset import get_dataloaders

SEED = 67

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(model_name: str, num_classes: int) -> nn.Module:
    if model_name == "cnn":
        from models.cnn import SpectrogramCNN
        return SpectrogramCNN(num_classes=num_classes)
    elif model_name == "transformer":
        from models.transformer import AudioSpectrogramTransformer
        return AudioSpectrogramTransformer(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name!r}")


def train_one_epoch(model, loader, optimizer, criterion, dev, max_batches=None):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for i, (specs, labels) in enumerate(tqdm(loader, desc="  train", leave=True)):
        if max_batches is not None and i >= max_batches:
            break
        specs = specs.to(dev)
        labels = labels.to(dev)

        optimizer.zero_grad()
        logits = model(specs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * specs.size(0)
        total_correct += (logits.argmax(1) == labels).sum().item()
        total_samples += specs.size(0)

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def validate(model, loader, criterion, dev, max_batches=None):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for i, (specs, labels) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        specs = specs.to(dev)
        labels = labels.to(dev)
        logits = model(specs)
        loss = criterion(logits, labels)

        total_loss += loss.item() * specs.size(0)
        total_correct += (logits.argmax(1) == labels).sum().item()
        total_samples += specs.size(0)

    return total_loss / total_samples, total_correct / total_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "transformer"], required=True)
    parser.add_argument("--dry-run", action="store_true",
                        help="Run 2 epochs x 5 batches each to verify the pipeline, no wandb.")
    args = parser.parse_args()

    set_seed(SEED)
    cfg = get_config(args.model)
    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    dry_run = args.dry_run
    max_batches = 5 if dry_run else None
    epochs = 2 if dry_run else cfg.epochs

    if not dry_run:
        wandb.init(
            project="speech-commands",
            name=cfg.model_name,
            config=dataclasses.asdict(cfg),
        )

    print(f"Device: {device}")
    print(f"{'[DRY RUN] ' if dry_run else ''}Training {cfg.model_name.upper()} for {epochs} epochs")

    train_loader, val_loader, _ = get_dataloaders(cfg)

    model = build_model(cfg.model_name, cfg.num_classes).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {param_count:,}")
    if not dry_run:
        wandb.summary["param_count"] = param_count

    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(epochs):
        t_start = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, max_batches)
        val_loss, val_acc = validate(model, val_loader, criterion, device, max_batches)
        scheduler.step()

        epoch_time = time.time() - t_start
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"Epoch {epoch+1:3d}/{epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
            f"lr {current_lr:.2e} | {epoch_time:.1f}s",
            flush=True,
        )

        if not dry_run:
            wandb.log({
                "train/loss": train_loss,
                "train/acc": train_acc,
                "val/loss": val_loss,
                "val/acc": val_acc,
                "lr": current_lr,
                "epoch_time_s": epoch_time,
            }, step=epoch)

        if not dry_run and val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "model_name": cfg.model_name,
            }, cfg.checkpoint_path)
            print(f"  ✓ Saved checkpoint (val_acc={val_acc:.4f})")

    if not dry_run:
        wandb.summary["best_val_acc"] = best_val_acc
        wandb.finish()
    print(f"\n{'[DRY RUN] ' if dry_run else ''}Done. Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
