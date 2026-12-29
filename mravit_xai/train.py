"""Train one variant of the model.

python -m mravit_xai.train                        # full model, same setup as the original run
python -m mravit_xai.train --split grouped        # near-copies never cross the split
python -m mravit_xai.train --variant vit          # ablation: plain ViT
python -m mravit_xai.train --variant mra          # ablation: no cross-scale attention
python -m mravit_xai.train --quick                # small check that everything works
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Config
from .data import CLASSES, make_loaders
from .model import VARIANTS, FocalLoss, MRAViT


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, step=None):
    """One pass over the data. `step` updates the weights; without it nothing changes."""
    model.train(step is not None)
    loss_sum = correct = seen = 0
    with torch.set_grad_enabled(step is not None):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(images)
            loss = criterion(logits, labels)
            if step:
                step(loss)
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            seen += len(labels)
    return loss_sum / seen, correct / seen


def train(cfg, out, limit=None, workers=2, pretrained=True):
    set_seed(cfg.seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, _ = make_loaders(cfg, limit, workers)
    model = MRAViT(len(CLASSES), cfg.variant, cfg.reduction, cfg.heads, pretrained).to(device)
    criterion = FocalLoss(len(CLASSES), cfg.gamma).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, total_steps=max(4, len(train_loader) * cfg.epochs), pct_start=0.3)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    def step(loss):
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()

    print(f"device {device} | variant {cfg.variant} | {cfg.split} split | "
          f"train images {len(train_loader.dataset)}")
    best, waiting, history = -1.0, 0, []
    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, step)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc))
        print(f"epoch {epoch:2d}  train {train_loss:.4f} / {train_acc:.4f}"
              f"  val {val_loss:.4f} / {val_acc:.4f}")
        if val_acc >= best + cfg.min_delta or best < 0:
            best, waiting = val_acc, 0
            torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "epoch": epoch}, out / "model.pt")
        else:
            waiting += 1
            if waiting >= cfg.patience:
                print(f"stopped early: no improvement for {cfg.patience} epochs")
                break
    history = pd.DataFrame(history)
    history.to_csv(out / "training_log.csv", index=False)
    (out / "run.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    print(f"saved to {out}")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data-dir", default=Config.data_dir)
    parser.add_argument("--out", default=None, help="default: runs/<variant>_<split>")
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--split", choices=["random", "grouped"], default="random")
    parser.add_argument("--quick", action="store_true", help="1 epoch on a few images")
    parser.add_argument("--workers", type=int, default=2)
    for name in ("epochs", "batch_size", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(Config, name))
    parser.add_argument("--lr", type=float, default=Config.lr)
    a = parser.parse_args()
    cfg = Config(data_dir=a.data_dir, variant=a.variant, split=a.split, seed=a.seed, lr=a.lr,
                 epochs=1 if a.quick else a.epochs, batch_size=8 if a.quick else a.batch_size)
    out = a.out or f"runs/{a.variant}_{a.split}{'_quick' if a.quick else ''}"
    train(cfg, out, limit=80 if a.quick else None, workers=a.workers)


if __name__ == "__main__":
    main()
