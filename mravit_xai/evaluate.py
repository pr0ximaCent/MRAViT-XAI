"""Score a trained model on the test images.

python -m mravit_xai.evaluate --run runs/full_random
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from .config import Config
from .data import CLASSES, make_loaders
from .model import MRAViT
from .plots import plot_confusion, plot_curves, plot_roc


def load_model(run, device="cpu"):
    saved = torch.load(Path(run) / "model.pt", map_location=device, weights_only=True)
    cfg = Config(**saved["config"])
    model = MRAViT(len(CLASSES), cfg.variant, cfg.reduction, cfg.heads, pretrained=False)
    model.load_state_dict(saved["model"])
    return model.to(device).eval(), cfg


@torch.no_grad()
def predict(model, loader, device):
    """Return true labels, class probabilities and mean weight of each scale."""
    labels, probs, scales = [], [], []
    for images, y in loader:
        logits, weights = model(images.to(device), return_scales=True)
        probs.append(logits.float().softmax(1).cpu().numpy())
        labels.append(y.numpy())
        if weights is not None:
            scales.append(weights.float().cpu().numpy())
    scales = np.concatenate(scales).mean(0) if scales else None
    return np.concatenate(labels), np.concatenate(probs), scales


def score(labels, probs):
    ids, pred = list(range(len(CLASSES))), probs.argmax(1)
    report = classification_report(labels, pred, labels=ids, target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    result = {"accuracy": float((labels == pred).mean()), "images": len(labels),
              "macro_f1": report["macro avg"]["f1-score"]}
    if len(np.unique(labels)) == len(CLASSES):
        result["macro_auc"] = float(roc_auc_score(np.eye(len(CLASSES))[labels], probs, average="macro"))
    matrix = pd.DataFrame(confusion_matrix(labels, pred, labels=ids), index=CLASSES, columns=CLASSES)
    return result, pd.DataFrame(report).T, matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    run, device = Path(a.run), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(run, device)
    if a.data_dir:
        cfg.data_dir = a.data_dir
    labels, probs, scales = predict(model, make_loaders(cfg, a.limit, a.workers)[2], device)
    result, report, matrix = score(labels, probs)
    if scales is not None:
        result["scale_weights"] = dict(zip(("7x7", "4x4", "1x1"), scales.round(4).tolist()))
    (run / "metrics.json").write_text(json.dumps(result, indent=2))
    report.to_csv(run / "classification_report.csv")
    matrix.to_csv(run / "confusion_matrix.csv")
    plot_confusion(matrix, run / "confusion_matrix.png")
    plot_roc(labels, probs, CLASSES, run / "roc_curves.png")
    plot_curves(pd.read_csv(run / "training_log.csv"), run / "training_curves.png")
    print(json.dumps(result, indent=2))
    print(report.round(4).to_string())


if __name__ == "__main__":
    main()
