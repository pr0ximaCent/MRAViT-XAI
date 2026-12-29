"""LIME explanations: which tissue regions pushed the model towards its answer?

python -m mravit_xai.explain --run runs/full_random --per-class 1
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from lime import lime_image
from PIL import Image
from skimage.segmentation import mark_boundaries

from .data import CLASSES, NAMES, build_transform, make_splits
from .evaluate import load_model

GREEN, RED = np.array([0, 1, 0]), np.array([1, 0, 0])


def make_predictor(model, size, device):
    """A function LIME can call: uint8 images in, class probabilities out."""
    transform = build_transform(size)

    @torch.no_grad()
    def predict(images):
        batch = torch.stack([transform(Image.fromarray(np.uint8(i))) for i in images])
        return model(batch.to(device)).float().softmax(1).cpu().numpy()

    return predict


def explain_image(image, predict, samples=500, regions=10, seed=42):
    """Return the predicted class and {segment: weight} for the strongest regions."""
    label = int(predict(image[None])[0].argmax())
    explanation = lime_image.LimeImageExplainer(random_state=seed).explain_instance(
        image, predict, top_labels=None, labels=(label,), hide_color=0,
        num_samples=samples, num_features=200, batch_size=16, random_seed=seed)
    strongest = sorted(explanation.local_exp[label], key=lambda w: -abs(w[1]))[:regions]
    return label, dict(strongest), explanation.segments


def colour_regions(image, weights, segments, strength=0.6):
    """Green supports the answer, red speaks against it."""
    out = image / 255.0
    for segment, weight in weights.items():
        mask = segments == segment
        out[mask] = (1 - strength) * out[mask] + strength * (GREEN if weight > 0 else RED)
    shown = np.where(np.isin(segments, list(weights)), segments + 1, 0)
    return mark_boundaries(out, shown, color=(1, 0.84, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--per-class", type=int, default=1)
    parser.add_argument("--samples", type=int, default=500)
    a = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(a.run, device)
    if a.data_dir:
        cfg.data_dir = a.data_dir
    test = make_splits(cfg)[2]
    predict = make_predictor(model, cfg.image_size, device)
    out = Path(a.run) / "lime"
    out.mkdir(exist_ok=True)
    for name in CLASSES:
        rows = test[test["label"] == name].sample(a.per_class, random_state=cfg.seed)
        for i, path in enumerate(rows["path"]):
            image = np.array(Image.open(path).convert("RGB").resize((cfg.image_size, cfg.image_size)))
            label, weights, segments = explain_image(image, predict, a.samples)
            fig, axes = plt.subplots(1, 2, figsize=(8, 4.4))
            for ax, picture, title in (
                (axes[0], image, f"True: {NAMES[name]}"),
                (axes[1], colour_regions(image, weights, segments), f"Model: {NAMES[CLASSES[label]]}"),
            ):
                ax.imshow(picture)
                ax.set_title(title, fontsize=10)
                ax.axis("off")
            fig.savefig(out / f"{name}_{i}.png", dpi=130, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            print(f"{name}_{i}.png  model says {CLASSES[label]}")


if __name__ == "__main__":
    main()
