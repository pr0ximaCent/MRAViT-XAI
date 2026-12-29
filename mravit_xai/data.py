"""LC25000: 25,000 tissue images in 5 classes, 5,000 per class.

Any folder layout works, as long as each image sits in a folder with its class name.
"""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

CLASSES = ["colon_aca", "colon_n", "lung_aca", "lung_n", "lung_scc"]
NAMES = {
    "colon_aca": "Colon adenocarcinoma",
    "colon_n": "Colon benign tissue",
    "lung_aca": "Lung adenocarcinoma",
    "lung_n": "Lung benign tissue",
    "lung_scc": "Lung squamous cell carcinoma",
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def list_images(data_dir):
    """Return a table with one row per image: path and class."""
    rows = [
        {"path": str(p), "label": p.parent.name}
        for p in sorted(Path(data_dir).rglob("*"))
        if p.suffix.lower() in {".jpeg", ".jpg", ".png"} and p.parent.name in CLASSES
    ]
    if not rows:
        raise FileNotFoundError(f"no images in {data_dir}. Run: python scripts/download_data.py")
    return pd.DataFrame(rows)


def random_split(table, seed=42):
    """70% train, 10% validation, 20% test, same class balance. Used in the original run."""
    rest, test = train_test_split(table, test_size=0.20, random_state=seed, stratify=table["label"])
    train, val = train_test_split(rest, test_size=0.125, random_state=seed, stratify=rest["label"])
    return tuple(t.reset_index(drop=True) for t in (train, val, test))


def grouped_split(table, seed=42):
    """Same proportions, but all images of one `group` end up in the same part."""
    if "group" not in table:
        raise ValueError("grouped split needs a 'group' column. Run: python -m mravit_xai.groups")
    groups = table.drop_duplicates("group")[["group", "label"]]
    parts = random_split(groups, seed)
    return tuple(table[table["group"].isin(p["group"])].reset_index(drop=True) for p in parts)


def make_splits(cfg):
    if cfg.split == "random":
        return random_split(list_images(cfg.data_dir), cfg.seed)
    path = Path(cfg.data_dir) / "groups.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m mravit_xai.groups")
    table = pd.read_csv(path)
    table["path"] = [str(Path(cfg.data_dir) / p) for p in table["path"]]
    return grouped_split(table, cfg.seed)


def build_transform(size=224, train=False):
    """Augmentation copies natural variation: magnification, orientation, stain colour."""
    steps = [T.Resize((size, size))]
    if train:
        steps = [
            T.RandomResizedCrop(size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(0.5),
            T.RandomRotation(20),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            T.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=10),
        ]
    return T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])


class TissueDataset(Dataset):
    def __init__(self, table, transform):
        self.table, self.transform = table.reset_index(drop=True), transform

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        return self.transform(Image.open(row["path"]).convert("RGB")), CLASSES.index(row["label"])


def make_loaders(cfg, limit=None, workers=2):
    """Return train, validation and test loaders. `limit` keeps only a few images."""
    train, val, test = make_splits(cfg)
    if limit:
        take = lambda t, n: t.groupby("label").head(max(2, n // len(CLASSES)))
        train, val, test = take(train, limit), take(val, limit // 2), take(test, limit // 2)

    def loader(table, is_train):
        return DataLoader(
            TissueDataset(table, build_transform(cfg.image_size, is_train)),
            batch_size=cfg.batch_size * (1 if is_train else 2),
            shuffle=is_train,
            drop_last=is_train and len(table) > cfg.batch_size,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
        )

    return loader(train, True), loader(val, False), loader(test, False)
