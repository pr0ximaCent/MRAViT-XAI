"""Find images that are altered copies of each other.

LC25000 was built from 1,250 original images (250 per class). Each one was flipped, turned
and cropped until there were 5,000 images per class. The files do not say which original
they come from, so this script finds out by trying to line the images up:

1. Shrink every image to 24 x 24 grey pixels and keep a round area in the middle.
2. Turn, flip and zoom each one in 176 ways and compare it with all others of its class.
3. Join images that match closely, directly or through other images.
4. Let each small leftover group join the one group it matches best.

python -m mravit_xai.groups            # writes data/lc25000/groups.csv, 10 to 20 minutes on a CPU
"""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .data import list_images, random_split

SIZE = 24
TURNS = range(-25, 26, 5)
ZOOMS = (1.0, 1.1, 1.2, 1.3)
SURE, POSSIBLE, SMALL = 0.75, 0.40, 10


def thumbnail(path):
    image = Image.open(path)
    image.draft("RGB", (96, 96))  # lets the JPEG reader skip detail, much faster
    return np.asarray(image.convert("L").resize((SIZE * 2, SIZE * 2), Image.BOX), dtype="float32")


def load_thumbnails(paths, workers=4):
    with ThreadPoolExecutor(workers) as pool:
        return torch.from_numpy(np.stack(list(pool.map(thumbnail, paths))))[:, None]


def view(images, degrees=0.0, flip=False, zoom=1.0):
    """The round middle part of each turned image, scaled so a dot product is a correlation."""
    axis = torch.linspace(-1, 1, SIZE)
    disk = axis[:, None] ** 2 + axis[None] ** 2 <= 1
    a, images = math.radians(degrees), images.flip(3) if flip else images
    turn = torch.tensor([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0]]) / zoom
    grid = F.affine_grid(turn.expand(len(images), 2, 3), (len(images), 1, SIZE, SIZE), align_corners=False)
    pixels = F.grid_sample(images, grid, align_corners=False)[:, 0][:, disk]
    pixels = pixels - pixels.mean(1, keepdim=True)
    return pixels / (pixels.norm(dim=1, keepdim=True) + 1e-6)


def best_match(images):
    """For every pair: the highest correlation over all turns, flips and zooms."""
    plain, best = view(images), torch.full((len(images),) * 2, -1.0)
    for zoom in ZOOMS:
        for flip in (False, True):
            for half_turn in (0, 180):
                for degrees in TURNS:
                    torch.maximum(best, view(images, degrees + half_turn, flip, zoom) @ plain.T, out=best)
    return torch.maximum(best, best.T).fill_diagonal_(-1).numpy()


def group_copies(images, sure=SURE, possible=POSSIBLE, small=SMALL):
    """Return a group number per image."""
    match = best_match(images)
    ids = connected_components(coo_matrix(match >= sure), directed=False)[1]
    for _ in range(6):
        changed, sizes = False, np.bincount(ids)
        for group in sorted(np.flatnonzero((sizes > 0) & (sizes < small)), key=lambda g: sizes[g]):
            mine = ids == group
            if not 0 < mine.sum() < small:
                continue
            others = np.where(mine, -1, match[mine].max(0))
            if others.max() >= possible:
                ids[mine] = ids[others.argmax()]
                changed = True
        if not changed:
            break
    return np.unique(ids, return_inverse=True)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data-dir", default="data/lc25000")
    a = parser.parse_args()
    table = list_images(a.data_dir)
    table["group"] = ""
    for name, part in table.groupby("label"):
        ids = group_copies(load_thumbnails(part["path"]))
        table.loc[part.index, "group"] = [f"{name}_{i}" for i in ids]
        sizes = np.bincount(ids)
        print(f"{name:10s} {len(part)} images -> {len(sizes)} groups, "
              f"median size {np.median(sizes):.0f}, largest {sizes.max()}", flush=True)
    train, _, test = random_split(table)
    shared = test["group"].isin(set(train["group"])).mean()
    print(f"random split: {shared:.1%} of the test images have an altered copy in the training part")
    table["path"] = [Path(p).relative_to(a.data_dir).as_posix() for p in table["path"]]
    table.to_csv(Path(a.data_dir) / "groups.csv", index=False)


if __name__ == "__main__":
    main()
