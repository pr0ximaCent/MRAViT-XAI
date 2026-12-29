import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from mravit_xai.config import Config
from mravit_xai.data import CLASSES, build_transform, grouped_split, list_images, make_splits, random_split
from mravit_xai.evaluate import load_model, score
from mravit_xai.explain import colour_regions, explain_image, make_predictor
from mravit_xai.groups import group_copies, load_thumbnails
from mravit_xai.model import CrossScaleRefinement, FocalLoss, MRAViT, MultiResolutionAttention
from mravit_xai.train import train


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    """Fake tissue: each class is a different colour."""
    root, rng = tmp_path_factory.mktemp("lc"), np.random.default_rng(0)
    for i, name in enumerate(CLASSES):
        folder = root / "images" / name
        folder.mkdir(parents=True)
        for n in range(10):
            pixels = np.clip(np.array([40 * i, 200 - 30 * i, 120]) + rng.normal(0, 9, (40, 40, 3)), 0, 255)
            Image.fromarray(pixels.astype("uint8")).save(folder / f"{n}.jpeg")
    return root


def test_random_split_sizes_and_balance(data_dir):
    parts = random_split(list_images(data_dir))
    assert [len(p) for p in parts] == [35, 5, 10]
    assert len(set().union(*(p["path"] for p in parts))) == 50
    assert all(p["label"].value_counts().nunique() == 1 for p in parts)


def test_split_matches_the_original_run_sizes():
    table = pd.DataFrame({"path": range(25000), "label": np.repeat(CLASSES, 5000)})
    assert [len(p) for p in random_split(table)] == [17500, 2500, 5000]


def test_grouped_split_keeps_copies_together():
    table = pd.DataFrame({"path": range(1000), "label": np.repeat(CLASSES, 200)})
    table["group"] = [f"{l}_{i % 20}" for i, l in enumerate(table["label"])]
    a, b, c = (set(p["group"]) for p in grouped_split(table))
    assert not (a & b or a & c or b & c) and len(a | b | c) == 100


def test_missing_data_gives_a_helpful_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        list_images(tmp_path)
    with pytest.raises(FileNotFoundError, match="mravit_xai.groups"):
        make_splits(Config(data_dir=str(tmp_path), split="grouped"))


def test_altered_copies_are_grouped(tmp_path):
    """Three smooth random images, each saved plain, flipped, turned with a crop, and upside down."""
    rng, paths = np.random.default_rng(1), []
    for n in range(3):
        image = Image.fromarray(rng.integers(0, 255, (9, 9, 3), dtype=np.uint8)).resize((256, 256), Image.BICUBIC)
        turned = image.rotate(12, Image.BICUBIC).crop((26, 26, 230, 230)).resize((256, 256))
        for k, copy in enumerate((image, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), turned, image.rotate(180))):
            paths.append(tmp_path / f"{n}{k}.png")
            copy.save(paths[-1])
    # Real groups have about 20 images. These have 4, so only smaller ones count as leftovers.
    assert group_copies(load_thumbnails(paths), small=3).tolist() == [0] * 4 + [1] * 4 + [2] * 4


def test_leftovers_join_their_best_match_only(monkeypatch):
    match = np.full((7, 7), -1.0, "float32")
    match[:3, :3] = match[3:6, 3:6] = 0.9          # two clear groups of three
    match[6, 0] = match[0, 6] = 0.5                 # one leftover, closer to the second group
    match[6, 3] = match[3, 6] = 0.6
    monkeypatch.setattr("mravit_xai.groups.best_match", lambda images: match)
    assert group_copies(None, small=3).tolist() == [0, 0, 0, 1, 1, 1, 1]
    assert len(set(group_copies(None, small=3, possible=0.7))) == 3


def test_scale_weights_sum_to_one_and_shape_is_kept():
    mixed, weights = MultiResolutionAttention(32)(torch.randn(4, 32, 14, 14))
    assert mixed.shape == (4, 32, 14, 14) and weights.shape == (4, 3)
    assert torch.allclose(weights.sum(1), torch.ones(4))


def test_refinement_lets_distant_positions_interact():
    layer = CrossScaleRefinement(16, heads=4).eval()
    x = torch.randn(1, 16, 6, 6)
    changed = x.clone()
    changed[:, :, 0, 0] += torch.randn(16) * 3
    assert not torch.allclose(layer(x)[:, :, 5, 5], layer(changed)[:, :, 5, 5])


def test_variants_differ_only_by_the_named_parts():
    models = {v: MRAViT(variant=v, pretrained=False) for v in ("full", "mra", "vit")}
    assert models["vit"].mra is None and models["mra"].refine is None and models["full"].refine is not None
    x = torch.randn(1, 3, 224, 224)
    for m in models.values():
        assert m.eval()(x).shape == (1, 5)
    assert models["full"].patch_grid(x).shape == (1, 768, 14, 14)
    with pytest.raises(ValueError):
        MRAViT(variant="other", pretrained=False)


def test_focal_loss():
    logits, y = torch.randn(6, 5), torch.tensor([0, 1, 2, 3, 4, 0])
    plain = FocalLoss(gamma=0, alpha=[1.0] * 5)(logits, y)
    assert plain.item() == pytest.approx(F.cross_entropy(logits, y).item(), abs=1e-5)
    sure, unsure = torch.eye(5)[:1] * 8, torch.eye(5)[:1]
    assert FocalLoss()(sure, y[:1]) < FocalLoss()(unsure, y[:1]) / 100


def test_score():
    y = np.array([0, 1, 2, 3, 4])
    result, _, matrix = score(y, np.eye(5)[[0, 1, 4, 3, 4]])
    assert result["accuracy"] == 0.8 and matrix.loc["lung_aca", "lung_scc"] == 1


def test_train_load_and_explain(data_dir, tmp_path):
    log = train(Config(data_dir=str(data_dir), epochs=1, batch_size=5), tmp_path, limit=10,
                workers=0, pretrained=False)
    assert np.isfinite(log["train_loss"]).all()
    model, cfg = load_model(tmp_path)
    assert cfg.variant == "full" and not model.training
    image = np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8)
    label, weights, segments = explain_image(image, make_predictor(model, 224, "cpu"), samples=6, regions=3)
    assert 0 <= label < 5 and len(weights) <= 3
    assert colour_regions(image, weights, segments).shape == (224, 224, 3)


def test_transform_shape():
    assert build_transform(train=True)(Image.new("RGB", (300, 300))).shape == (3, 224, 224)
