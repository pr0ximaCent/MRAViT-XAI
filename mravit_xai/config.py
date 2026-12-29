"""Every setting in one place. The defaults are the ones used in the original run."""

from dataclasses import asdict, dataclass


@dataclass
class Config:
    # data
    data_dir: str = "data/lc25000"
    image_size: int = 224
    split: str = "random"  # "random" = original run, "grouped" = near-copies stay together
    seed: int = 42

    # model: "full", "mra" (no cross-scale attention) or "vit" (plain ViT)
    variant: str = "full"
    reduction: int = 8
    heads: int = 8

    # training
    epochs: int = 10
    batch_size: int = 64
    lr: float = 3e-5
    weight_decay: float = 0.01
    gamma: float = 2.0
    patience: int = 3
    min_delta: float = 0.001

    def to_dict(self):
        return asdict(self)
