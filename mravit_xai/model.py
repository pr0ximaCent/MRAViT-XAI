"""ViT-B/16 + multi-resolution attention + cross-scale attention + classifier.

Shapes for a 224 x 224 image:
    ViT patch tokens         B x 196 x 768
    reshaped to a grid       B x 768 x 14 x 14
    three pooled scales      7 x 7, 4 x 4, 1 x 1, each resized back to 14 x 14
    weighted sum of scales   B x 768 x 14 x 14
    self-attention           over the 196 grid positions
    average pool, project    B x 512
    classifier               B x 5
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

VARIANTS = ("full", "mra", "vit")


class MultiResolutionAttention(nn.Module):
    """Looks at the feature grid at several scales and learns how much each scale matters."""

    def __init__(self, dim, reduction=8, pool_sizes=(7, 4, 1)):
        super().__init__()
        small = max(1, dim // reduction)
        self.scales = nn.ModuleList(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(size),
                nn.Conv2d(dim, small, 1, bias=False),
                nn.BatchNorm2d(small),
                nn.GELU(),
                nn.Conv2d(small, dim, 1, bias=False),
                nn.BatchNorm2d(dim),
            )
            for size in pool_sizes
        )
        self.weigh = nn.Linear(dim * len(pool_sizes), len(pool_sizes))

    def forward(self, x):
        maps = [
            F.interpolate(scale(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
            for scale in self.scales
        ]
        summary = torch.cat([m.mean((2, 3)) for m in maps], dim=1)
        weights = self.weigh(summary).softmax(dim=1)  # B x scales, sums to 1
        mixed = sum(w[:, None, None, None] * m for w, m in zip(weights.unbind(1), maps))
        return mixed, weights


class CrossScaleRefinement(nn.Module):
    """Self-attention over grid positions, so distant regions can inform each other."""

    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, c, h, w = x.shape
        seq = self.norm(x.flatten(2).transpose(1, 2))
        attended = self.attention(seq, seq, seq, need_weights=False)[0]
        return (seq + self.dropout(attended)).transpose(1, 2).reshape(b, c, h, w)


class MRAViT(nn.Module):
    def __init__(self, classes=5, variant="full", reduction=8, heads=8, pretrained=True):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vit = models.vit_b_16(weights=weights)
        dim = self.vit.hidden_dim
        self.vit.heads = nn.Identity()
        self.mra = MultiResolutionAttention(dim, reduction) if variant != "vit" else None
        self.refine = CrossScaleRefinement(dim, heads) if variant == "full" else None
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 512), nn.GELU(), nn.Dropout(0.2))
        self.classifier = nn.Linear(512, classes)

    def patch_grid(self, x):
        """Last ViT layer without the class token, laid out as an image-like grid."""
        tokens = self.vit._process_input(x)
        cls = self.vit.class_token.expand(len(x), -1, -1)
        tokens = self.vit.encoder(torch.cat([cls, tokens], dim=1))[:, 1:]
        side = math.isqrt(tokens.shape[1])
        return tokens.transpose(1, 2).reshape(len(x), -1, side, side)

    def forward(self, x, return_scales=False):
        grid, weights = self.patch_grid(x), None
        if self.mra is not None:
            mixed, weights = self.mra(grid)
            grid = grid + (self.refine(mixed) if self.refine is not None else mixed)
        logits = self.classifier(self.project(grid.mean((2, 3))))
        return (logits, weights) if return_scales else logits


class FocalLoss(nn.Module):
    """Cross-entropy that pays less attention to images the model already gets right."""

    def __init__(self, classes=5, gamma=2.0, alpha=None):
        super().__init__()
        alpha = torch.full((classes,), 1 / classes) if alpha is None else torch.as_tensor(alpha).float()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, logits, labels):
        log_p = F.log_softmax(logits.float().clamp(-20, 20), dim=1)
        log_pt = log_p.gather(1, labels[:, None]).squeeze(1)
        return (-self.alpha[labels] * (1 - log_pt.exp()) ** self.gamma * log_pt).mean()
