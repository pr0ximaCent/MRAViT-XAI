# Method in detail

## Shapes for a 224 x 224 image

| Step | Shape |
|---|---|
| ViT-B/16 patch tokens, without the class token | 196 x 768 |
| Laid out as a grid | 768 x 14 x 14 |
| Pooled at three scales | 7 x 7, 4 x 4, 1 x 1 |
| Each scale through a small bottleneck (768 → 96 → 768) and back to full size | 768 x 14 x 14 |
| Weighted sum of the three scales | 768 x 14 x 14 |
| Self-attention over all 196 positions, 8 heads | 768 x 14 x 14 |
| Added to the ViT grid, averaged, projected | 512 |
| Classifier | 5 |

## Multi-resolution attention

For the ViT grid $X$ and scales $s \in \lbrace 7, 4, 1 \rbrace$:

$$M_s = \text{resize}\left(\text{bottleneck}\left(\text{pool}_{s \times s}(X)\right)\right)$$

$$w = \text{softmax}\left(\text{linear}\left(\text{mean}(M_7),\ \text{mean}(M_4),\ \text{mean}(M_1)\right)\right)$$

$$M = \sum_s w_s M_s$$

The weights $w$ are different for every image. One image can rely on fine detail and another on the overall layout. `model(x, return_scales=True)` returns them.

## Cross-scale refinement

Self-attention over the 196 grid positions of $M$, so that distant regions can inform each other. The result is added to $X$.

## Focal loss

$$L = -\alpha(1 - p)^{\gamma}\log p, \qquad \gamma = 2,\ \alpha = 0.2$$

$p$ is the probability of the correct class. Images the model already gets right add almost nothing, so training concentrates on the hard ones. This also makes the loss values much smaller than with ordinary cross-entropy.

## Training

| Setting | Value |
|---|---|
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | One-cycle schedule with a peak of 3e-5 |
| Batch size | 64 |
| Epochs | Up to 10, stops after 3 without an improvement of at least 0.001 |
| Gradient clipping | 1.0 |
| Augmentation | Random crop, flip, rotation, colour, small shifts and shears |

## Finding altered copies

`groups.py` does not need a trained model. It compares the images directly:

1. Shrink each image to 24 x 24 grey pixels and keep a round area, so turning loses no corners.
2. Compare all pairs within a class under 176 changes: 11 angles from −25° to 25°, upside down or not, mirrored or not, 4 zoom levels.
3. Join pairs with a correlation of at least 0.75.
4. Let each group with fewer than 10 images join the group it matches best, if the correlation is at least 0.40.

The thresholds were chosen on two of the five classes, healthy lung and healthy colon. They were judged by how well they give the known structure of 250 originals with 20 images each.

## What differs from the original notebook

| Topic | Original notebook | This repo |
|---|---|---|
| Split | Random over all images | Random by default, `--split grouped` keeps copies together |
| Ablations | No code | `--variant vit` and `--variant mra` |
| Unused layer | A linear layer (`final_proj`) was created but never used | Left out. The output is identical. |
| Layout | One notebook | Package, tests, command line |

The model, loss, training settings, split sizes and seed are the same.
