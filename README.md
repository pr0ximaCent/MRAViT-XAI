# MRAViT-XAI: Reading Tissue Images at Several Scales

**A vision transformer sorts lung and colon tissue images into cancer and healthy tissue. It looks at each image coarsely and finely at once, and shows which regions led to its answer.**

![Framework](assets/framework.png)

| | |
|---|---|
| **Task** | Sort a microscope image into one of 5 tissue types |
| **Model** | ViT-B/16 with two added attention blocks, 89 million parameters |
| **Data** | LC25000: 25,000 images, 5,000 per class |
| **Explanations** | LIME |
| **Test accuracy** | **99.90%** on 5,000 images with a random split. See the [note on altered copies](#read-this-first-altered-copies). |

## Contents

[The idea](#the-idea) · [Method](#method) · [Results](#results) · [How to run](#how-to-run) · [Files](#files) · [Ideas for changing it](#ideas-for-changing-it) · [Limitations](#limitations) · [Data](#data)

## The idea

A pathologist zooms in and out: the shape of single cells matters, and so does how they are arranged. A standard vision transformer cuts the image into patches of one size and has no built-in way to combine scales.

This project adds two blocks on top of the transformer:

1. **Multi-resolution attention (MRA).** Summarises the image at three scales and learns, for each image, how much each scale should count.
2. **Cross-scale attention refinement (CSAR).** Lets distant regions of that combined view inform each other.

## Method

```
image 224 x 224
   -> ViT-B/16 ------------------> grid 14 x 14, 768 numbers per position
        -> MRA: pool to 7 x 7, 4 x 4 and 1 x 1, then a weighted sum
             -> CSAR: self-attention over all 196 positions
   -> add to the ViT grid -> average -> 512 numbers -> 5 classes
```

| Part | Choice |
|---|---|
| Starting weights | ImageNet |
| Loss | Focal loss (γ = 2): images the model already gets right count less |
| Optimizer | AdamW, one-cycle learning rate up to 3e-5 |
| Training | Up to 10 epochs, batch size 64, early stopping after 3 epochs |
| Augmentation | Crop, flip, rotation, colour changes, small shifts and shears |
| Split | 17,500 training, 2,500 validation, 5,000 test |

Formulas and shapes: [docs/METHOD.md](docs/METHOD.md).

## Read this first: altered copies

LC25000 was made from only **1,250 original images**. Each was flipped, turned and cropped until there were 25,000. The files do not say which images belong together.

With a random split, altered copies of the same original land in both training and test. The test then partly checks whether the model recognises pictures it has already seen.

`python -m mravit_xai.groups` finds the copies again by lining the images up:

![Three originals, eight altered copies each](assets/altered_copies.jpg)

*Each row shows eight files that come from one original.*

| | Count |
|---|---|
| Real number of originals | 1,250 |
| Groups found by the script | 1,280 |
| Images per group, median | 20 |
| **Test images with an altered copy in the training part, random split** | **99.8%** |
| Same, with `--split grouped` | 0%, apart from copies the script misses |

`--split grouped` keeps all copies of one original in the same part. It has not been run for a full training yet. Expect a lower and more realistic accuracy.

## Results

All numbers here come from the **original run**: random split, one seed.

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Colon adenocarcinoma | 1.000 | 1.000 | 1.000 | 1,000 |
| Colon, healthy | 1.000 | 1.000 | 1.000 | 1,000 |
| Lung adenocarcinoma | 0.998 | 0.997 | 0.998 | 1,000 |
| Lung, healthy | 1.000 | 1.000 | 1.000 | 1,000 |
| Lung squamous cell carcinoma | 0.997 | 0.998 | 0.998 | 1,000 |

There were 5 errors in 5,000 images, all between the two lung cancers. No cancer was called healthy.

| Confusion matrix | Training curves |
|---|---|
| ![Confusion matrix](assets/confusion_matrix.png) | ![Training curves](assets/training_curves.png) |

<details>
<summary>ROC curves</summary>

![ROC curves](assets/roc_curves.png)
</details>

### What each block adds

| Model | Test accuracy |
|---|---|
| ViT alone | 96.04% |
| ViT + MRA | 97.36% |
| ViT + MRA + CSAR | **99.90%** |

The first two rows were reported earlier, and their training logs were not kept. Both can be run again with `--variant vit` and `--variant mra`.

### Explanations

Green regions pushed the model towards its answer, red regions pushed against it.

![LIME samples](assets/lime_samples.png)

**How to read them:** for both lung cancers the green regions cover dense cell areas, but also some empty background. For healthy lung almost everything is red, although the answer is correct: hiding the marked regions made the model even more sure of "healthy". The maps show what the model used. They do not prove that it reads tissue like a pathologist.

## How to run

### 1. Set up

Needs Python 3.10 or newer. Tested with Python 3.12.

```bash
git clone https://github.com/pr0ximaCent/MRAViT-XAI.git
cd MRAViT-XAI
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

On Windows, `pip` installs the CPU version of PyTorch. For an NVIDIA GPU, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/) first. The code picks the GPU by itself when there is one.

### 2. Check that it works

```bash
pytest                                     # small made-up images, no download of the dataset
```

### 3. Get the data

```bash
python scripts/download_data.py            # about 1.9 GB, no account needed
python -m mravit_xai.groups                # finds altered copies, needed for --split grouped
```

### 4. Train, score, explain

```bash
python -m mravit_xai.train --quick                   # optional: a few images, to check the setup
python -m mravit_xai.train --split grouped           # copies stay together
python -m mravit_xai.evaluate --run runs/full_grouped
python -m mravit_xai.explain  --run runs/full_grouped
```

| Goal | Command |
|---|---|
| Repeat the original run | `python -m mravit_xai.train` |
| Plain ViT | `python -m mravit_xai.train --variant vit --split grouped` |
| Without cross-scale attention | `python -m mravit_xai.train --variant mra --split grouped` |

| `train` option | Default | Meaning |
|---|---|---|
| `--split` | random | `random` as in the original run, or `grouped` |
| `--variant` | full | `full`, `mra` or `vit` |
| `--epochs` | 10 | Passes over the training images |
| `--batch-size` | 64 | The original run used a 16 GB card. Lower it for smaller ones. |
| `--lr` | 3e-5 | Highest learning rate |
| `--seed` | 42 | Change it to repeat a run. The data split changes with it. |

## Files

```
mravit_xai/
  config.py      every setting, with the original values as defaults
  data.py        image list, random and grouped split, loaders
  groups.py      finds altered copies of the same original
  model.py       ViT, MRA, CSAR, focal loss (start here)
  train.py       training
  evaluate.py    test scores
  explain.py     LIME maps
  plots.py       figures
scripts/         dataset download
tests/           checks on made-up images
data/            dataset notes. Images are downloaded, not stored here.
docs/METHOD.md   shapes, formulas, and what differs from the original notebook
notebooks/       the original notebook, without images
results/original_run/   training log and confusion matrix as CSV
assets/          figures of the original run
```

## Ideas for changing it

| Idea | Where |
|---|---|
| Compare all three variants on the grouped split | The table above, with several seeds |
| See which scale the model prefers for each tissue | `model(x, return_scales=True)` |
| Try other scales | `pool_sizes` in `MultiResolutionAttention` |
| Start from a model trained on tissue images | `self.vit` in `model.py` |
| Test on images from another hospital | A new folder with the same class names |
| Try another explanation method, such as attention rollout | A new function in `explain.py` |

## Limitations

- **Altered copies.** The 99.90% comes from a random split, so it is probably too high. See [above](#read-this-first-altered-copies).
- **One seed.** Differences between the variants may partly be chance.
- **One source.** All images come from one collection. Other microscopes and stains look different.
- **Five clean classes.** Real slides contain mixed and unclear tissue.
- This is a research project, not a medical tool.

## Data

[LC25000](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images), CC BY-SA 4.0 as listed on Kaggle. The images are not stored in this repo, except for the examples in the figure above. More in [data/README.md](data/README.md).
