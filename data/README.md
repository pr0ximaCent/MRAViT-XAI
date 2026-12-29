# Data

The images are downloaded, not stored in this repo:

```bash
python scripts/download_data.py            # about 1.9 GB -> data/lc25000
python -m mravit_xai.groups                # writes data/lc25000/groups.csv
```

Source: [Lung and Colon Cancer Histopathological Images (LC25000)](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images), listed as CC BY-SA 4.0. If the script fails, download the zip in a browser and unpack it into `data/lc25000`. Any folder layout works, as long as each image sits in a folder with its class name.

| Folder | Tissue | Images | Originals |
|---|---|---|---|
| `colon_aca` | Colon adenocarcinoma | 5,000 | 250 |
| `colon_n` | Colon, healthy | 5,000 | 250 |
| `lung_aca` | Lung adenocarcinoma | 5,000 | 250 |
| `lung_n` | Lung, healthy | 5,000 | 250 |
| `lung_scc` | Lung squamous cell carcinoma | 5,000 | 250 |

## Split

70% training, 10% validation and 20% test, with the same number of images per class: 17,500 / 2,500 / 5,000.

## Altered copies

The publishers turned 1,250 originals into 25,000 images with flips and rotations. `groups.csv` has one row per image with a group name, and images with the same group come from the same original.

| Class | Groups found (real: 250) | Median size (real: 20) | Largest |
|---|---|---|---|
| `colon_aca` | 250 | 20 | 34 |
| `colon_n` | 254 | 20 | 31 |
| `lung_aca` | 247 | 20 | 45 |
| `lung_n` | 250 | 20 | 33 |
| `lung_scc` | 279 | 19 | 33 |

With the random split, 99.8% of the test images share a group with a training image. With the grouped split, the parts hold 17,491 / 2,488 / 5,021 images.

The grouping is an estimate. A few originals may be split over two groups, and very similar originals may share one.
