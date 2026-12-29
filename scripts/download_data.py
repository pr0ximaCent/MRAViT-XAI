"""Download LC25000 (about 1.9 GB) into data/lc25000.

No Kaggle account needed. If it fails, download it by hand from
https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images
and unzip it there.
"""

import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mravit_xai.data import list_images, random_split  # noqa: E402

URL = ("https://www.kaggle.com/api/v1/datasets/download/"
       "andrewmvd/lung-and-colon-cancer-histopathological-images")
TARGET = ROOT / "data" / "lc25000"


def main():
    if not any(TARGET.rglob("*.jpeg")):
        TARGET.mkdir(parents=True, exist_ok=True)
        archive = TARGET.parent / "lc25000.zip"
        print("downloading about 1.9 GB ...")
        urllib.request.urlretrieve(URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(TARGET)
        archive.unlink()
    table = list_images(TARGET)
    print(f"{len(table)} images  {table['label'].value_counts().to_dict()}")
    print("train / validation / test:", *(len(t) for t in random_split(table)))


if __name__ == "__main__":
    main()
