"""Index of HC18 images (filenames, pixel size, reference HC) and image loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_CSV = "training_set_pixel_size_and_HC.csv"
TEST_CSV = "test_set_pixel_size.csv"
ORIG_SHAPE = (540, 800)  # (h, w) of every HC18 image


def load_index(raw_dir: Path, split: str) -> pd.DataFrame:
    """Columns: filename, pixel_size_mm, hc_mm (train only), image_path, annot_path (train only).

    The CSV headers contain spaces/units, so columns are taken by position.
    """
    if split == "train":
        df = pd.read_csv(raw_dir / TRAIN_CSV)
        df = df.iloc[:, :3]
        df.columns = ["filename", "pixel_size_mm", "hc_mm"]
        folder = raw_dir / "training_set"
        df["annot_path"] = [str(folder / f.replace(".png", "_Annotation.png")) for f in df.filename]
    elif split == "test":
        df = pd.read_csv(raw_dir / TEST_CSV).iloc[:, :2]
        df.columns = ["filename", "pixel_size_mm"]
        folder = raw_dir / "test_set"
    else:
        raise ValueError(split)
    df["image_path"] = [str(folder / f) for f in df.filename]
    return df


def read_gray(path: str | Path) -> np.ndarray:
    """uint8 grayscale image."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def to_working(img: np.ndarray, scale: float) -> np.ndarray:
    """Resize to working resolution (area interpolation = proper anti-aliasing)."""
    import cv2

    if scale == 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
