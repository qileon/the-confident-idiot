"""Data loading, fixed splits, strange test inputs, and junk training sets."""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from idiot.scribbles import make_scribbles

SPLIT_SEED = 0
STRANGE_TEST_SEED = 100
JUNK_TRAIN_BASE_SEED = 20000

STRANGE_NAMES = (
    "letters",
    "clothes",
    "scribbles",
    "uniform",
    "gaussian",
    "shuffled",
    "blank",
    "white",
)
JUNK_KINDS = ("uniform", "scribbles", "clothes", "letters", "all")


def data_dir(path: Optional[os.PathLike] = None) -> Path:
    if path is not None:
        return Path(path)
    env = os.environ.get("IDIOT_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent.parent / "data"


def _load_npz(folder: Path, name: str) -> Dict[str, np.ndarray]:
    with np.load(folder / f"{name}.npz") as z:
        return {
            "x_train": np.asarray(z["x_train"], dtype=np.uint8),
            "y_train": np.asarray(z["y_train"], dtype=np.int64),
            "x_test": np.asarray(z["x_test"], dtype=np.uint8),
            "y_test": np.asarray(z["y_test"], dtype=np.int64),
        }


def _sample_indices(n_total: int, n_take: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    replace = n_take > n_total
    return rng.choice(n_total, size=n_take, replace=replace)


def shuffle_pixels(images: np.ndarray, seed: int) -> np.ndarray:
    """Permute pixels independently inside each 28x28 image."""
    rng = np.random.default_rng(seed)
    n = len(images)
    flat = images.reshape(n, -1)
    out = np.empty_like(flat)
    n_pix = flat.shape[1]
    for i in range(n):
        perm = rng.permutation(n_pix)
        out[i] = flat[i, perm]
    return out.reshape(images.shape)
