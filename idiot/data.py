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


@dataclass
class DatasetBundle:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    strange: Dict[str, torch.Tensor]
    letters_y: np.ndarray
    fashion_x_train: np.ndarray
    letters_x_train: np.ndarray
    device: torch.device


def load_data(
    device: Optional[torch.device] = None,
    folder: Optional[os.PathLike] = None,
    n_strange: int = 5000,
) -> DatasetBundle:
    """Load MNIST, Fashion-MNIST, EMNIST letters, and build strange test sets."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = data_dir(folder)

    mnist = _load_npz(root, "mnist")
    fashion = _load_npz(root, "fashion")
    letters = _load_npz(root, "letters")

    n_total = len(mnist["x_train"])
    n_val = 5000 if n_total >= 60000 else max(1, n_total // 12)
    split_rng = np.random.default_rng(SPLIT_SEED)
    perm = split_rng.permutation(n_total)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    x_train_np = mnist["x_train"][train_idx]
    y_train_np = mnist["y_train"][train_idx]
    x_val_np = mnist["x_train"][val_idx]
    y_val_np = mnist["y_train"][val_idx]
    x_test_np = mnist["x_test"]
    y_test_np = mnist["y_test"]

    n_let = min(n_strange, len(letters["x_test"]))
    let_idx = _sample_indices(len(letters["x_test"]), n_let, STRANGE_TEST_SEED + 0)
    letters_test = letters["x_test"][let_idx]
    letters_y = letters["y_test"][let_idx]

    n_clo = min(n_strange, len(fashion["x_test"]))
    clo_idx = _sample_indices(len(fashion["x_test"]), n_clo, STRANGE_TEST_SEED + 1)
    clothes_test = fashion["x_test"][clo_idx]

    scribbles_test = make_scribbles(n_strange, seed=STRANGE_TEST_SEED + 2)

    uni_rng = np.random.default_rng(STRANGE_TEST_SEED + 3)
    uniform_test = uni_rng.integers(0, 256, size=(n_strange, 28, 28), dtype=np.uint8)

    mean_px = float(x_train_np.astype(np.float32).mean())
    std_px = float(x_train_np.astype(np.float32).std())
    gau_rng = np.random.default_rng(STRANGE_TEST_SEED + 4)
    gaussian_test = (
        np.rint(gau_rng.normal(mean_px, std_px, size=(n_strange, 28, 28)))
        .clip(0.0, 255.0)
        .astype(np.uint8)
    )

    n_shuf = min(n_strange, len(x_test_np))
    shuf_idx = _sample_indices(len(x_test_np), n_shuf, STRANGE_TEST_SEED + 5)
    shuffled_test = shuffle_pixels(x_test_np[shuf_idx], seed=STRANGE_TEST_SEED + 6)

    blank_test = np.zeros((1, 28, 28), dtype=np.uint8)
    white_test = np.full((1, 28, 28), 255, dtype=np.uint8)

    strange_np = {
        "letters": letters_test,
        "clothes": clothes_test,
        "scribbles": scribbles_test,
        "uniform": uniform_test,
        "gaussian": gaussian_test,
        "shuffled": shuffled_test,
        "blank": blank_test,
        "white": white_test,
    }

    strange_gpu = {
        k: torch.from_numpy(v.copy()).to(device=device, dtype=torch.uint8)
        for k, v in strange_np.items()
    }

    return DatasetBundle(
        x_train=torch.from_numpy(x_train_np.copy()).to(device=device, dtype=torch.uint8),
        y_train=torch.from_numpy(y_train_np.copy()).to(device=device, dtype=torch.long),
        x_val=torch.from_numpy(x_val_np.copy()).to(device=device, dtype=torch.uint8),
        y_val=torch.from_numpy(y_val_np.copy()).to(device=device, dtype=torch.long),
        x_test=torch.from_numpy(x_test_np.copy()).to(device=device, dtype=torch.uint8),
        y_test=torch.from_numpy(y_test_np.copy()).to(device=device, dtype=torch.long),
        strange=strange_gpu,
        letters_y=letters_y.copy(),
        fashion_x_train=fashion["x_train"],
        letters_x_train=letters["x_train"],
        device=device,
    )


def make_junk_train(
    bundle: DatasetBundle,
    kind: str,
    seed: int,
    n_junk: Optional[int] = None,
) -> torch.Tensor:
    """Create uint8 junk training images on bundle.device from train splits or fresh seeds."""
    if kind not in JUNK_KINDS:
        raise ValueError(f"Unknown junk kind: {kind}")
    if n_junk is None:
        n_train = int(bundle.x_train.shape[0])
        n_junk = 5500 if n_train >= 55000 else max(4, n_train // 10)

    base = JUNK_TRAIN_BASE_SEED + seed * 100

    def _one_kind(k: str, count: int, offset: int) -> np.ndarray:
        if k == "uniform":
            rng = np.random.default_rng(base + offset)
            return rng.integers(0, 256, size=(count, 28, 28), dtype=np.uint8)
        if k == "scribbles":
            return make_scribbles(count, seed=base + offset)
        if k == "clothes":
            idx = _sample_indices(len(bundle.fashion_x_train), count, base + offset)
            return bundle.fashion_x_train[idx].copy()
        if k == "letters":
            idx = _sample_indices(len(bundle.letters_x_train), count, base + offset)
            return bundle.letters_x_train[idx].copy()
        raise ValueError(f"Unknown junk kind: {k}")

    if kind == "all":
        parts = []
        subkinds = ("uniform", "scribbles", "clothes", "letters")
        q, r = divmod(n_junk, len(subkinds))
        for i, sk in enumerate(subkinds):
            count = q + (1 if i < r else 0)
            parts.append(_one_kind(sk, count, offset=10 + i))
        arr = np.concatenate(parts, axis=0)
        rng = np.random.default_rng(base + 20)
        arr = arr[rng.permutation(len(arr))]
    else:
        offsets = {"uniform": 1, "scribbles": 2, "clothes": 3, "letters": 4}
        arr = _one_kind(kind, n_junk, offset=offsets[kind])

    return torch.from_numpy(arr).to(device=bundle.device, dtype=torch.uint8)
