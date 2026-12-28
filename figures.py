"""Generate publication figures and results table from experiment JSONs."""
from collections import defaultdict
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import numpy as np

from idiot.scribbles import make_scribbles

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#9c9c9c"
DPI = 160

STRANGE_MAIN = ("letters", "clothes", "scribbles", "uniform", "gaussian", "shuffled")
STRANGE_ALL = ("letters", "clothes", "scribbles", "uniform", "gaussian", "shuffled", "blank", "white")
STRANGE_LABELS = {
    "mnist": "Real digits",
    "letters": "Letters",
    "clothes": "Clothes",
    "scribbles": "Scribbles",
    "uniform": "Uniform noise",
    "gaussian": "Gaussian noise",
    "shuffled": "Shuffled pixels",
    "blank": "Blank",
    "white": "White",
}

METHODS_NO_JUNK = ("softmax", "temperature", "energy", "distance", "ensemble")
METHOD_LABELS = {
    "softmax": "Softmax",
    "temperature": "Temperature",
    "energy": "Energy",
    "distance": "Distance",
    "ensemble": "Ensemble",
}

JUNK_ROWS = (
    ("softmax", "Nothing"),
    ("junk_uniform", "Uniform"),
    ("junk_scribbles", "Scribbles"),
    ("junk_clothes", "Clothes"),
    ("junk_letters", "Letters"),
    ("junk_all", "All"),
)
JUNK_COLS = ("uniform", "scribbles", "clothes", "letters", "gaussian", "shuffled", "blank", "white")

ALL_METHODS = (
    "softmax",
    "temperature",
    "energy",
    "distance",
    "ensemble",
    "junk_uniform",
    "junk_scribbles",
    "junk_clothes",
    "junk_letters",
    "junk_all",
)
STYLE_KINDS = ("plain", "junk_letters", "junk_all", "fair_plain", "fair_letters", "fair_all")


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.7,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": TEXT,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "savefig.facecolor": "#ffffff",
    })


def data_dir() -> Path:
    env = os.environ.get("IDIOT_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / "data"


def load_json_folder(folder: Path, key_field: str):
    grouped = defaultdict(list)
    if not folder.exists():
        return grouped
    for path in sorted(folder.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        net = rec.get("net")
        key = rec.get(key_field)
        if net and key:
            grouped[(net, key)].append(rec)
    for k in grouped:
        grouped[k].sort(key=lambda r: r.get("seed", 0))
    return grouped


def mean_std(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return np.nan, np.nan
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), sd


def seed_phrase(counts):
    uniq = sorted(set(counts))
    if not uniq:
        return "0 seeds"
    if len(uniq) == 1:
        n = uniq[0]
        return f"{n} seed" if n == 1 else f"{n} seeds"
    return f"{uniq[0]} to {uniq[-1]} seeds"


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#d5d5d5")
    ax.spines["bottom"].set_color("#d5d5d5")


def load_example_images():
    root = data_dir()
    with np.load(root / "mnist.npz") as z:
        mnist_train = np.asarray(z["x_train"], dtype=np.uint8)
        mnist_test = np.asarray(z["x_test"], dtype=np.uint8)
        mnist_y_test = np.asarray(z["y_test"], dtype=np.int64)
    with np.load(root / "fashion.npz") as z:
        fashion_test = np.asarray(z["x_test"], dtype=np.uint8)
    with np.load(root / "letters.npz") as z:
        letters_test = np.asarray(z["x_test"], dtype=np.uint8)
        letters_y_test = np.asarray(z["y_test"], dtype=np.int64)
    with np.load(root / "other_digits.npz") as z:
        other_test = np.asarray(z["x_test"], dtype=np.uint8)
        other_y_test = np.asarray(z["y_test"], dtype=np.int64)

    # Pick recognizable examples for headline strip
    digit_img = mnist_test[np.where(mnist_y_test == 3)[0][1]]
    letter_img = letters_test[np.where(letters_y_test == 0)[0][0]]  # 'A'
    clothes_img = fashion_test[0]
    scribble_img = make_scribbles(5, seed=102)[2]
    uniform_img = np.random.default_rng(103).integers(0, 256, size=(28, 28), dtype=np.uint8)
    mean_px = float(mnist_train.astype(np.float32).mean())
    std_px = float(mnist_train.astype(np.float32).std())
    gaussian_img = np.rint(
        np.random.default_rng(104).normal(mean_px, std_px, size=(28, 28))
    ).clip(0, 255).astype(np.uint8)
    flat = digit_img.reshape(-1)
    shuffled_img = flat[np.random.default_rng(106).permutation(flat.size)].reshape(28, 28)

    headline_imgs = {
        "mnist": digit_img,
        "letters": letter_img,
        "clothes": clothes_img,
        "scribbles": scribble_img,
        "uniform": uniform_img,
        "gaussian": gaussian_img,
        "shuffled": shuffled_img,
    }

    # One example per letter A..Z from letters.npz test split
    per_letter_imgs = []
    for c in range(26):
        idxs = np.where(letters_y_test == c)[0]
        # Pick a clean mid-ink example from the first 10 test images of that letter
        cand = letters_test[idxs[:10]]
        ink = cand.mean(axis=(1, 2))
        pick = int(np.argsort(ink)[len(ink) // 2])
        per_letter_imgs.append(cand[pick])

    # 5 matched digits from MNIST and EMNIST (other_digits), plus 5 EMNIST letters
    strip_digits = [0, 1, 3, 5, 8]
    mnist_strip = [mnist_test[np.where(mnist_y_test == d)[0][2]] for d in strip_digits]
    emnist_strip = [other_test[np.where(other_y_test == d)[0][2]] for d in strip_digits]
    letter_picks = [0, 1, 4, 14, 18]  # A, B, E, O, S
    letters_strip = [per_letter_imgs[c] for c in letter_picks]

    return {
        "headline": headline_imgs,
        "per_letter": per_letter_imgs,
        "mnist_strip": mnist_strip,
        "emnist_strip": emnist_strip,
        "letters_strip": letters_strip,
    }
