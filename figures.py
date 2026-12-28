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


def make_headline(main_res, imgs, out_dir: Path):
    ds = main_res.get(("cnn", "softmax"), [])
    if not ds:
        return
    n_seeds = len(ds)

    rows = []
    m_real, _ = mean_std([d["mnist_test"]["mean_max_prob"] * 100.0 for d in ds])
    rows.append(("mnist", STRANGE_LABELS["mnist"], m_real, GREY))

    strange_rows = []
    for k in STRANGE_MAIN:
        m_val, _ = mean_std([d["strange"][k]["mean_max_prob"] * 100.0 for d in ds])
        strange_rows.append((k, STRANGE_LABELS[k], m_val, BLUE))
    strange_rows.sort(key=lambda r: r[2], reverse=True)
    rows.extend(strange_rows)

    min_strange = min(r[2] for r in strange_rows)
    max_strange = max(r[2] for r in strange_rows)
    if min_strange >= 50.0 and max_strange >= 75.0:
        title = "The plain network stays confident on inputs that are not digits"
    else:
        title = "Mean highest probability of the plain network on digits and strange inputs"

    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=DPI)
    y = np.arange(len(rows))
    vals = [r[2] for r in rows]
    colors = [r[3] for r in rows]

    ax.barh(y, vals, height=0.60, color=colors, edgecolor="none", zorder=3)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in rows], fontsize=10, color=TEXT)
    ax.tick_params(axis="y", length=0, pad=34)
    ax.tick_params(axis="x", length=3, color="#cccccc")
    ax.xaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    clean_spines(ax)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Mean highest probability", color=MUTED, fontsize=9.5, labelpad=6)

    for yi, (key, _, val, _) in enumerate(rows):
        ax.text(
            val + 1.4,
            yi,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=TEXT,
        )
        img = imgs["headline"][key]
        oi = OffsetImage(img, cmap="gray", norm=plt.Normalize(0, 255), zoom=0.78, interpolation="nearest")
        ab = AnnotationBbox(
            oi,
            (0.0, yi),
            xybox=(-16, 0),
            xycoords=("axes fraction", "data"),
            boxcoords="offset points",
            frameon=True,
            pad=0.05,
            bboxprops=dict(edgecolor="#cccccc", linewidth=0.7, facecolor="#000000"),
        )
        ax.add_artist(ab)

    fig.suptitle(title, x=0.03, y=0.96, ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
    fig.text(
        0.03,
        0.895,
        "Average top softmax probability on real digits (grey) and strange test inputs (blue).",
        ha="left",
        fontsize=9.2,
        color=MUTED,
    )
    fig.text(
        0.03,
        0.02,
        f"Plain CNN, mean over {seed_phrase([n_seeds])} (10,000 MNIST test digits; 5,000 images per strange input).",
        ha="left",
        fontsize=8.2,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.24, right=0.96, top=0.83, bottom=0.17)
    fig.savefig(out_dir / "headline.png", dpi=DPI)
    plt.close(fig)


def make_letters(main_res, imgs, out_dir: Path):
    ds = main_res.get(("cnn", "softmax"), [])
    if not ds:
        return
    n_seeds = len(ds)

    counts = np.sum([np.asarray(d["strange"]["letters"]["letter_digit_counts"], dtype=np.float64) for d in ds], axis=0)
    wconf = np.sum(
        [
            np.asarray(d["strange"]["letters"]["letter_digit_counts"], dtype=np.float64)
            * np.asarray(d["strange"]["letters"]["letter_digit_mean_conf"], dtype=np.float64)
            for d in ds
        ],
        axis=0,
    )

    best_digits = []
    best_confs = []
    for i in range(26):
        j = int(np.argmax(counts[i]))
        c = counts[i, j]
        mc = (wconf[i, j] / c * 100.0) if c > 0 else 0.0
        best_digits.append(j)
        best_confs.append(mc)

    min_conf = min(best_confs)
    if min_conf >= 70.0:
        title = "Every letter gets mapped to a digit with high confidence"
    else:
        title = "Most common digit answer and confidence for each letter"

    nrows, ncols = 4, 7
    fig, axes = plt.subplots(nrows, ncols, figsize=(9.0, 6.2), dpi=DPI)
    axes_flat = axes.ravel()

    for i in range(nrows * ncols):
        ax = axes_flat[i]
        if i >= 26:
            ax.axis("off")
            continue
        letter = chr(ord("A") + i)
        digit = best_digits[i]
        conf = best_confs[i]
        ax.imshow(imgs["per_letter"][i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#d0d0d0")
            sp.set_linewidth(0.7)
        ax.set_title(letter, fontsize=9.8, fontweight="bold", color=TEXT, pad=3)
        ax.set_xlabel(f"as {digit} ({conf:.0f}%)", fontsize=8.4, color=MUTED, labelpad=3)

    fig.suptitle(title, x=0.03, y=0.965, ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
    fig.text(
        0.03,
        0.915,
        "Example test image for each letter, with the plain CNN's most common digit answer and mean sureness for that answer.",
        ha="left",
        fontsize=9.0,
        color=MUTED,
    )
    fig.text(
        0.03,
        0.018,
        f"Plain CNN (softmax), aggregated over {seed_phrase([n_seeds])} (5,000 EMNIST test letters).",
        ha="left",
        fontsize=8.2,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.04, right=0.96, top=0.85, bottom=0.09, wspace=0.26, hspace=0.58)
    fig.savefig(out_dir / "letters.png", dpi=DPI)
    plt.close(fig)


def make_junk_matrix(main_res, out_dir: Path):
    row_defs = []
    seed_counts = []
    for method, label in JUNK_ROWS:
        ds = main_res.get(("cnn", method), [])
        if ds:
            row_defs.append((method, label, ds))
            seed_counts.append(len(ds))
    if not row_defs:
        return

    mat = np.zeros((len(row_defs), len(JUNK_COLS)), dtype=np.float64)
    for r, (_, _, ds) in enumerate(row_defs):
        for c, col in enumerate(JUNK_COLS):
            m_val, _ = mean_std([d["strange"][col]["refused_share"] * 100.0 for d in ds])
            mat[r, c] = m_val

    # Check if single-junk rows beat nothing on their own kind while missing at least some others
    by_method = {m: mat[i] for i, (m, _, _) in enumerate(row_defs)}
    single_diag = []
    single_off = []
    for idx_k, k in enumerate(("uniform", "scribbles", "clothes", "letters")):
        mname = f"junk_{k}"
        if mname in by_method:
            single_diag.append(by_method[mname][idx_k])
            for j in range(4):
                if j != idx_k:
                    single_off.append(by_method[mname][j])
    all_min = float(by_method["junk_all"].min()) if "junk_all" in by_method else 0.0
    if single_diag and min(single_diag) >= 95.0 and min(single_off) <= 50.0 and all_min >= 95.0:
        title = "Training with one kind of junk misses other strange inputs"
    else:
        title = "Share of strange inputs refused by each junk-trained network"

    cmap = LinearSegmentedColormap.from_list("idiot_blue", ["#f3f8fe", "#0f4a96"])
    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=DPI)
    im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

    ax.set_xticks(np.arange(len(JUNK_COLS)))
    ax.set_xticklabels([STRANGE_LABELS[c] for c in JUNK_COLS], fontsize=9.0, color=TEXT, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(row_defs)))
    ax.set_yticklabels([label for _, label, _ in row_defs], fontsize=9.5, color=TEXT)
    ax.tick_params(length=0, pad=6)

    # Subtle cell gridlines
    ax.set_xticks(np.arange(-0.5, len(JUNK_COLS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_defs), 1), minor=True)
    ax.grid(which="minor", color="#ffffff", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt_color = "#ffffff" if v >= 55.0 else TEXT
            label_str = f"{v:.0f}%" if (v >= 99.95 or v < 0.05) else f"{v:.1f}%"
            ax.text(c, r, label_str, ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_color)

    ax.set_ylabel("Shown as junk during training", color=MUTED, fontsize=9.5, labelpad=8)
    ax.set_xlabel("Strange input at test time", color=MUTED, fontsize=9.5, labelpad=6)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_ticks([0, 25, 50, 75, 100])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.ax.tick_params(labelsize=8.5, colors=MUTED, length=0)

    fig.suptitle(title, x=0.03, y=0.96, ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
    fig.text(
        0.03,
        0.895,
        "Percent refused at the 95%-answered MNIST validation threshold. 'Nothing' is the plain softmax network.",
        ha="left",
        fontsize=9.0,
        color=MUTED,
    )
    fig.text(
        0.03,
        0.02,
        f"CNN, mean over {seed_phrase(seed_counts)} per row (5,000 images per strange set; 1 image each for blank and white).",
        ha="left",
        fontsize=8.2,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.14, right=0.91, top=0.83, bottom=0.22)
    fig.savefig(out_dir / "junk_matrix.png", dpi=DPI)
    plt.close(fig)


def make_methods(main_res, out_dir: Path):
    avail_methods = [m for m in METHODS_NO_JUNK if main_res.get(("cnn", m))]
    if not avail_methods:
        return

    # Compute refused shares (mean and std) for each method and each of the 6 main strange inputs
    stats = {}
    seed_info = []
    for m in avail_methods:
        ds = main_res[("cnn", m)]
        seed_info.append(f"{METHOD_LABELS[m].lower()} {len(ds)}")
        stats[m] = {}
        for k in STRANGE_MAIN:
            stats[m][k] = mean_std([d["strange"][k]["refused_share"] * 100.0 for d in ds])

    max_letters = max(stats[m]["letters"][0] for m in avail_methods)
    if max_letters < 75.0:
        title = "Without junk examples, no scoring method reliably refuses letters"
    else:
        title = "Share of strange inputs refused by each scoring method"

    # Order panels by average refusal ascending (hardest first)
    panel_order = sorted(
        STRANGE_MAIN,
        key=lambda k: np.mean([stats[m][k][0] for m in avail_methods]),
    )

    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.2), dpi=DPI, sharex=True, sharey=True)
    axes_flat = axes.ravel()
    y = np.arange(len(avail_methods))

    for idx, k in enumerate(panel_order):
        ax = axes_flat[idx]
        means = np.array([stats[m][k][0] for m in avail_methods], dtype=np.float64)
        sds = np.array([stats[m][k][1] for m in avail_methods], dtype=np.float64)
        err_lo = np.minimum(sds, means)
        err_hi = np.minimum(sds, 100.0 - means)

        ax.hlines(y, 0, means, color="#cfe2f7", linewidth=2.4, zorder=2)
        ax.errorbar(
            means,
            y,
            xerr=[err_lo, err_hi],
            fmt="o",
            color=BLUE,
            ecolor="#7aaee8",
            elinewidth=1.1,
            capsize=2,
            markersize=5.2,
            zorder=4,
        )
        for yi, val in enumerate(means):
            ax.text(105.0, yi, f"{val:.0f}%", ha="left", va="center", fontsize=8.2, color=TEXT)

        ax.set_title(STRANGE_LABELS[k], loc="left", fontsize=10.0, fontweight="bold", color=TEXT, pad=6)
        ax.set_xlim(0, 128)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.1)
        ax.set_yticks(y)
        ax.set_yticklabels([METHOD_LABELS[m] for m in avail_methods], fontsize=8.8)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        clean_spines(ax)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=3, color="#cccccc")

    axes_flat[0].invert_yaxis()

    fig.suptitle(title, x=0.03, y=0.96, ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
    fig.text(
        0.03,
        0.90,
        "Share refused at the 95%-answered MNIST validation threshold (dots show mean, bars show 1 SD).",
        ha="left",
        fontsize=9.0,
        color=MUTED,
    )
    fig.text(
        0.03,
        0.02,
        "CNN, seeds per method: " + ", ".join(seed_info) + " (ensemble combines 5 seeds each).",
        ha="left",
        fontsize=8.2,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.12, right=0.97, top=0.82, bottom=0.13, wspace=0.16, hspace=0.36)
    fig.savefig(out_dir / "methods.png", dpi=DPI)
    plt.close(fig)


def make_shortcut(style_res, imgs, out_dir: Path):
    conds = (
        ("plain", "Digits only"),
        ("junk_letters", "Digits + letters\nas junk"),
        ("fair_letters", "Same, with digits\nfrom both collections"),
    )
    present = [(k, lbl, style_res.get(("cnn", k), [])) for k, lbl, in conds]
    present = [p for p in present if p[2]]
    if not present:
        return

    letters_ref = []
    other_ref = []
    seed_counts = []
    by_kind = {}
    for k, _, ds in present:
        lm, lsd = mean_std([d["refused"]["letters"] * 100.0 for d in ds])
        om, osd = mean_std([(1.0 - d["other_digits"]["answered"]) * 100.0 for d in ds])
        letters_ref.append((lm, lsd))
        other_ref.append((om, osd))
        seed_counts.append(len(ds))
        by_kind[k] = (lm, om)

    # Dynamic title supported by data
    if (
        "junk_letters" in by_kind
        and "fair_letters" in by_kind
        and by_kind["junk_letters"][1] >= 80.0
        and by_kind["fair_letters"][1] <= 40.0
        and by_kind["fair_letters"][0] >= 85.0
    ):
        title = "The junk-letter network learned the dataset style, not letter shapes"
    else:
        title = "Letters refused versus real EMNIST digits wrongly refused"

    fig = plt.figure(figsize=(9.2, 4.9), dpi=DPI)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.14)
    ax = fig.add_subplot(gs[0, 0])

    x = np.arange(len(present))
    w = 0.35
    l_means = [v[0] for v in letters_ref]
    l_sds = [v[1] for v in letters_ref]
    o_means = [v[0] for v in other_ref]
    o_sds = [v[1] for v in other_ref]

    b1 = ax.bar(x - w / 2, l_means, width=w, color=BLUE, label="Letters refused", zorder=3)
    b2 = ax.bar(x + w / 2, o_means, width=w, color=ORANGE, label="EMNIST digits wrongly refused", zorder=3)
    ax.errorbar(x - w / 2, l_means, yerr=l_sds, fmt="none", ecolor="#194a85", elinewidth=1.0, capsize=2.5, zorder=4)
    ax.errorbar(x + w / 2, o_means, yerr=o_sds, fmt="none", ecolor="#9c3f11", elinewidth=1.0, capsize=2.5, zorder=4)

    for bars, sds in ((b1, l_sds), (b2, o_sds)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + sd + 2.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
                color=TEXT,
            )

    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_xticks(x)
    ax.set_xticklabels([p[1] for p in present], fontsize=8.8, color=TEXT)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=3, color="#cccccc")
    ax.yaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    clean_spines(ax)
    ax.set_ylabel("Share refused", color=MUTED, fontsize=9.5, labelpad=6)
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=2,
        columnspacing=1.2,
        fontsize=8.4,
        handlelength=1.1,
    )

    # Right side: 3 rows x 5 columns strip of MNIST digits, EMNIST digits, EMNIST letters
    sub_gs = gs[0, 1].subgridspec(3, 5, hspace=0.45, wspace=0.08)
    strip_rows = [
        ("MNIST digits", imgs["mnist_strip"]),
        ("EMNIST digits (other collection)", imgs["emnist_strip"]),
        ("EMNIST letters", imgs["letters_strip"]),
    ]
    for r, (row_title, row_imgs) in enumerate(strip_rows):
        for c, im_arr in enumerate(row_imgs):
            sax = fig.add_subplot(sub_gs[r, c])
            sax.imshow(im_arr, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            sax.set_xticks([])
            sax.set_yticks([])
            for sp in sax.spines.values():
                sp.set_edgecolor("#cccccc")
                sp.set_linewidth(0.7)
            if c == 0:
                sax.set_title(row_title, loc="left", fontsize=8.8, fontweight="bold", color=TEXT, pad=4)

    seed_parts = [f"{k} ({len(ds)})" for k, _, ds in present]
    fig.suptitle(title, x=0.03, y=0.96, ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
    fig.text(
        0.03,
        0.895,
        "Left: refusal on EMNIST letters vs real EMNIST digits. Right: sample images showing the difference in drawing style.",
        ha="left",
        fontsize=8.9,
        color=MUTED,
    )
    fig.text(
        0.03,
        0.02,
        f"CNN style check, mean and 1 SD over seeds: {', '.join(seed_parts)}.",
        ha="left",
        fontsize=8.2,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.77, bottom=0.18)
    fig.savefig(out_dir / "shortcut.png", dpi=DPI)
    plt.close(fig)


def soften(image, sigma):
    """The same blur as in style_check.py."""
    if sigma == 0:
        return image
    r = np.arange(-3, 4)
    k = np.exp(-(r ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    x = np.apply_along_axis(np.convolve, 1, image.astype(float), k, mode="same")
    return np.apply_along_axis(np.convolve, 0, x, k, mode="same")


def make_blur(style_res, out_dir: Path):
    conds = (("junk_letters", "Digits + letters as junk", ORANGE),
             ("fair_letters", "Same, with digits from both collections", BLUE),
             ("plain", "Digits only", GREY))
    runs = {k: style_res.get(("cnn", k), []) for k, _, _ in conds}
    if not all(runs.values()) or "mnist_blurred" not in runs["plain"][0]:
        return
    sigmas = sorted(runs["plain"][0]["mnist_blurred"], key=float)
    xs = [0.0] + [float(b) for b in sigmas]
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=DPI)
    fig.subplots_adjust(left=0.09, right=0.66, top=0.84, bottom=0.34)
    for kind, label, color in conds:
        ys = np.array([[1 - r["mnist"]["answered"]] + [1 - r["mnist_blurred"][b]["answered"]
                       for b in sigmas] for r in runs[kind]]) * 100
        mean = ys.mean(0)
        ax.fill_between(xs, ys.min(0), ys.max(0), color=color, alpha=0.15, linewidth=0)
        ax.plot(xs, mean, color=color, linewidth=2, marker="o", markersize=5)
        ax.annotate(f"{label}\n{mean[-1]:.0f}%", (xs[-1], mean[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    clean_spines(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_ylim(0, 104)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks(xs)
    ax.set_xticklabels(["none"] + [f"{x:g}" for x in xs[1:]], color=MUTED)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], color=MUTED)
    ax.set_ylabel("MNIST digits refused", color=MUTED)
    with np.load(data_dir() / "mnist.npz") as z:
        digit = z["x_test"][0]
    for x in xs:
        px, _ = ax.transData.transform((x, 0))
        fx = fig.transFigure.inverted().transform((px, 0))[0]
        a = fig.add_axes([fx - 0.05, 0.10, 0.10, 0.165])
        a.imshow(soften(digit, x), cmap="gray", vmin=0, vmax=255)
        a.axis("off")
    fig.text(0.03, 0.95, "What happens when known digits get a little softer",
             fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.03, 0.905, "Share of MNIST test digits refused after a small blur (size in pixels).",
             fontsize=9.5, color=MUTED)
    fig.text(0.03, 0.03, f"CNN, mean over {len(runs['plain'])} seeds, shaded: lowest to highest. "
             "The pictures show the same digit with each blur.", fontsize=8.5, color=MUTED)
    fig.savefig(out_dir / "blur.png", dpi=DPI)
    plt.close(fig)


def fmt_pm(vals, pct=True):
    m, sd = mean_std(vals)
    if np.isnan(m):
        return "-"
    if pct:
        m *= 100.0
        sd *= 100.0
    if len(vals) <= 1:
        return f"{m:.1f}"
    return f"{m:.1f} +/- {sd:.1f}"


def write_results_md(main_res, style_res, out_path: Path):
    lines = []
    lines.append("# Experiment results")
    lines.append("")
    lines.append("All percentages are mean +/- standard deviation over available seeds. Thresholds are set on MNIST validation digits so about 95% of real digits are answered.")
    lines.append("")

    # Table 1: Main experiments
    lines.append("## Main methods and junk training (`results/`)")
    lines.append("")
    cols = ["Net", "Method", "Seeds", "MNIST acc (%)", "MNIST ans (%)"] + [f"{STRANGE_LABELS[k]} ref (%)" for k in STRANGE_ALL]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")

    for net in ("cnn", "mlp"):
        for method in ALL_METHODS:
            ds = main_res.get((net, method), [])
            if not ds:
                continue
            row = [
                net,
                method,
                str(len(ds)),
                fmt_pm([d["mnist_test"]["accuracy"] for d in ds]),
                fmt_pm([d["mnist_test"]["share_answered"] for d in ds]),
            ]
            for k in STRANGE_ALL:
                row.append(fmt_pm([d["strange"][k]["refused_share"] for d in ds]))
            lines.append("| " + " | ".join(row) + " |")

    # Table 2: Plain network sureness
    lines.append("")
    lines.append("## Plain network sureness (`softmax`, mean highest probability %)")
    lines.append("")
    cols2 = ["Net", "Seeds", "Real digits (%)"] + [f"{STRANGE_LABELS[k]} (%)" for k in STRANGE_ALL]
    lines.append("| " + " | ".join(cols2) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols2)) + " |")
    for net in ("cnn", "mlp"):
        ds = main_res.get((net, "softmax"), [])
        if not ds:
            continue
        row = [net, str(len(ds)), fmt_pm([d["mnist_test"]["mean_max_prob"] for d in ds])]
        for k in STRANGE_ALL:
            row.append(fmt_pm([d["strange"][k]["mean_max_prob"] for d in ds]))
        lines.append("| " + " | ".join(row) + " |")

    # Table 3: Style / shortcut experiments
    lines.append("")
    lines.append("## Style shortcut check (`results/style/`)")
    lines.append("")
    cols3 = [
        "Net",
        "Condition",
        "Seeds",
        "MNIST acc (%)",
        "MNIST ans (%)",
        "EMNIST digits acc (%)",
        "EMNIST digits ref (%)",
        "Accepted EMNIST digits acc (%)",
        "Letters ref (%)",
        "Clothes ref (%)",
        "Scribbles ref (%)",
        "Uniform ref (%)",
        "Gaussian ref (%)",
        "Shuffled ref (%)",
    ]
    lines.append("| " + " | ".join(cols3) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols3)) + " |")
    for net in ("cnn", "mlp"):
        for kind in STYLE_KINDS:
            ds = style_res.get((net, kind), [])
            if not ds:
                continue
            row = [
                net,
                kind,
                str(len(ds)),
                fmt_pm([d["mnist"]["accuracy"] for d in ds]),
                fmt_pm([d["mnist"]["answered"] for d in ds]),
                fmt_pm([d["other_digits"]["accuracy"] for d in ds]),
                fmt_pm([1.0 - d["other_digits"]["answered"] for d in ds]),
                fmt_pm([d["other_digits"]["accuracy_answered"] for d in ds]),
                fmt_pm([d["refused"]["letters"] for d in ds]),
                fmt_pm([d["refused"]["clothes"] for d in ds]),
                fmt_pm([d["refused"]["scribbles"] for d in ds]),
                fmt_pm([d["refused"]["uniform"] for d in ds]),
                fmt_pm([d["refused"]["gaussian"] for d in ds]),
                fmt_pm([d["refused"]["shuffled"] for d in ds]),
            ]
            lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("")
    lines.append("## Without a threshold, and with softer digits (`results/style/`)")
    lines.append("")
    lines.append("Share of images where \"none of these\" is the most likely answer, and share of MNIST test digits refused after a small blur.")
    lines.append("")
    lines.append("| Net | Kind | Junk wins: MNIST | EMNIST digits | Letters | Letter O | Refused, blur 0.4 | 0.6 | 0.8 | 1.0 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for net in ("cnn", "mlp"):
        for kind in STYLE_KINDS:
            ds = style_res.get((net, kind), [])
            if not ds or "junk_wins" not in ds[0]:
                continue
            wins = [("-" if ds[0]["junk_wins"][k] is None else fmt_pm([d["junk_wins"][k] for d in ds]))
                    for k in ("mnist", "other_digits", "letters", "letter_o")]
            soft = [fmt_pm([1 - d["mnist_blurred"][b]["answered"] for d in ds])
                    for b in ("0.4", "0.6", "0.8", "1.0")]
            lines.append(f"| {net} | {kind} | " + " | ".join(wins + soft) + " |")
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    setup_style()
    root = Path(__file__).resolve().parent
    main_res = load_json_folder(root / "results", "method")
    style_res = load_json_folder(root / "results" / "style", "kind")

    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    imgs = load_example_images()

    make_headline(main_res, imgs, fig_dir)
    make_letters(main_res, imgs, fig_dir)
    make_junk_matrix(main_res, fig_dir)
    make_methods(main_res, fig_dir)
    make_shortcut(style_res, imgs, fig_dir)
    make_blur(style_res, fig_dir)
    write_results_md(main_res, style_res, root / "docs" / "results.md")
    print("Wrote figures and docs/results.md")


if __name__ == "__main__":
    main()
