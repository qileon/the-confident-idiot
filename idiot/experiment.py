"""Run a single network/method/seed experiment end to end with atomic JSON output."""
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from idiot.data import DatasetBundle, JUNK_KINDS, STRANGE_NAMES, make_junk_train
from idiot.nets import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LR,
    DEFAULT_STEPS,
    load_weights_npz,
    make_net,
    predict_logits,
    predict_logits_and_features,
    save_weights_npz,
    train_net,
)
from idiot.scores import (
    auroc,
    energy_score,
    fit_mahalanobis,
    fit_temperature,
    mahalanobis_score,
    softmax_probs,
    softmax_score,
    temperature_score,
    threshold_from_val,
)

PLAIN_METHODS = ("softmax", "temperature", "energy", "distance")
JUNK_METHODS = tuple(f"junk_{k}" for k in JUNK_KINDS)
ALL_METHODS = ("softmax", "temperature", "energy", "distance", "ensemble") + JUNK_METHODS


def result_path(results_dir: Path, net_kind: str, method: str, seed: int) -> Path:
    return Path(results_dir) / f"{net_kind}_{method}_s{seed}.json"


def plain_weights_path(results_dir: Path, net_kind: str, seed: int) -> Path:
    return Path(results_dir) / "weights" / f"{net_kind}_plain_s{seed}.npz"


def junk_weights_path(results_dir: Path, net_kind: str, method: str, seed: int) -> Path:
    return Path(results_dir) / "weights" / f"{net_kind}_{method}_s{seed}.npz"


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def get_or_train_plain(
    bundle: DatasetBundle,
    net_kind: str,
    seed: int,
    results_dir: Path,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
) -> torch.nn.Module:
    wpath = plain_weights_path(results_dir, net_kind, seed)
    model = make_net(net_kind, num_classes=10, seed=seed, device=bundle.device)
    if wpath.exists():
        return load_weights_npz(model, wpath, device=bundle.device)
    train_net(
        model,
        bundle.x_train,
        bundle.y_train,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )
    save_weights_npz(model, wpath)
    return model


def _evaluate_outputs(
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    test_probs: np.ndarray,
    y_test: np.ndarray,
    strange_outputs: Dict[str, tuple],
    letters_y: np.ndarray,
) -> tuple:
    tau = threshold_from_val(val_scores, q=0.05)

    test_digit_probs = test_probs[:, :10]
    test_pred = np.argmax(test_digit_probs, axis=1)
    test_max_prob = np.max(test_digit_probs, axis=1)
    correct = test_pred == y_test
    answered = test_scores >= tau

    mnist_metrics = {
        "accuracy": float(np.mean(correct)),
        "share_answered": float(np.mean(answered)),
        "accuracy_answered": float(np.mean(correct[answered])) if np.any(answered) else 0.0,
        "mean_conf_wrong": float(np.mean(test_max_prob[~correct])) if np.any(~correct) else 0.0,
        "mean_max_prob": float(np.mean(test_max_prob)),
        "share_above_09": float(np.mean(test_max_prob > 0.9)),
        "share_above_099": float(np.mean(test_max_prob > 0.99)),
    }

    strange_metrics = {}
    for name in STRANGE_NAMES:
        s_scores, s_probs = strange_outputs[name]
        s_digit_probs = s_probs[:, :10]
        s_pred = np.argmax(s_digit_probs, axis=1)
        s_max_prob = np.max(s_digit_probs, axis=1)

        entry: Dict[str, Any] = {
            "n": int(len(s_scores)),
            "mean_max_prob": float(np.mean(s_max_prob)),
            "share_above_09": float(np.mean(s_max_prob > 0.9)),
            "share_above_099": float(np.mean(s_max_prob > 0.99)),
            "digit_counts": np.bincount(s_pred, minlength=10).tolist(),
            "refused_share": float(np.mean(s_scores < tau)),
            "auroc": auroc(test_scores, s_scores),
        }

        if name == "letters":
            counts = np.zeros((26, 10), dtype=np.int64)
            conf_sum = np.zeros((26, 10), dtype=np.float64)
            valid = (letters_y >= 0) & (letters_y < 26)
            np.add.at(counts, (letters_y[valid], s_pred[valid]), 1)
            np.add.at(conf_sum, (letters_y[valid], s_pred[valid]), s_max_prob[valid])
            mean_conf = np.divide(
                conf_sum, counts, out=np.zeros_like(conf_sum), where=counts > 0
            )
            entry["letter_digit_counts"] = counts.tolist()
            entry["letter_digit_mean_conf"] = np.round(mean_conf, 6).tolist()

        strange_metrics[name] = entry

    return tau, mnist_metrics, strange_metrics
