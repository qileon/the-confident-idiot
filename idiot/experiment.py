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
