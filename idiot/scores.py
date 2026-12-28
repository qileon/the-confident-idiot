"""Familiarity scores, validation thresholds, temperature scaling, and AUROC."""
import math
from typing import Sequence, Tuple

import numpy as np
import torch


def _to_np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def softmax_probs(logits) -> np.ndarray:
    z = _to_np(logits).astype(np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def softmax_score(logits) -> np.ndarray:
    return np.max(softmax_probs(logits), axis=-1)


def energy_score(logits) -> np.ndarray:
    z = _to_np(logits).astype(np.float64)
    m = np.max(z, axis=-1)
    return m + np.log(np.sum(np.exp(z - m[:, None]), axis=-1))
