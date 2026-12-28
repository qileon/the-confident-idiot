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


def fit_temperature(val_logits, val_labels) -> float:
    """Fit positive temperature T minimizing validation NLL."""
    z = _to_np(val_logits).astype(np.float64)
    y = _to_np(val_labels).astype(np.int64)
    idx = np.arange(len(y))

    def nll(log_t: float) -> float:
        t = math.exp(log_t)
        s = z / t
        m = np.max(s, axis=1)
        lse = m + np.log(np.sum(np.exp(s - m[:, None]), axis=1))
        return float(np.mean(lse - s[idx, y]))

    lo, hi = -3.0, 4.0
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = nll(c), nll(d)
    for _ in range(60):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = nll(d)
    return math.exp(0.5 * (lo + hi))


def temperature_score(logits, temperature: float) -> np.ndarray:
    z = _to_np(logits).astype(np.float64)
    return softmax_score(z / float(temperature))


def ensemble_probs(logits_list: Sequence) -> np.ndarray:
    probs = [softmax_probs(l) for l in logits_list]
    return np.mean(probs, axis=0)


def ensemble_score(logits_list: Sequence) -> np.ndarray:
    return np.max(ensemble_probs(logits_list), axis=-1)
