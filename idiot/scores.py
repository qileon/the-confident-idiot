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


def fit_mahalanobis(
    features,
    labels,
    num_classes: int = 10,
    ridge: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit class means and regularized shared precision matrix."""
    h = _to_np(features).astype(np.float64)
    y = _to_np(labels).astype(np.int64)
    n, dim = h.shape
    means = np.zeros((num_classes, dim), dtype=np.float64)
    for c in range(num_classes):
        mask = y == c
        if np.any(mask):
            means[c] = h[mask].mean(axis=0)
    diff = h - means[y]
    cov = (diff.T @ diff) / max(1, n)
    cov.flat[:: dim + 1] += ridge
    precision = np.linalg.inv(cov)
    return means, precision


def mahalanobis_score(
    features,
    means: np.ndarray,
    precision: np.ndarray,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Return minus the nearest-class Mahalanobis distance (higher is more familiar)."""
    h = _to_np(features).astype(np.float64)
    n = len(h)
    num_classes = len(means)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        hc = h[start : start + chunk_size]
        min_d2 = np.full(len(hc), np.inf, dtype=np.float64)
        for c in range(num_classes):
            d = hc - means[c]
            d2 = np.sum((d @ precision) * d, axis=1)
            min_d2 = np.minimum(min_d2, d2)
        out[start : start + chunk_size] = -np.sqrt(np.maximum(min_d2, 0.0))
    return out


def junk_score(logits) -> np.ndarray:
    probs = softmax_probs(logits)
    return 1.0 - probs[:, 10]


def threshold_from_val(val_scores, q: float = 0.05) -> float:
    """5th percentile of validation scores so ~95% of real digits are answered."""
    s = _to_np(val_scores).astype(np.float64).ravel()
    return float(np.quantile(s, q))


def auroc(pos_scores, neg_scores) -> float:
    """Exact AUROC using midranks to handle ties."""
    pos = _to_np(pos_scores).astype(np.float64).ravel()
    neg = _to_np(neg_scores).astype(np.float64).ravel()
    n_pos = len(pos)
    n_neg = len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    labels = np.concatenate(
        [np.ones(n_pos, dtype=bool), np.zeros(n_neg, dtype=bool)]
    )
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    n = len(scores)
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = sorted_scores[1:] != sorted_scores[:-1]
    starts = np.flatnonzero(diff[:-1])
    ends = np.flatnonzero(diff[1:]) + 1

    ranks = np.empty(n, dtype=np.float64)
    for s, e in zip(starts, ends):
        ranks[s:e] = 0.5 * (s + 1 + e)

    rank_sum = ranks[sorted_labels].sum()
    u = rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))
