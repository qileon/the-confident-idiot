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


def run_experiment(
    bundle: DatasetBundle,
    net_kind: str,
    method: str,
    seed: int,
    results_dir: Path,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    member_seeds: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run one (net, method, seed) experiment or skip if its JSON already exists."""
    if method not in ALL_METHODS:
        raise ValueError(f"Unknown method: {method}")

    results_dir = Path(results_dir)
    out_path = result_path(results_dir, net_kind, method, seed)
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        return {"skipped": True, "path": str(out_path), "result": existing}

    extra: Dict[str, Any] = {}
    y_test_np = bundle.y_test.detach().cpu().numpy()

    if method == "ensemble":
        members = (
            list(member_seeds)
            if member_seeds is not None
            else list(range(seed * 5, seed * 5 + 5))
        )
        extra["member_seeds"] = members
        val_sum = None
        test_sum = None
        strange_sum: Dict[str, Optional[np.ndarray]] = {k: None for k in STRANGE_NAMES}

        for m_seed in members:
            model = get_or_train_plain(
                bundle, net_kind, m_seed, results_dir, steps, batch_size, lr
            )
            vp = softmax_probs(predict_logits(model, bundle.x_val))
            tp = softmax_probs(predict_logits(model, bundle.x_test))
            val_sum = vp if val_sum is None else val_sum + vp
            test_sum = tp if test_sum is None else test_sum + tp
            for name in STRANGE_NAMES:
                sp = softmax_probs(predict_logits(model, bundle.strange[name]))
                strange_sum[name] = (
                    sp if strange_sum[name] is None else strange_sum[name] + sp
                )

        n_m = float(len(members))
        val_probs = val_sum / n_m
        test_probs = test_sum / n_m
        val_scores = np.max(val_probs, axis=-1)
        test_scores = np.max(test_probs, axis=-1)
        strange_outputs = {}
        for name in STRANGE_NAMES:
            sp = strange_sum[name] / n_m
            strange_outputs[name] = (np.max(sp, axis=-1), sp)

    elif method in JUNK_METHODS:
        junk_kind = method[len("junk_") :]
        junk_x = make_junk_train(bundle, junk_kind, seed=seed)
        junk_y = torch.full((len(junk_x),), 10, dtype=torch.long, device=bundle.device)
        x_tr = torch.cat([bundle.x_train, junk_x], dim=0)
        y_tr = torch.cat([bundle.y_train, junk_y], dim=0)

        model = make_net(net_kind, num_classes=11, seed=seed, device=bundle.device)
        train_net(
            model, x_tr, y_tr, steps=steps, batch_size=batch_size, lr=lr, seed=seed
        )
        if net_kind == "cnn" and method == "junk_all" and seed == 0:
            save_weights_npz(model, junk_weights_path(results_dir, net_kind, method, seed))

        val_probs = softmax_probs(predict_logits(model, bundle.x_val))
        test_probs = softmax_probs(predict_logits(model, bundle.x_test))
        val_scores = 1.0 - val_probs[:, 10]
        test_scores = 1.0 - test_probs[:, 10]
        strange_outputs = {}
        for name in STRANGE_NAMES:
            sp = softmax_probs(predict_logits(model, bundle.strange[name]))
            strange_outputs[name] = (1.0 - sp[:, 10], sp)

    elif method == "distance":
        model = get_or_train_plain(
            bundle, net_kind, seed, results_dir, steps, batch_size, lr
        )
        _, train_feats = predict_logits_and_features(model, bundle.x_train)
        means, precision = fit_mahalanobis(train_feats, bundle.y_train)

        _, val_feats = predict_logits_and_features(model, bundle.x_val)
        test_logits, test_feats = predict_logits_and_features(model, bundle.x_test)
        val_scores = mahalanobis_score(val_feats, means, precision)
        test_scores = mahalanobis_score(test_feats, means, precision)
        test_probs = softmax_probs(test_logits)

        strange_outputs = {}
        for name in STRANGE_NAMES:
            s_logits, s_feats = predict_logits_and_features(model, bundle.strange[name])
            strange_outputs[name] = (
                mahalanobis_score(s_feats, means, precision),
                softmax_probs(s_logits),
            )

    else:
        model = get_or_train_plain(
            bundle, net_kind, seed, results_dir, steps, batch_size, lr
        )
        val_logits = predict_logits(model, bundle.x_val)
        test_logits = predict_logits(model, bundle.x_test)

        if method == "temperature":
            temp = fit_temperature(val_logits, bundle.y_val)
            extra["temperature"] = float(temp)
            val_scores = temperature_score(val_logits, temp)
            test_probs = softmax_probs(test_logits / temp)
            test_scores = np.max(test_probs, axis=-1)
            strange_outputs = {}
            for name in STRANGE_NAMES:
                s_logits = predict_logits(model, bundle.strange[name])
                s_probs = softmax_probs(s_logits / temp)
                strange_outputs[name] = (np.max(s_probs, axis=-1), s_probs)
        elif method == "softmax":
            val_scores = softmax_score(val_logits)
            test_probs = softmax_probs(test_logits)
            test_scores = np.max(test_probs, axis=-1)
            strange_outputs = {}
            for name in STRANGE_NAMES:
                s_probs = softmax_probs(predict_logits(model, bundle.strange[name]))
                strange_outputs[name] = (np.max(s_probs, axis=-1), s_probs)
        elif method == "energy":
            val_scores = energy_score(val_logits)
            test_probs = softmax_probs(test_logits)
            test_scores = energy_score(test_logits)
            strange_outputs = {}
            for name in STRANGE_NAMES:
                s_logits = predict_logits(model, bundle.strange[name])
                strange_outputs[name] = (
                    energy_score(s_logits),
                    softmax_probs(s_logits),
                )

    tau, mnist_metrics, strange_metrics = _evaluate_outputs(
        val_scores=val_scores,
        test_scores=test_scores,
        test_probs=test_probs,
        y_test=y_test_np,
        strange_outputs=strange_outputs,
        letters_y=bundle.letters_y,
    )

    payload: Dict[str, Any] = {
        "net": net_kind,
        "method": method,
        "seed": int(seed),
        "steps": int(steps),
        "threshold": float(tau),
        **extra,
        "mnist_test": mnist_metrics,
        "strange": strange_metrics,
    }
    atomic_write_json(out_path, payload)
    return {"skipped": False, "path": str(out_path), "result": payload}
