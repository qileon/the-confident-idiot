"""Export quantized CNN weights and test examples for the static browser demo."""
import base64
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from idiot.data import (
    STRANGE_TEST_SEED,
    _load_npz,
    _sample_indices,
    data_dir,
    load_data,
)
from idiot.nets import CNN, load_weights_npz, predict_logits
from idiot.scores import softmax_probs

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"

PLAIN_WEIGHTS = RESULTS_DIR / "weights" / "cnn_plain_s0.npz"
JUNK_WEIGHTS = RESULTS_DIR / "weights" / "cnn_junk_all_s0.npz"
JUNK_JSON = RESULTS_DIR / "cnn_junk_all_s0.json"
FAIR_WEIGHTS = RESULTS_DIR / "weights" / "cnn_fair_all_s0.npz"
FAIR_JSON = RESULTS_DIR / "style" / "cnn_fair_all_s0.json"

WAIT_TIMEOUT_S = 20 * 60
WAIT_POLL_S = 5

FASHION_NAMES = (
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Boot",
)


def wait_for_files(paths: List[Path], timeout_s: int = WAIT_TIMEOUT_S) -> None:
    deadline = time.monotonic() + timeout_s
    warned = False
    while True:
        missing = [p for p in paths if not p.exists()]
        if not missing:
            return
        if time.monotonic() >= deadline:
            names = ", ".join(str(p) for p in missing)
            raise TimeoutError(f"Timed out waiting for: {names}")
        if not warned:
            names = ", ".join(p.name for p in missing)
            print(f"Waiting for {names} (up to {timeout_s // 60} min)...", flush=True)
            warned = True
        time.sleep(WAIT_POLL_S)


def encode_b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def quantize_weight_rowwise(arr: np.ndarray) -> Dict[str, Any]:
    w = np.asarray(arr, dtype=np.float32)
    shape = list(w.shape)
    rows = w.reshape(shape[0], -1)
    max_abs = np.max(np.abs(rows), axis=1)
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype("<f4")
    q = np.clip(np.rint(rows / scales[:, None]), -127, 127).astype(np.int8)
    return {
        "shape": shape,
        "dtype": "int8_row",
        "q": encode_b64(q.tobytes()),
        "scales": encode_b64(scales.tobytes()),
    }


def encode_bias_f32(arr: np.ndarray) -> Dict[str, Any]:
    b = np.asarray(arr, dtype="<f4")
    return {
        "shape": list(b.shape),
        "dtype": "float32",
        "data": encode_b64(b.tobytes()),
    }


def export_model_dict(npz_path: Path) -> Dict[str, Any]:
    tensors: Dict[str, Any] = {}
    with np.load(npz_path) as z:
        for key in z.files:
            arr = z[key]
            if arr.ndim >= 2:
                tensors[key] = quantize_weight_rowwise(arr)
            else:
                tensors[key] = encode_bias_f32(arr)
    return tensors


def write_js_global(path: Path, global_name: str, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, separators=(",", ":"))
    content = (
        "(function (root) {\n"
        f"  var data = {body};\n"
        f"  root.{global_name} = data;\n"
        "  if (typeof module !== \"undefined\" && module.exports) {\n"
        "    module.exports = data;\n"
        "  }\n"
        "})(typeof globalThis !== \"undefined\" ? globalThis : window);\n"
    )
    path.write_text(content, encoding="utf-8")
