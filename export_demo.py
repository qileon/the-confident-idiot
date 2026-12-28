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


def pick_examples(
    plain_model: torch.nn.Module,
    junk_model: torch.nn.Module,
    junk_threshold: float,
    fair_model: torch.nn.Module,
    fair_threshold: float,
) -> List[Dict[str, Any]]:
    cpu = torch.device("cpu")
    bundle = load_data(device=cpu)
    fashion = _load_npz(data_dir(), "fashion")
    other_digits = _load_npz(data_dir(), "other_digits")
    clo_idx = _sample_indices(
        len(fashion["x_test"]),
        len(bundle.strange["clothes"]),
        STRANGE_TEST_SEED + 1,
    )
    clothes_y = fashion["y_test"][clo_idx]

    selected: List[Tuple[str, str, str, np.ndarray]] = []

    # 3 MNIST digits: pick 3, 7, 4 with confident correct predictions
    mnist_x = bundle.x_test.numpy()
    mnist_y = bundle.y_test.numpy()
    for target_digit in (3, 7, 4):
        cand_idx = np.flatnonzero(mnist_y == target_digit)[:40]
        cands = bundle.x_test[cand_idx]
        p_plain = softmax_probs(predict_logits(plain_model, cands))
        p_junk = softmax_probs(predict_logits(junk_model, cands))
        p_fair = softmax_probs(predict_logits(fair_model, cands))
        chosen = cand_idx[0]
        for i, idx in enumerate(cand_idx):
            j_score = 1.0 - float(p_junk[i, 10])
            f_score = 1.0 - float(p_fair[i, 10])
            if (
                int(np.argmax(p_plain[i])) == target_digit
                and float(p_plain[i, target_digit]) > 0.98
                and j_score >= junk_threshold
                and f_score >= fair_threshold
                and int(np.argmax(p_fair[i, :10])) == target_digit
            ):
                chosen = idx
                break
        selected.append(
            (f"digit_{target_digit}", f"Digit {target_digit}", "digit", mnist_x[chosen])
        )

    # 2 EMNIST digits (3 and 7) from ../data/other_digits.npz test split:
    # pick clear examples that the junk network refuses (1 - p_junk < junk_threshold)
    # and the third (fair_all) network answers correctly (1 - p_junk >= fair_threshold
    # with the right digit prediction).
    other_x = other_digits["x_test"]
    other_y = other_digits["y_test"]
    for target_digit in (3, 7):
        cand_idx = np.flatnonzero(other_y == target_digit)[:200]
        cands = torch.from_numpy(other_x[cand_idx].copy())
        p_plain = softmax_probs(predict_logits(plain_model, cands))
        p_junk = softmax_probs(predict_logits(junk_model, cands))
        p_fair = softmax_probs(predict_logits(fair_model, cands))
        best_idx = None
        best_conf = -1.0
        for i, idx in enumerate(cand_idx):
            j_score = 1.0 - float(p_junk[i, 10])
            f_score = 1.0 - float(p_fair[i, 10])
            if (
                j_score < junk_threshold
                and f_score >= fair_threshold
                and int(np.argmax(p_fair[i, :10])) == target_digit
                and int(np.argmax(p_plain[i])) == target_digit
            ):
                # Prefer a clearly written digit with high confidence on both plain and fair_all
                # and well away from the refusal boundary so int8 quantization keeps the same decision.
                if j_score < junk_threshold - 0.1 and f_score > fair_threshold + 0.002:
                    conf = min(float(p_fair[i, target_digit]), float(p_plain[i, target_digit]))
                    if conf > best_conf:
                        best_conf = conf
                        best_idx = idx
        if best_idx is None:
            for i, idx in enumerate(cand_idx):
                j_score = 1.0 - float(p_junk[i, 10])
                f_score = 1.0 - float(p_fair[i, 10])
                if (
                    j_score < junk_threshold
                    and f_score >= fair_threshold
                    and int(np.argmax(p_fair[i, :10])) == target_digit
                ):
                    best_idx = idx
                    break
        if best_idx is None:
            raise RuntimeError(f"Could not find Other {target_digit} matching selection rule")
        selected.append(
            (f"other_digit_{target_digit}", f"Other {target_digit}", "other_digit", other_x[best_idx])
        )

    # 4 EMNIST letters: A, B, S, Z (0, 1, 18, 25)
    let_x = bundle.strange["letters"].numpy()
    let_y = bundle.letters_y
    for code, ch in ((0, "A"), (1, "B"), (18, "S"), (25, "Z")):
        cand_idx = np.flatnonzero(let_y == code)[:40]
        cands = bundle.strange["letters"][cand_idx]
        p_plain = softmax_probs(predict_logits(plain_model, cands))
        p_junk = softmax_probs(predict_logits(junk_model, cands))
        p_fair = softmax_probs(predict_logits(fair_model, cands))
        chosen = cand_idx[0]
        for i, idx in enumerate(cand_idx):
            j_score = 1.0 - float(p_junk[i, 10])
            f_score = 1.0 - float(p_fair[i, 10])
            if float(np.max(p_plain[i])) > 0.90 and j_score < junk_threshold and f_score < fair_threshold:
                chosen = idx
                break
        selected.append(
            (f"letter_{ch.lower()}", f"Letter {ch}", "letter", let_x[chosen])
        )

    # 2 clothes: Boot (9), T-shirt (0)
    clo_x = bundle.strange["clothes"].numpy()
    for cls_id in (9, 0):
        name = FASHION_NAMES[cls_id]
        cand_idx = np.flatnonzero(clothes_y == cls_id)[:40]
        cands = bundle.strange["clothes"][cand_idx]
        p_plain = softmax_probs(predict_logits(plain_model, cands))
        p_junk = softmax_probs(predict_logits(junk_model, cands))
        p_fair = softmax_probs(predict_logits(fair_model, cands))
        chosen = cand_idx[0]
        for i, idx in enumerate(cand_idx):
            j_score = 1.0 - float(p_junk[i, 10])
            f_score = 1.0 - float(p_fair[i, 10])
            if float(np.max(p_plain[i])) > 0.90 and j_score < junk_threshold and f_score < fair_threshold:
                chosen = idx
                break
        selected.append(
            (f"clothes_{name.lower().replace('-', '')}", name, "clothes", clo_x[chosen])
        )

    # 1 scribble
    scr_x = bundle.strange["scribbles"].numpy()
    scr_cands = bundle.strange["scribbles"][:40]
    p_plain_s = softmax_probs(predict_logits(plain_model, scr_cands))
    p_junk_s = softmax_probs(predict_logits(junk_model, scr_cands))
    p_fair_s = softmax_probs(predict_logits(fair_model, scr_cands))
    scr_chosen = 0
    for i in range(len(scr_cands)):
        j_score = 1.0 - float(p_junk_s[i, 10])
        f_score = 1.0 - float(p_fair_s[i, 10])
        if float(np.max(p_plain_s[i])) > 0.90 and j_score < junk_threshold and f_score < fair_threshold:
            scr_chosen = i
            break
    selected.append(("scribble", "Scribble", "scribble", scr_x[scr_chosen]))

    # 1 uniform noise
    uni_x = bundle.strange["uniform"].numpy()
    selected.append(("uniform_noise", "Noise", "noise", uni_x[0]))

    # 1 blank
    blank_x = bundle.strange["blank"].numpy()
    selected.append(("blank", "Blank", "blank", blank_x[0]))

    # Run PyTorch inference on all selected examples together
    batch_np = np.stack([img for _, _, _, img in selected], axis=0).astype(np.uint8)
    batch_t = torch.from_numpy(batch_np)
    plain_probs = softmax_probs(predict_logits(plain_model, batch_t))
    junk_probs = softmax_probs(predict_logits(junk_model, batch_t))
    fair_probs = softmax_probs(predict_logits(fair_model, batch_t))

    examples: List[Dict[str, Any]] = []
    for i, (ex_id, label, category, img) in enumerate(selected):
        pp = [round(float(v), 6) for v in plain_probs[i]]
        jp = [round(float(v), 6) for v in junk_probs[i]]
        fp = [round(float(v), 6) for v in fair_probs[i]]
        j_score = float(1.0 - junk_probs[i, 10])
        f_score = float(1.0 - fair_probs[i, 10])
        examples.append(
            {
                "id": ex_id,
                "label": label,
                "category": category,
                "pixels": encode_b64(img.astype(np.uint8).tobytes()),
                "pytorch": {
                    "plain": pp,
                    "junk_all": jp,
                    "junk_score": round(j_score, 6),
                    "junk_refused": bool(j_score < junk_threshold),
                    "fair_all": fp,
                    "fair_score": round(f_score, 6),
                    "fair_refused": bool(f_score < fair_threshold),
                },
            }
        )
    return examples


def main() -> int:
    if not PLAIN_WEIGHTS.exists():
        print(f"Missing required weights: {PLAIN_WEIGHTS}", file=sys.stderr)
        return 1

    wait_for_files([JUNK_WEIGHTS, JUNK_JSON, FAIR_WEIGHTS, FAIR_JSON], timeout_s=WAIT_TIMEOUT_S)

    with open(JUNK_JSON, "r", encoding="utf-8") as f:
        junk_meta = json.load(f)
    junk_threshold = float(junk_meta["threshold"])

    with open(FAIR_JSON, "r", encoding="utf-8") as f:
        fair_meta = json.load(f)
    fair_threshold = float(fair_meta["threshold"])

    weights_payload = {
        "format": "cnn_int8_row_v1",
        "plain": {
            "numClasses": 10,
            "tensors": export_model_dict(PLAIN_WEIGHTS),
        },
        "junk_all": {
            "numClasses": 11,
            "threshold": junk_threshold,
            "scoreRule": "1 - p_junk",
            "junkIndex": 10,
            "tensors": export_model_dict(JUNK_WEIGHTS),
        },
        "fair_all": {
            "numClasses": 11,
            "threshold": fair_threshold,
            "scoreRule": "1 - p_junk",
            "junkIndex": 10,
            "tensors": export_model_dict(FAIR_WEIGHTS),
        },
    }
    weights_path = DOCS_DIR / "weights.js"
    write_js_global(weights_path, "DEMO_WEIGHTS", weights_payload)
    size_bytes = weights_path.stat().st_size
    print(f"Wrote {weights_path} ({size_bytes / 1024:.1f} KB)")
    if size_bytes >= 2 * 1024 * 1024:
        print("Warning: docs/weights.js exceeds 2 MB", file=sys.stderr)
        return 1

    cpu = torch.device("cpu")
    plain_model = load_weights_npz(CNN(num_classes=10), PLAIN_WEIGHTS, device=cpu)
    junk_model = load_weights_npz(CNN(num_classes=11), JUNK_WEIGHTS, device=cpu)
    fair_model = load_weights_npz(CNN(num_classes=11), FAIR_WEIGHTS, device=cpu)

    examples = pick_examples(plain_model, junk_model, junk_threshold, fair_model, fair_threshold)
    examples_payload = {
        "threshold": junk_threshold,
        "fairThreshold": fair_threshold,
        "scoreRule": "1 - p_junk",
        "junkIndex": 10,
        "examples": examples,
    }
    examples_path = DOCS_DIR / "examples.js"
    write_js_global(examples_path, "DEMO_EXAMPLES", examples_payload)
    print(f"Wrote {examples_path} ({examples_path.stat().st_size / 1024:.1f} KB, {len(examples)} examples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
