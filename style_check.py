"""Does a network that learned to refuse letters know what a letter is?

EMNIST letters were scanned and resized in another way than MNIST digits. A network
could refuse them because of that look. EMNIST also has digits with the same look,
so we show those: a network that knows digits from letters should answer them.

The `fair` networks get half of their digits from EMNIST, so the look says nothing.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from idiot.data import STRANGE_NAMES, data_dir, load_data, make_junk_train
from idiot.experiment import atomic_write_json
from idiot.nets import make_net, predict_logits, save_weights_npz, train_net
from idiot.scores import softmax_probs, softmax_score, threshold_from_val

BLURS = (0.4, 0.6, 0.8, 1.0)
KINDS = ("plain", "junk_letters", "junk_all", "fair_plain", "fair_letters", "fair_all")


def load_other_digits(device):
    with np.load(data_dir() / "other_digits.npz") as z:
        return {k: torch.from_numpy(np.ascontiguousarray(z[k])).to(device) for k in z.files}


def training_set(bundle, other, kind, seed):
    x, y = bundle.x_train, bundle.y_train
    if kind.startswith("fair"):
        half = len(x) // 2
        rng = np.random.default_rng(50000 + seed)
        a = torch.from_numpy(rng.permutation(len(x))[:half]).to(x.device)
        b = torch.from_numpy(rng.permutation(len(other["x_train"]))[:half]).to(x.device)
        x = torch.cat([x[a], other["x_train"][b]])
        y = torch.cat([y[a], other["y_train"][b].long()])
    junk_kind = kind.split("_")[1] if "_" in kind else "plain"
    if junk_kind == "plain":
        return x, y, 10
    junk = make_junk_train(bundle, junk_kind, seed=seed)
    return (torch.cat([x, junk]),
            torch.cat([y, torch.full((len(junk),), 10, device=x.device)]), 11)


def blur(images, sigma):
    """Soften images a little, to see if softness alone is enough for a refusal."""
    r = torch.arange(-3, 4, device=images.device, dtype=torch.float32)
    k = torch.exp(-r.square() / (2 * sigma ** 2))
    k = k / k.sum()
    x = images[:, None].float()
    x = F.conv2d(F.conv2d(x, k.view(1, 1, 1, 7), padding=(0, 3)), k.view(1, 1, 7, 1), padding=(3, 0))
    return x[:, 0].round().clamp(0, 255).byte()


def score(logits):
    probs = softmax_probs(logits)
    if probs.shape[1] == 11:
        return 1.0 - probs[:, 10], probs[:, :10].argmax(1)
    return softmax_score(logits), probs.argmax(1)


def run(bundle, other, net_kind, kind, seed, steps):
    x, y, classes = training_set(bundle, other, kind, seed)
    net = make_net(net_kind, num_classes=classes, seed=seed, device=bundle.device)
    train_net(net, x, y, steps=steps, seed=seed)
    # Same rule as everywhere: the threshold comes from MNIST validation digits.
    limit = threshold_from_val(score(predict_logits(net, bundle.x_val))[0])

    def junk_wins(images):
        # Without any threshold: is "none of these" the most likely answer?
        if classes == 10:
            return None
        return float((predict_logits(net, images).argmax(1) == 10).float().mean())

    def digits(images, labels):
        s, answer = score(predict_logits(net, images))
        ok, right = s >= limit, answer == labels.cpu().numpy()
        return dict(answered=float(ok.mean()), accuracy=float(right.mean()),
                    accuracy_answered=float(right[ok].mean()) if ok.any() else None)

    refused = {name: float((score(predict_logits(net, bundle.strange[name]))[0] < limit).mean())
               for name in STRANGE_NAMES}
    s = score(predict_logits(net, bundle.strange["letters"]))[0]
    per_letter = [float((s[bundle.letters_y == c] < limit).mean()) for c in range(26)]
    letters = bundle.strange["letters"]
    is_o = torch.from_numpy(bundle.letters_y == 14).to(letters.device)
    wins = dict(mnist=junk_wins(bundle.x_test), other_digits=junk_wins(other["x_test"]),
                letters=junk_wins(letters), letter_o=junk_wins(letters[is_o]))
    blurred = {str(b): digits(blur(bundle.x_test, b), bundle.y_test) for b in BLURS}
    out = dict(net=net_kind, kind=kind, seed=seed, steps=steps, threshold=limit,
               mnist=digits(bundle.x_test, bundle.y_test),
               other_digits=digits(other["x_test"], other["y_test"]),
               refused=refused, refused_per_letter=per_letter,
               junk_wins=wins, mnist_blurred=blurred)
    return net, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--nets", nargs="+", default=["cnn", "mlp"])
    args = p.parse_args()
    root = Path("results/style")
    bundle = load_data()
    other = load_other_digits(bundle.device)
    for net_kind in args.nets:
        for seed in range(args.seeds):
            for kind in KINDS:
                path = root / f"{net_kind}_{kind}_s{seed}.json"
                if path.exists():
                    continue
                start = time.perf_counter()
                net, out = run(bundle, other, net_kind, kind, seed, args.steps)
                if net_kind == "cnn" and kind == "fair_all" and seed == 0:
                    save_weights_npz(net, Path("results/weights/cnn_fair_all_s0.npz"))
                atomic_write_json(path, out)
                print(f"{net_kind} {kind} s{seed} other digits answered="
                      f"{out['other_digits']['answered']:.3f} letters refused="
                      f"{out['refused']['letters']:.3f} {time.perf_counter() - start:.1f}s",
                      flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
