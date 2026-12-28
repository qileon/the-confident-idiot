"""CLI runner for all networks, methods, and seeds."""
import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

from idiot.data import load_data
from idiot.experiment import ALL_METHODS, run_experiment
from idiot.nets import DEFAULT_STEPS, NET_KINDS


def _parse_list(raw: List[str]) -> List[str]:
    items: List[str] = []
    for part in raw:
        for tok in part.split(","):
            tok = tok.strip()
            if tok:
                items.append(tok)
    return items


def _parse_seeds(raw: List[str]) -> List[int]:
    seeds: List[int] = []
    for tok in _parse_list(raw):
        if "-" in tok:
            a, b = tok.split("-", 1)
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(tok))
    return seeds


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run the confident idiot experiments.")
    parser.add_argument("--nets", nargs="+", default=list(NET_KINDS))
    parser.add_argument("--methods", nargs="+", default=list(ALL_METHODS))
    parser.add_argument("--seeds", nargs="+", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--results-dir", type=str, default=None)
    args = parser.parse_args(argv)

    nets = _parse_list(args.nets)
    methods = _parse_list(args.methods)
    if args.seeds is None:
        seeds = [0, 1] if args.smoke else list(range(10))
    else:
        seeds = _parse_seeds(args.seeds)

    steps = args.steps if args.steps is not None else (20 if args.smoke else DEFAULT_STEPS)
    n_strange = 100 if args.smoke else 5000
    if args.results_dir is not None:
        results_dir = Path(args.results_dir)
    else:
        results_dir = Path("results_smoke") if args.smoke else Path("results")

    bundle = load_data(n_strange=n_strange)

    for net_kind in nets:
        for method in methods:
            if method == "ensemble":
                groups = [seeds[i : i + 5] for i in range(0, len(seeds), 5)]
                for group in groups:
                    group_id = group[0] // 5
                    t0 = time.perf_counter()
                    out = run_experiment(
                        bundle=bundle,
                        net_kind=net_kind,
                        method=method,
                        seed=group_id,
                        results_dir=results_dir,
                        steps=steps,
                        member_seeds=group,
                    )
                    dt = time.perf_counter() - t0
                    res = out["result"]
                    acc = res["mnist_test"]["accuracy"]
                    auroc_let = res["strange"]["letters"]["auroc"]
                    tag = "skip" if out["skipped"] else f"{dt:.1f}s"
                    print(
                        f"{net_kind} {method} s{group_id} acc={acc:.3f} auroc_let={auroc_let:.3f} {tag}",
                        flush=True,
                    )
            else:
                for seed in seeds:
                    t0 = time.perf_counter()
                    out = run_experiment(
                        bundle=bundle,
                        net_kind=net_kind,
                        method=method,
                        seed=seed,
                        results_dir=results_dir,
                        steps=steps,
                    )
                    dt = time.perf_counter() - t0
                    res = out["result"]
                    acc = res["mnist_test"]["accuracy"]
                    auroc_let = res["strange"]["letters"]["auroc"]
                    tag = "skip" if out["skipped"] else f"{dt:.1f}s"
                    print(
                        f"{net_kind} {method} s{seed} acc={acc:.3f} auroc_let={auroc_let:.3f} {tag}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
