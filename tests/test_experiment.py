"""End-to-end tests for experiment execution, validation-only threshold, and resume."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from idiot.data import STRANGE_NAMES, load_data
from idiot.experiment import junk_weights_path, plain_weights_path, run_experiment


def _write_synthetic_datasets(folder: Path) -> None:
    rng = np.random.default_rng(1234)
    for name, n_classes, n_tr, n_te in (
        ("mnist", 10, 120, 30),
        ("fashion", 10, 60, 30),
        ("letters", 26, 80, 52),
    ):
        x_tr = rng.integers(0, 256, size=(n_tr, 28, 28), dtype=np.uint8)
        y_tr = np.arange(n_tr, dtype=np.int64) % n_classes
        x_te = rng.integers(0, 256, size=(n_te, 28, 28), dtype=np.uint8)
        y_te = np.arange(n_te, dtype=np.int64) % n_classes
        np.savez(
            folder / f"{name}.npz",
            x_train=x_tr,
            y_train=y_tr,
            x_test=x_te,
            y_test=y_te,
        )


class TestExperiment(unittest.TestCase):
    def test_end_to_end_methods_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            data_root.mkdir()
            _write_synthetic_datasets(data_root)
            res_dir = root / "results"

            bundle = load_data(device=torch.device("cpu"), folder=data_root, n_strange=30)

            for method in ("softmax", "temperature", "energy", "distance", "junk_all"):
                out = run_experiment(
                    bundle, "cnn", method, seed=0, results_dir=res_dir, steps=3, batch_size=32
                )
                self.assertFalse(out["skipped"])
                res = out["result"]
                self.assertIn("threshold", res)
                self.assertIn("mnist_test", res)
                for key in (
                    "accuracy",
                    "share_answered",
                    "accuracy_answered",
                    "mean_conf_wrong",
                    "mean_max_prob",
                    "share_above_09",
                    "share_above_099",
                ):
                    self.assertIn(key, res["mnist_test"])

                self.assertEqual(set(res["strange"].keys()), set(STRANGE_NAMES))
                for sname in STRANGE_NAMES:
                    entry = res["strange"][sname]
                    self.assertEqual(len(entry["digit_counts"]), 10)
                    self.assertGreaterEqual(entry["refused_share"], 0.0)
                    self.assertLessEqual(entry["refused_share"], 1.0)
                    self.assertGreaterEqual(entry["auroc"], 0.0)
                    self.assertLessEqual(entry["auroc"], 1.0)

                let = res["strange"]["letters"]
                self.assertEqual(len(let["letter_digit_counts"]), 26)
                self.assertEqual(len(let["letter_digit_counts"][0]), 10)
                self.assertEqual(len(let["letter_digit_mean_conf"]), 26)
                self.assertEqual(len(let["letter_digit_mean_conf"][0]), 10)

            ens = run_experiment(
                bundle,
                "cnn",
                "ensemble",
                seed=0,
                results_dir=res_dir,
                steps=3,
                batch_size=32,
                member_seeds=[0, 1],
            )
            self.assertFalse(ens["skipped"])
            self.assertEqual(ens["result"]["member_seeds"], [0, 1])

            mlp_out = run_experiment(
                bundle, "mlp", "softmax", seed=0, results_dir=res_dir, steps=3, batch_size=32
            )
            self.assertFalse(mlp_out["skipped"])

            self.assertTrue(plain_weights_path(res_dir, "cnn", 0).exists())
            self.assertTrue(junk_weights_path(res_dir, "cnn", "junk_all", 0).exists())

    def test_threshold_taken_from_validation_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            data_root.mkdir()
            _write_synthetic_datasets(data_root)

            bundle = load_data(device=torch.device("cpu"), folder=data_root, n_strange=20)
            out1 = run_experiment(
                bundle, "mlp", "softmax", seed=0, results_dir=root / "r1", steps=3, batch_size=32
            )

            # Mutate all strange inputs drastically; threshold must not change.
            for name in STRANGE_NAMES:
                bundle.strange[name] = torch.zeros_like(bundle.strange[name])

            out2 = run_experiment(
                bundle, "mlp", "softmax", seed=0, results_dir=root / "r2", steps=3, batch_size=32
            )
            self.assertAlmostEqual(
                out1["result"]["threshold"], out2["result"]["threshold"], places=12
            )

    def test_resuming_skips_finished_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "data"
            data_root.mkdir()
            _write_synthetic_datasets(data_root)
            res_dir = root / "results"

            bundle = load_data(device=torch.device("cpu"), folder=data_root, n_strange=20)
            first = run_experiment(
                bundle, "cnn", "softmax", seed=0, results_dir=res_dir, steps=3, batch_size=32
            )
            self.assertFalse(first["skipped"])

            with mock.patch("idiot.experiment.train_net", side_effect=AssertionError("retrained")):
                with mock.patch(
                    "idiot.experiment.predict_logits", side_effect=AssertionError("re-evaluated")
                ):
                    second = run_experiment(
                        bundle,
                        "cnn",
                        "softmax",
                        seed=0,
                        results_dir=res_dir,
                        steps=3,
                        batch_size=32,
                    )
            self.assertTrue(second["skipped"])
            self.assertEqual(second["result"], first["result"])


if __name__ == "__main__":
    unittest.main()
