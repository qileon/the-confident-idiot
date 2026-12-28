"""Tests for scribbles, pixel shuffling, data loading, and junk train/test separation."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from idiot.data import (
    JUNK_KINDS,
    STRANGE_NAMES,
    data_dir,
    load_data,
    make_junk_train,
    shuffle_pixels,
)
from idiot.scribbles import make_scribbles


def _make_disjoint_npz(folder: Path) -> None:
    """Create synthetic datasets where train pixels are in [1, 100] and test in [150, 250]."""
    rng = np.random.default_rng(99)
    for name, n_classes in (("mnist", 10), ("fashion", 10), ("letters", 26)):
        x_tr = rng.integers(1, 101, size=(120, 28, 28), dtype=np.uint8)
        y_tr = np.arange(120, dtype=np.int64) % n_classes
        x_te = rng.integers(150, 251, size=(40, 28, 28), dtype=np.uint8)
        y_te = np.arange(40, dtype=np.int64) % n_classes
        np.savez(
            folder / f"{name}.npz",
            x_train=x_tr,
            y_train=y_tr,
            x_test=x_te,
            y_test=y_te,
        )


class TestData(unittest.TestCase):
    def test_scribbles_deterministic_and_not_empty(self):
        a = make_scribbles(32, seed=42)
        b = make_scribbles(32, seed=42)
        c = make_scribbles(32, seed=43)
        self.assertEqual(a.shape, (32, 28, 28))
        self.assertEqual(a.dtype, np.uint8)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        sums = a.astype(np.int64).sum(axis=(1, 2))
        self.assertTrue(np.all(sums > 0))

    def test_shuffled_keeps_pixel_sums(self):
        rng = np.random.default_rng(5)
        imgs = rng.integers(0, 256, size=(25, 28, 28), dtype=np.uint8)
        shuf = shuffle_pixels(imgs, seed=17)
        self.assertEqual(shuf.shape, imgs.shape)
        self.assertEqual(shuf.dtype, np.uint8)
        np.testing.assert_array_equal(
            shuf.astype(np.int64).sum(axis=(1, 2)),
            imgs.astype(np.int64).sum(axis=(1, 2)),
        )
        np.testing.assert_array_equal(
            np.sort(shuf.reshape(25, -1), axis=1),
            np.sort(imgs.reshape(25, -1), axis=1),
        )
        self.assertFalse(np.array_equal(shuf, imgs))

    def test_junk_training_images_never_in_test_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_disjoint_npz(root)
            bundle = load_data(device=torch.device("cpu"), folder=root, n_strange=24)

            self.assertEqual(set(bundle.strange.keys()), set(STRANGE_NAMES))
            self.assertTrue(torch.all(bundle.strange["blank"] == 0))
            self.assertTrue(torch.all(bundle.strange["white"] == 255))
            self.assertEqual(tuple(bundle.strange["blank"].shape), (1, 28, 28))
            self.assertEqual(tuple(bundle.strange["white"].shape), (1, 28, 28))

            test_bytes = set()
            for name in ("mnist", "fashion", "letters"):
                with np.load(root / f"{name}.npz") as z:
                    for img in z["x_test"]:
                        test_bytes.add(img.tobytes())
            for sname in ("letters", "clothes", "scribbles", "uniform"):
                for img in bundle.strange[sname].cpu().numpy():
                    test_bytes.add(img.tobytes())

            for kind in JUNK_KINDS:
                junk = make_junk_train(bundle, kind=kind, seed=0, n_junk=16)
                self.assertEqual(junk.dtype, torch.uint8)
                self.assertEqual(tuple(junk.shape), (16, 28, 28))
                for img in junk.cpu().numpy():
                    self.assertNotIn(img.tobytes(), test_bytes, msg=f"leak in {kind}")

    def test_env_var_overrides_data_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"IDIOT_DATA": tmp}):
                self.assertEqual(data_dir(), Path(tmp))


if __name__ == "__main__":
    unittest.main()
