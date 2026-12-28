"""Tests for scoring functions, temperature scaling, thresholds, and AUROC."""
import unittest

import numpy as np

from idiot.scores import (
    auroc,
    energy_score,
    ensemble_score,
    fit_mahalanobis,
    fit_temperature,
    junk_score,
    mahalanobis_score,
    softmax_probs,
    softmax_score,
    temperature_score,
    threshold_from_val,
)


def _nll(logits: np.ndarray, labels: np.ndarray) -> float:
    probs = softmax_probs(logits)
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-15, 1.0)
    return float(-np.mean(np.log(p)))


class TestScores(unittest.TestCase):
    def test_auroc_handmade_and_ties(self):
        self.assertAlmostEqual(auroc([0.8, 0.9, 1.0], [0.1, 0.2, 0.3]), 1.0)
        self.assertAlmostEqual(auroc([0.1, 0.2], [0.8, 0.9]), 0.0)
        self.assertAlmostEqual(auroc([0.5, 0.5, 0.5], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(auroc([0.5, 0.9], [0.1, 0.5]), 0.875)
        self.assertAlmostEqual(auroc([0.2, 0.5, 0.8], [0.5]), 0.5)

    def test_auroc_matches_pairwise_with_ties(self):
        rng = np.random.default_rng(123)
        pos = rng.integers(0, 5, size=30).astype(np.float64)
        neg = rng.integers(0, 5, size=25).astype(np.float64)
        greater = (pos[:, None] > neg[None, :]).sum()
        tied = (pos[:, None] == neg[None, :]).sum()
        expected = (greater + 0.5 * tied) / (len(pos) * len(neg))
        self.assertAlmostEqual(auroc(pos, neg), expected, places=12)

    def test_threshold_from_val_only(self):
        val = np.linspace(0.0, 1.0, 101)
        tau = threshold_from_val(val, q=0.05)
        self.assertAlmostEqual(tau, 0.05, places=12)
        answered = np.mean(val >= tau)
        self.assertGreaterEqual(answered, 0.94)
        self.assertLessEqual(answered, 0.97)

    def test_temperature_does_not_change_chosen_digit(self):
        rng = np.random.default_rng(7)
        val_logits = rng.normal(0.0, 5.0, size=(200, 10))
        val_labels = np.argmax(val_logits, axis=1)
        # Flip 20% of labels so optimal temperature > 1
        flip = rng.choice(200, size=40, replace=False)
        val_labels[flip] = (val_labels[flip] + 1) % 10

        temp = fit_temperature(val_logits, val_labels)
        self.assertGreater(temp, 0.0)
        self.assertLessEqual(_nll(val_logits / temp, val_labels), _nll(val_logits, val_labels) + 1e-9)

        test_logits = rng.normal(0.0, 3.0, size=(150, 10))
        pred_before = np.argmax(test_logits, axis=1)
        pred_after = np.argmax(test_logits / temp, axis=1)
        np.testing.assert_array_equal(pred_before, pred_after)

        scores = temperature_score(test_logits, temp)
        self.assertEqual(scores.shape, (150,))
        self.assertTrue(np.all((scores >= 0.0) & (scores <= 1.0)))

    def test_mahalanobis_distance_score(self):
        rng = np.random.default_rng(11)
        feats = []
        labels = []
        for c in range(10):
            center = np.zeros(12, dtype=np.float64)
            center[c] = 5.0
            feats.append(center + rng.normal(0.0, 0.2, size=(20, 12)))
            labels.append(np.full(20, c, dtype=np.int64))
        h_tr = np.concatenate(feats, axis=0)
        y_tr = np.concatenate(labels, axis=0)
        means, prec = fit_mahalanobis(h_tr, y_tr, num_classes=10, ridge=1e-3)

        near = means[:3] + 0.05
        far = np.full((3, 12), 20.0)
        s_near = mahalanobis_score(near, means, prec)
        s_far = mahalanobis_score(far, means, prec)
        self.assertTrue(np.all(s_near > s_far))

    def test_softmax_energy_ensemble_junk_scores(self):
        logits = np.array([[5.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        s_sm = softmax_score(logits)
        s_en = energy_score(logits)
        self.assertGreater(s_sm[0], s_sm[1])
        self.assertGreater(s_en[0], s_en[1])

        s_ens = ensemble_score([logits, logits * 0.8])
        self.assertGreater(s_ens[0], s_ens[1])

        j_logits = np.zeros((2, 11), dtype=np.float64)
        j_logits[0, 0] = 6.0
        j_logits[1, 10] = 6.0
        s_junk = junk_score(j_logits)
        self.assertGreater(s_junk[0], 0.9)
        self.assertLess(s_junk[1], 0.1)


if __name__ == "__main__":
    unittest.main()
