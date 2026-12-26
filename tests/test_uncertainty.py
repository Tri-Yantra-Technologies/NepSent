import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nepsent.data import checksum, text_groups
from nepsent.uncertainty import (accuracy_delta, aligned_predictions, disagreement, holm,
                                  interval, joint_counts, macro_f1_delta)


class Pairing(unittest.TestCase):
    def align(self, rows, labels, p, split="test"):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "bge_m3-mlp.npz"
            np.savez(path, row_id=rows, label=labels, probability=p, seed=42, split=split,
                     samples_sha256="fixture", embedding="bge_m3", head="mlp")
            summary = {"data": {"samples_sha256": "fixture"}, "split": "test", "seed": 42,
                       "predictions_sha256": {"bge_m3-mlp": checksum(path)}}
            return aligned_predictions(folder, "bge_m3-mlp", summary, np.array([3, 8]), np.array([1, 0]))

    def test_join_by_id_in_either_order(self):
        np.testing.assert_array_equal(self.align([3, 8], [1, 0], [0.5, 0.1]),
                                      self.align([8, 3], [0, 1], [0.1, 0.5]))

    def test_reject_unmatched_pairs(self):
        for args in [([3], [1], [0.5]), ([3, 3], [1, 0], [0.5, 0.4]),
                     ([3, 8], [1, 1], [0.5, 0.4]), ([3, 8], [1, 0], [0.5, np.nan]),
                     ([3, 8], [1, 0], [0.5, 0.4], "validation")]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.align(*args)


class Bootstrap(unittest.TestCase):
    def test_identical_predictions_give_zero_interval(self):
        y, p = np.array([0, 0, 1]), np.array([1, 0, 0])
        counts = joint_counts(y, p, p, 250, 42)
        self.assertEqual(interval(accuracy_delta(counts)), {"estimate": 0, "low": 0, "high": 0})

    def test_gain_in_percentage_points_and_reproducible_draws(self):
        y, p = np.array([0, 0, 1, 1]), np.array([0, 0, 1, 0])
        counts = joint_counts(y, p, y, 250, 42)
        np.testing.assert_array_equal(counts, joint_counts(y, p, y, 250, 42))
        self.assertEqual(accuracy_delta(counts)[0], 25)
        self.assertTrue((counts.sum(axis=1) == 4).all())

    def test_cluster_draws_keep_conflicting_copies_together(self):
        y = np.array([0, 1, 0])
        groups = np.array([12, 12, 19])
        counts = joint_counts(y, y, np.array([1, 0, 0]), 250, 42, groups)
        self.assertEqual(set(counts.sum(axis=1)), {2, 3, 4})
        np.testing.assert_array_equal(counts[:, 1], counts[:, 6])

    def test_group_ids_are_stable_under_reordering(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "samples.csv"
            path.write_text("text\nb\na\na\n")
            groups = text_groups(path.parent)
            path.write_text("text\na\nb\na\n")
            np.testing.assert_array_equal(text_groups(path.parent), groups[[1, 0, 2]])
            self.assertEqual(groups[1], groups[2])
            self.assertNotEqual(groups[0], groups[1])

    def test_macro_f1_counts_an_absent_class_as_zero(self):
        # Perfect predictions versus all negative, followed by a resample with only positives.
        counts = np.zeros((2, 8), dtype=int)
        counts[0, [0, 5]] = [2, 2]
        counts[1, 5] = 4
        np.testing.assert_allclose(macro_f1_delta(counts), [1 - 1 / 3, 0.5])


class PairedTests(unittest.TestCase):
    def test_exact_two_sided_and_all_agree(self):
        y = np.zeros(10, int)
        base = np.array([1] * 9 + [0])
        self.assertEqual(disagreement(y, base, 1 - base),
                         {"gains": 9, "losses": 1, "p": 22 / 1024})
        self.assertEqual(disagreement(y, base, base)["p"], 1.0)

    def test_holm_ties_monotonicity_and_original_order(self):
        np.testing.assert_allclose(holm([0.2, 0.01, 0.01, 0.02, 1]), [0.4, 0.05, 0.05, 0.06, 1])
