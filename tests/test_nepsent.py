import csv
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from nepsent import HEADS
from nepsent.benchmark import Classifier, fit, score
from nepsent.data import (CHECKSUMS, CSV, EMBEDDINGS, MISSING_ROW, checksum,
                          feature_indices, source_file, split_indices)


class DataTests(unittest.TestCase):
    def test_row_alignment_after_missing_neutral(self):
        ids = np.array([0, MISSING_ROW - 1, MISSING_ROW + 1, 102140])
        np.testing.assert_array_equal(feature_indices(ids, 102141), ids)
        np.testing.assert_array_equal(feature_indices(ids, 102140), [0, 46581, 46582, 102139])
        with self.assertRaises(ValueError):
            feature_indices(np.array([MISSING_ROW]), 102140)

    def test_grouped_split_keeps_duplicates_together(self):
        texts = np.repeat(np.arange(200), 2)
        labels = np.tile([0, 1], 200)
        parts = split_indices(texts, labels, "grouped", 42)
        same = split_indices(texts, labels, "grouped", 42)
        np.testing.assert_array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(400))
        seen = set()
        for name, ids in parts.items():
            np.testing.assert_array_equal(ids, same[name])
            self.assertFalse(seen.intersection(texts[ids]))
            seen.update(texts[ids])

    def test_row_split_is_stratified(self):
        parts = split_indices(np.arange(100), np.tile([0, 1], 50), "row", 42)
        self.assertEqual([len(ids) for ids in parts.values()], [72, 8, 20])
        for ids in parts.values():
            self.assertEqual((ids % 2).sum(), len(ids) // 2)

    def test_integrity_and_offline_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with self.assertRaises(FileNotFoundError):
                source_file(folder, CSV, offline=True)
            path = folder / CSV
            path.write_bytes(b"fixture")
            with patch.dict(CHECKSUMS, {CSV: checksum(path)}):
                self.assertEqual(source_file(folder, CSV, offline=True), path)
                path.write_bytes(b"tampered")
                with self.assertRaises(ValueError):
                    source_file(folder, CSV, offline=False)
                self.assertEqual(path.read_bytes(), b"tampered")


class ModelTests(unittest.TestCase):
    def test_label_order(self):
        scores = score([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual(scores["accuracy_pct"], 75.0)
        self.assertAlmostEqual(scores["precision_pos"], 2 / 3)
        self.assertEqual(scores["recall_neg"], 0.5)
        self.assertEqual((scores["fp"], scores["fn"]), (1, 0))

    def test_all_heads_save_and_reload(self):
        torch.manual_seed(42)
        x = torch.randn(40, 16)
        y = torch.tensor([0.0, 1.0] * 20)
        parts = dict(train=torch.arange(24), validation=torch.arange(24, 32), test=torch.arange(32, 40))
        args = SimpleNamespace(seed=42, lr=0.001, epochs=2, batch_size=8)
        with tempfile.TemporaryDirectory() as temp:
            for name in HEADS:
                with self.subTest(head=name):
                    path = Path(temp) / f"{name}.pt"
                    result = fit(x, y, parts, name, path, args)
                    history = json.loads(path.with_suffix(".json").read_text())
                    best = min(history, key=lambda row: row["validation_loss"])
                    self.assertEqual(result["best_epoch"], best["epoch"])
                    model = Classifier(16, name)
                    model.load_state_dict(torch.load(path, weights_only=True))
                    model.eval()
                    predictions = (model(x[32:]) >= 0).int().tolist()
                    self.assertEqual(score(y[32:].tolist(), predictions)["accuracy_pct"], result["accuracy_pct"])

    def test_result_tables(self):
        root = Path(__file__).resolve().parents[1] / "results"
        for name in ("paper-table-2.csv", "grouped-seed42.csv"):
            with (root / name).open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertCountEqual([(r["embedding"], r["head"]) for r in rows], product(EMBEDDINGS, HEADS))
            for row in rows:
                if "tn" in row:
                    tn, fp, fn, tp = [int(row[key]) for key in ("tn", "fp", "fn", "tp")]
                    self.assertEqual(tn + fp + fn + tp, 13612)
                    self.assertAlmostEqual(100 * (tp + tn) / 13612, float(row["accuracy_pct"]))
