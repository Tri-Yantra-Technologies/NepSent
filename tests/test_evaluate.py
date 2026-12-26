import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from nepsent.benchmark import Classifier
from nepsent.data import CHECKSUMS, EMBEDDINGS, checksum
from nepsent.evaluate import evaluate, read_run, restore, verify_score


class Checkpoints(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / "bge_m3-mlp.pt"
        self.model = Classifier(1024, "mlp").eval()
        torch.save(self.model.state_dict(), self.path)
        self.meta = {"data": {"samples_sha256": "fixture"}, "seed": 42, "heads": ["mlp"],
                     "embeddings": {"bge_m3": CHECKSUMS[EMBEDDINGS["bge_m3"][0]]},
                     "weights_sha256": {"bge_m3-mlp": checksum(self.path)}}
        (self.folder / "run.json").write_text(json.dumps(self.meta))
        (self.folder / "results.csv").write_text("embedding,head\nbge_m3,mlp\n")

    def test_reload_on_cpu(self):
        meta, rows = read_run(self.folder, self.meta["data"])
        model = restore(self.folder, meta, *next(iter(rows)))
        x = torch.randn(2, 1024)
        torch.testing.assert_close(model(x), self.model(x))

    def test_reject_another_split_or_same_shape_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "manifests differ"):
            read_run(self.folder, {"samples_sha256": "different"})
        torch.save(Classifier(1024, "mlp").state_dict(), self.path)
        with self.assertRaisesRegex(ValueError, "checksum"):
            restore(self.folder, self.meta, "bge_m3", "mlp")

    def test_legacy_width_mismatch(self):
        del self.meta["weights_sha256"]
        torch.save(Classifier(768, "mlp").state_dict(), self.path)
        with self.assertRaisesRegex(RuntimeError, "size mismatch"):
            restore(self.folder, self.meta, "bge_m3", "mlp")

    def test_validation_uses_only_validation_rows(self):
        ids = np.array([42, 44, 48, 53])
        parts = {"validation": np.array([1, 3]), "test": np.array([0, 2])}
        prepared = (ids, np.array([0, 0, 1, 1]), parts, self.meta["data"])
        out = self.folder / "evaluation"
        with patch("nepsent.evaluate.read_prepared", return_value=prepared), \
                patch("nepsent.evaluate.features", return_value=np.zeros((2, 1024), np.float32)) as load:
            evaluate(self.folder, None, None, "validation", out, True)
            np.testing.assert_array_equal(load.call_args.args[2], [44, 53])
            with self.assertRaises(FileExistsError):
                evaluate(self.folder, None, None, "validation", out, True)
        with np.load(out / "bge_m3-mlp.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["row_id"], [44, 53])
            np.testing.assert_array_equal(saved["label"], [0, 1])
            self.assertTrue(np.isfinite(saved["probability"]).all())
            self.assertNotIn("text", saved)
            self.assertEqual(saved["split"], "validation")

    def test_test_metrics_must_match(self):
        verify_score({"macro_f1": 2 / 3}, {"macro_f1": "0.666667"})
        with self.assertRaisesRegex(ValueError, "fp"):
            verify_score({"fp": 5}, {"fp": "6"})
