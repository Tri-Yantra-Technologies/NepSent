import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from nepsent.benchmark import Classifier
from nepsent.data import CHECKSUMS, EMBEDDINGS, checksum
from nepsent.evaluate import read_run, restore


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
