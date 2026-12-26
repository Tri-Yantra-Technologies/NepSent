import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from nepsent.__main__ import main
from nepsent.experiments import overlaps, seed_summary, split_sensitivity


class TrainingSeeds(unittest.TestCase):
    def test_one_shared_split_and_distinct_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "runs"
            argv = ["nepsent", "run", "--out", str(out), "--seed", "42", "43", "44"]
            with patch("sys.argv", argv), patch("nepsent.data.read_prepared") as read, \
                    patch("nepsent.benchmark.run") as run:
                main()
                read.assert_called_once()
                jobs = [(c.args[0].seed, c.args[0].out, c.args[1]) for c in run.call_args_list]
                self.assertEqual(jobs, [(s, out / f"seed-{s}", read.return_value) for s in (42, 43, 44)])
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main()

    def test_duplicate_seeds_fail_before_training(self):
        with patch("sys.argv", ["nepsent", "run", "--seed", "42", "42"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main()


class SeedSummary(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.meta = json.loads((Path(__file__).resolve().parents[1] / "results/grouped-seed42.json").read_text())
        self.meta.update(heads=["mlp"], embeddings={"bge_m3": self.meta["embeddings"]["bge_m3"]})

    def job(self, seed, accuracy, **changes):
        path = self.root / str(seed)
        path.mkdir()
        (path / "run.json").write_text(json.dumps(dict(self.meta, seed=seed, **changes)))
        (path / "results.csv").write_text(f"embedding,head,accuracy_pct,macro_f1\nbge_m3,mlp,{accuracy},0.8\n")
        return path

    def test_sample_sd(self):
        result = seed_summary([self.job(42, 81), self.job(43, 80), self.job(44, 82)])
        values = result["summary"]["bge_m3-mlp"]["accuracy_pct"]
        self.assertEqual((result["n_seeds"], values["mean"], values["sample_sd"]), (3, 81, 1))

    def test_reject_incomparable_jobs(self):
        first = self.job(42, 81)
        split = dict(self.meta["data"], samples_sha256="another")
        for other in [first, self.job(43, 82, data=split), self.job(44, 75, max_epochs=1),
                      self.job(45, "nan")]:
            with self.subTest(other=other), self.assertRaises(ValueError):
                seed_summary([first, other])

    def test_shared_group_counts_and_unpaired_split_deltas(self):
        summary = seed_summary([self.job(42, 81), self.job(43, 80)])
        manifest = dict(self.meta["data"], split="row", samples_sha256="stratified")
        self.root = self.root / "row"
        self.root.mkdir()
        row_run = self.job(42, 83, data=manifest)
        groups = np.array([0, 0, 1, 2, 2, 3])
        grouped = {"train": [0, 1], "validation": [2, 5], "test": [3, 4]}
        row = {"train": [0, 2], "validation": [1, 3], "test": [4, 5]}
        self.assertEqual(overlaps(row, groups), {"train_validation": 1, "train_test": 0, "validation_test": 1})
        ids, labels = np.arange(6), np.arange(6) % 2
        splits = [(ids, labels, grouped, summary["data"]), (ids, labels, row, manifest)]
        with patch("nepsent.experiments.read_prepared", side_effect=splits), \
                patch("nepsent.experiments.text_groups", return_value=groups):
            result = split_sensitivity(summary, None, row_run, None)
        self.assertEqual(result["row_minus_grouped"]["bge_m3-mlp"]["accuracy_pct"], 2)
        self.assertFalse(any(result["shared_texts"]["grouped"].values()))
