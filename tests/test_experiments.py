import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nepsent.__main__ import main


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
