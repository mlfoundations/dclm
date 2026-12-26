import argparse
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


class TestTokenizationSeed(unittest.TestCase):
    def test_seed_passed_to_open_lm(self):
        script = Path(__file__).resolve().parents[1] / "ray_processing" / "tokenize_shuffle.py"
        ray = Mock()
        imports = {"utils": Mock(), "training.dataset_reference": Mock(), "open_lm.datapreprocess.ray": ray}
        with patch.dict(sys.modules, imports):
            wrapper = runpy.run_path(str(script))

        parser, excluded = wrapper["add_tokenize_shuffle_args"](argparse.ArgumentParser())
        base = ["--input", "in", "--output", "out", "--readable_name", "test", "--overwrite"]
        # Stop at the OpenLM boundary before starting Ray or writing dataset references.
        ray.tokenize_shuffle.main.side_effect = SystemExit(0)
        for options, expected in [(["--seed", "0"], "0"), ([], "42"), (["--seed", "7"], "7")]:
            with self.subTest(options=options):
                ray.tokenize_shuffle.main.reset_mock()
                with self.assertRaises(SystemExit):
                    wrapper["main"](parser.parse_args(base + options), excluded)
                argv = ray.tokenize_shuffle.main.call_args.args[0]
                self.assertEqual(argv.count("--seed"), 1)
                self.assertEqual(argv[argv.index("--seed") + 1], expected)
