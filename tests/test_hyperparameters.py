import unittest
from argparse import Namespace

from training.hyperparameters import get_scale_config


class TestScaleConfig(unittest.TestCase):
    def test_training_overrides_do_not_leak_between_runs(self):
        first = get_scale_config("411m_1x")
        tokens = first.tokens
        args = Namespace(
            warmup=None,
            lr=None,
            wd=None,
            cd=None,
            global_bs=None,
            acc=None,
            chinchilla_multiplier=2,
            seed=42,
        )
        first.update_config(args)
        self.assertEqual(first.tokens, 2 * tokens)

        second = get_scale_config("411m_1x")
        self.assertEqual(second.tokens, tokens)
        second.update_config(args)
        self.assertEqual(second.tokens, first.tokens)
        self.assertIsNot(second.fsdp_flags, first.fsdp_flags)
