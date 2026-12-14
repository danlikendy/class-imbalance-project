import unittest

from threadpoolctl import threadpool_limits

from examples.balanced import compare, split
from imbharness.runner import run_trial
from imbharness.spec import Spec


class TestBalanced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with threadpool_limits(limits=1):
            cls.rows = {r["mode"]: r for r in compare("synthetic", 0)}

    def test_full_resampling(self):
        for mode in ("undersample", "oversample"):
            row = self.rows[mode]
            self.assertEqual(row["n0"], row["n1"])
            self.assertEqual((row["w0"], row["w1"]), (1, 1))
            self.assertLessEqual(row["max_param_diff"], 1e-12)
            self.assertLessEqual(row["max_prob_diff"], 1e-12)
            self.assertEqual(row["flips"], 0)

    def test_partial_resampling(self):
        row = self.rows["partial"]
        self.assertEqual((row["w0"], row["w1"]), (0.75, 1.5))
        self.assertGreater(row["flips"], 0)

    def test_changed_sample(self):
        row = self.rows["other_seed"]
        self.assertEqual((row["w0"], row["w1"]), (1, 1))
        self.assertGreater(row["flips"], 0)

    def test_search_repeats_validation_results(self):
        data = split("synthetic", 0)
        with threadpool_limits(limits=1):
            for mode in ("undersample", "oversample"):
                a, b = [run_trial(*data, Spec(), w, mode) for w in (None, "balanced")]
                self.assertEqual((a["J"], a["t_cost"]), (b["J"], b["t_cost"]))
