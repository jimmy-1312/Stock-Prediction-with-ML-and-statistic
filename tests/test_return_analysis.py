import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from return_analysis import block_bootstrap, load_returns


class ReturnAnalysisTests(unittest.TestCase):
    def test_constant_positive_difference(self):
        result = block_bootstrap(np.full(20, 0.01), 5, n_bootstrap=100, seed=42)
        self.assertAlmostEqual(result.p_value, 1 / 101)
        self.assertAlmostEqual(result.lower_bound, 0.01)
        self.assertAlmostEqual(result.ci_low, 0.01)
        self.assertAlmostEqual(result.ci_high, 0.01)

    def test_reproducible_and_matches_original_resampling(self):
        differences = np.array([0.01, -0.02, 0.03, 0.001, -0.004, 0.02])
        result = block_bootstrap(differences, 3, n_bootstrap=200, seed=42)
        self.assertEqual(result, block_bootstrap(differences, 3, n_bootstrap=200, seed=42))
        rng = np.random.default_rng(42)
        starts = rng.integers(0, len(differences), size=(200, 2))
        indices = ((starts[:, :, None] + np.arange(3)) % len(differences)).reshape(200, -1)
        means = differences[indices].mean(axis=1)
        expected = (1 + np.count_nonzero(means - differences.mean() >= differences.mean())) / 201
        self.assertEqual(result.p_value, expected)

    def test_invalid_inputs_raise(self):
        for values, block, samples in [([1], 1, 10), ([1, np.nan], 1, 10),
                                        ([1, 2], 3, 10), ([1, 2], 1, 0)]:
            with self.subTest(values=values, block=block, samples=samples):
                with self.assertRaises(ValueError):
                    block_bootstrap(values, block, samples)

    def test_load_legacy_and_dated_files(self):
        with tempfile.TemporaryDirectory() as folder:
            legacy = Path(folder) / "legacy.csv"
            dated = Path(folder) / "dated.csv"
            pd.DataFrame({"model": [0.1, 0.2], "baseline": [0.0, -0.1]}).to_csv(legacy, index=False)
            pd.DataFrame({"start_date": ["a", "b"], "model_return": [0.1, 0.2],
                          "baseline_return": [0.0, -0.1]}).to_csv(dated, index=False)
            for path in (legacy, dated):
                model, baseline = load_returns(path)
                np.testing.assert_allclose(model, [0.1, 0.2])
                np.testing.assert_allclose(baseline, [0.0, -0.1])


if __name__ == "__main__":
    unittest.main()
