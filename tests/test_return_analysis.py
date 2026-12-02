import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from return_analysis import BootstrapResult, block_bootstrap, generate_returns, load_returns, main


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
        custom = block_bootstrap(differences, 3, n_bootstrap=200, seed=42, confidence_level=0.90)
        self.assertEqual(custom.p_value, result.p_value)
        self.assertAlmostEqual(custom.lower_bound, 2 * differences.mean() - np.quantile(means, 0.90))
        self.assertAlmostEqual(custom.ci_low, 2 * differences.mean() - np.quantile(means, 0.95))
        self.assertAlmostEqual(custom.ci_high, 2 * differences.mean() - np.quantile(means, 0.05))
        for level in (0, 1, float("nan")):
            with self.assertRaises(ValueError):
                block_bootstrap(differences, 3, confidence_level=level)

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

    def test_generate_returns_selects_strategy_and_aligns_dates(self):
        dates = ["2024-10-08", "2024-10-09", "2024-10-10"]
        strategies = {"Strategy 1": [100, 110, 121], "Strategy 2": [100, 90, 99],
                      "Strategy 3": [100, 120, 108]}
        benchmark = pd.DataFrame({"Close": [100, 105, 110]},
                                 index=[date + " 00:00:00-04:00" for date in dates])
        with patch("main.run_experiment", return_value={43: (strategies, [100, 105, 110], dates[:-1])}) as run, \
             patch("return_analysis.pd.read_csv", return_value=benchmark):
            returns = generate_returns(3, cross_norm=True, model_seed=43)
            first = generate_returns(1, cross_norm=True, model_seed=43)
            second = generate_returns(2, cross_norm=True, model_seed=43)
        np.testing.assert_allclose(returns["model_return"], [0.2, -0.1])
        np.testing.assert_allclose(first["model_return"], [0.1, 0.1])
        np.testing.assert_allclose(second["model_return"], [-0.1, 0.1])
        np.testing.assert_allclose(returns["baseline_return"], [0.05, 5 / 105])
        self.assertEqual(returns["start_date"].tolist(), dates[:-1])
        self.assertEqual(returns["end_date"].tolist(), dates[1:])
        self.assertTrue(run.call_args.args[0].cross_norm)
        self.assertEqual(run.call_args.args[0].seeds, [43])
        self.assertFalse(run.call_args.kwargs["save_results"])

    def test_generate_returns_rejects_misaligned_dates_and_invalid_values(self):
        strategies = {"Strategy 1": [100, 110, 121]}
        benchmark = pd.DataFrame({"Close": [100, 105, 110]},
                                 index=[date + " 00:00:00-04:00"
                                        for date in ["2024-10-08", "2024-10-09", "2024-10-10"]])
        with patch("main.run_experiment", return_value={15: (strategies, [100, 105, 110], ["2024-10-09", "2024-10-10"])}), \
             patch("return_analysis.pd.read_csv", return_value=benchmark):
            with self.assertRaisesRegex(ValueError, "dates do not align"):
                generate_returns(1)
        with patch("main.run_experiment", return_value={15: (strategies, [100, 0, 110], ["2024-10-08", "2024-10-09"])}):
            with self.assertRaisesRegex(ValueError, "finite, and positive"):
                generate_returns(1)

    def test_strategy_cli_saves_results_and_reports_decision(self):
        data = pd.DataFrame({"start_date": ["a", "b", "c"], "end_date": ["b", "c", "d"],
                             "model_return": [0.02] * 3, "baseline_return": [0.01] * 3})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "results.txt"
            args = ["return_analysis.py", "--strategy", "2", "--cross-norm",
                    "--model-seed", "43", "--output", str(path),
                    "--blocks", "1", "--samples", "100"]
            output = io.StringIO()
            with patch("sys.argv", args), patch("sys.stdout", output), \
                 patch("return_analysis.generate_returns", return_value=data) as generate:
                main()
            generate.assert_called_once_with(2, True, 43)
            self.assertIn("One-sided 95% lower bound:", path.read_text(encoding="utf-8"))
            self.assertEqual(list(Path(folder).iterdir()), [path])
            self.assertIn("Decision at 5%: Reject H0", output.getvalue())
            with patch("sys.argv", args), patch("return_analysis.generate_returns") as generate:
                with self.assertRaises(FileExistsError):
                    main()
                generate.assert_not_called()

    def test_confidence_level_controls_decision_and_output(self):
        data = pd.DataFrame({"model_return": [0.02] * 3, "baseline_return": [0.01] * 3})
        result = BootstrapResult(1, 0.075, 0.0, -0.01, 0.02)
        with tempfile.TemporaryDirectory() as folder:
            for level, decision in [(90, "Reject H0"), (95, "Fail to reject H0")]:
                path = Path(folder) / f"{level}.txt"
                args = ["return_analysis.py", "--strategy", "1", "--output", str(path),
                        "--blocks", "1", "--confidence-level", str(level)]
                with patch("sys.argv", args), patch("sys.stdout", new_callable=io.StringIO), \
                     patch("return_analysis.generate_returns", return_value=data), \
                     patch("return_analysis.block_bootstrap", return_value=result) as bootstrap:
                    main()
                self.assertAlmostEqual(bootstrap.call_args.args[4], level / 100)
                report = path.read_text(encoding="utf-8")
                self.assertIn(f"Two-sided {level}% CI:", report)
                self.assertIn(f"Decision at {100 - level}%: {decision}", report)

    def test_invalid_cli_confidence_level(self):
        for level in ("0", "100", "nan"):
            with patch("sys.argv", ["return_analysis.py", "--confidence-level", level]), \
                 patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit):
                    main()


if __name__ == "__main__":
    unittest.main()
