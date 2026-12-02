import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from profolio.strategies import load_stock_groups, select_strategies
from quantitative.tools import quantitative_result, save_quantitative_result


class StrategyTests(unittest.TestCase):
    def test_strategy_selections_and_tied_group_counts(self):
        groups = [str(i // 6) for i in range(66)]
        predictions = np.arange(66)
        selections = select_strategies(predictions, groups, 50)
        np.testing.assert_array_equal(selections["Strategy 1"], np.arange(16, 66))
        # Groups 8, 9 and 10 tie at six; the best-ranked group wins the tie.
        np.testing.assert_array_equal(selections["Strategy 2"], np.arange(48, 66))
        self.assertEqual(len(selections["Strategy 3"]), 28)
        self.assertEqual([i for i in selections["Strategy 3"] if groups[i] == "5"], [35, 34, 33])
        self.assertFalse(any(groups[i] in {"0", "1", "2", "3", "4"} for i in selections["Strategy 3"]))
        for group in range(6, 11):
            chosen = [i for i in selections["Strategy 3"] if groups[i] == str(group)]
            self.assertEqual(chosen, list(range(group * 6 + 5, group * 6, -1)))

    def test_strategy_three_rounds_down_an_odd_stock_count(self):
        predictions = np.arange(15)
        groups = [str(i // 5) for i in range(15)]
        selections = select_strategies(predictions, groups, 5)
        np.testing.assert_array_equal(selections["Strategy 3"], [14, 13, 12, 11, 10, 9, 8])

    def test_group_file_validation(self):
        groups = {str(i): [f"{i}-{j}" for j in range(5)] for i in range(3)}
        tickers = [ticker for values in groups.values() for ticker in values]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "groups.json"
            path.write_text(json.dumps(groups), encoding="utf-8")
            self.assertEqual(len(load_stock_groups(path, tickers)), 15)
            with self.assertRaisesRegex(ValueError, "missing"):
                load_stock_groups(path, tickers + ["unknown"])
            self.assertEqual(len(load_stock_groups(path, tickers[:-1])), 14)
            groups["0"].append(groups["1"][0])
            path.write_text(json.dumps(groups), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "appears"):
                load_stock_groups(path, tickers)

    def test_comparison_csv_keeps_original_metrics(self):
        baseline = [100, 102, 101]
        portfolios = {
            "Strategy 1": [100, 105, 103],
            "Strategy 2": [100, 108, 104],
            "Strategy 3": [100, 103, 102],
        }
        computed = {name: quantitative_result(values, baseline, 2, [0.1, -0.05])
                    for name, values in portfolios.items()}
        results = {name: result[0] for name, result in computed.items()}
        results["Baseline"] = computed["Strategy 1"][1]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "comparison.csv"
            save_quantitative_result(path, results)
            output = pd.read_csv(path, keep_default_na=False).set_index("Metric")
        self.assertEqual(list(output.columns), ["Strategy 1", "Strategy 2", "Strategy 3", "Baseline"])
        self.assertEqual(output.loc["Maximum Drawdown", "Strategy 1"],
                         f"{computed['Strategy 1'][0][1] * 100:.2f}%")
        self.assertEqual(output.loc["Mean IC", "Strategy 3"], "0.0250")
        self.assertEqual(output.loc["Mean IC", "Baseline"], "/")


if __name__ == "__main__":
    unittest.main()
