import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stocks_grouping import cluster_statistics, load_data, principal_components


class GroupingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.values = pd.DataFrame(rng.normal(size=(35, 16)), columns=[f"S{i}" for i in range(16)])

    def test_pca_and_weighted_normalization(self):
        standardized, correlation, values, vectors, scores, coordinates = principal_components(self.values)
        np.testing.assert_allclose(np.diag(correlation), 1, atol=1e-12)
        np.testing.assert_allclose(correlation @ vectors, vectors * values, atol=1e-12)
        np.testing.assert_allclose(scores, standardized.to_numpy() @ vectors[:, :10])
        np.testing.assert_allclose(np.linalg.norm(coordinates, axis=1), 1)
        self.assertAlmostEqual(values.sum(), 16)

    def test_cluster_summary_uses_distinct_pairs(self):
        stocks = pd.DataFrame({"A": [1., 2., 3.], "B": [2., 4., 6.], "C": [3., 2., 1.]})
        market = pd.Series([1., 2., 3.])
        corr = stocks.corr().to_numpy()
        coords = np.array([[1., 0.], [1., 0.], [-1., 0.]])
        labels = np.array([1, 1, 2])
        summary, overall = cluster_statistics(stocks, market, corr, coords, labels, np.zeros(3))
        self.assertAlmostEqual(summary.loc[0, "mean_within_correlation"], 1.)
        self.assertAlmostEqual(summary.loc[0, "mean_market_beta"], 1.5)
        self.assertAlmostEqual(overall, -1 / 3)
        self.assertTrue(np.isnan(summary.loc[1, "mean_within_correlation"]))

    def test_input_alignment_and_invalid_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            stock_file, base_file = path / "stocks.csv", path / "base.csv"
            stocks = self.values.copy()
            stocks.insert(0, "Date", pd.date_range("2020-01-01", periods=len(stocks)).astype(str))
            baseline = pd.DataFrame({"Date": stocks["Date"], "market": np.arange(len(stocks))})
            stocks.to_csv(stock_file, index=False)
            baseline.to_csv(base_file, index=False)
            dates, loaded, market = load_data(stock_file, base_file)
            self.assertEqual((len(dates), loaded.shape, len(market)), (35, (35, 16), 35))
            baseline.loc[0, "Date"] = "2019-12-31"
            baseline.to_csv(base_file, index=False)
            with self.assertRaisesRegex(ValueError, "match"):
                load_data(stock_file, base_file)
            baseline.loc[0, "Date"] = stocks.loc[0, "Date"]
            baseline.to_csv(base_file, index=False)
            stocks["S0"] = 1
            stocks.to_csv(stock_file, index=False)
            with self.assertRaisesRegex(ValueError, "variance"):
                load_data(stock_file, base_file)

if __name__ == "__main__":
    unittest.main()
