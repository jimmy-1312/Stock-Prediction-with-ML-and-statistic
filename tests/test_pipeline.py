import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from data.load_data import load_features_data
from data.preprocess import flatten, forward_split
from profolio.commission import Commission_System
from profolio.profolio import Profolio
from profolio.tools import profolio_simulation
from quantitative.tools import Annualized_Return, MaxDown


class TestModel:
    def predict(self, features):
        return features[:, 0]


class PipelineTests(unittest.TestCase):
    def test_forward_split_preserves_time_order(self):
        data = np.arange(24).reshape(2, 6, 2)
        train, valid = forward_split(data, 0.5)
        np.testing.assert_array_equal(train, data[:, :3])
        np.testing.assert_array_equal(valid, data[:, 3:])
        self.assertEqual(flatten(train).shape, (6, 2))

    def test_commission_and_portfolio_round_trip(self):
        system = Commission_System()
        shares, buy_fee = system.buy(10, 1000)
        received, sell_fee = system.sell(10, shares)
        self.assertGreater(buy_fee, 0)
        self.assertGreater(sell_fee, 0)
        self.assertLess(received, 1000)
        portfolio = Profolio(["A", "B"], 1000)
        portfolio.buy([0], np.array([10.0, 20.0]))
        self.assertLess(portfolio.calculate_net_worth(np.array([10.0, 20.0])), 1000)
        portfolio.sell([0], np.array([10.0, 20.0]))
        self.assertAlmostEqual(portfolio.cash, received, places=3)

    def test_expanding_selection_funds_new_holdings_without_negative_shares(self):
        portfolio = Profolio(["A", "B", "C"], 1000)
        prices = np.array([10.0, 20.0, 30.0])
        portfolio.buy([0, 1], prices)
        previous_value = portfolio.calculate_net_worth(prices)
        portfolio.sell_and_buy([0, 1, 2], prices)
        self.assertEqual(portfolio.holding, {0, 1, 2})
        self.assertTrue(all(shares > 0 for shares in portfolio.shares.values()))
        self.assertLess(portfolio.calculate_net_worth(prices), previous_value)

    def test_buy_fails_when_cash_cannot_cover_minimum_commissions(self):
        portfolio = Profolio(["A"], 0.35)
        with self.assertRaisesRegex(ValueError, "Insufficient cash"):
            portfolio.buy([0], np.array([10.0]))

    def test_performance_metrics(self):
        annualized, baseline = Annualized_Return([100, 110], [100, 105], 252)
        self.assertAlmostEqual(annualized, 0.1)
        self.assertAlmostEqual(baseline, 0.05)
        self.assertAlmostEqual(MaxDown([100, 120, 90, 110]), -0.25)

    def test_feature_date_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            feature_dir = Path(folder) / "save" / "features_20"
            feature_dir.mkdir(parents=True)
            pd.DataFrame({"feature": [1, 2], "Return": [0, 0]}, index=["2020-01-01", "2020-01-02"]).to_csv(feature_dir / "A_features.csv")
            pd.DataFrame({"feature": [1, 2], "Return": [0, 0]}, index=["2020-01-01", "2020-01-03"]).to_csv(feature_dir / "B_features.csv")
            previous = os.getcwd()
            try:
                os.chdir(folder)
                with self.assertRaisesRegex(ValueError, "feature dates"):
                    load_features_data(["A", "B"])
            finally:
                os.chdir(previous)

    def test_simulation_checks_dates_and_seeds_random_portfolio(self):
        dates = ["2020-01-01", "2020-01-02", "2020-01-03"]
        frames = {
            "save/data/^GSPC.csv": pd.DataFrame({"Close": [100.0, 101.0, 102.0]}, index=dates),
        }
        tickers = [f"S{i}" for i in range(15)]
        for i, ticker in enumerate(tickers):
            frames[f"save/data/{ticker}.csv"] = pd.DataFrame(
                {"Close": [10.0 + i, 11.0 + i, 12.0 + i]}, index=dates)
        data = np.array([[[i + 1, i / 100], [i + 1, i / 100]] for i in range(15)])

        def read_csv(path, **kwargs):
            return frames[path].copy()

        with patch("profolio.tools.pd.read_csv", side_effect=read_csv):
            args = (1000, tickers, TestModel(), data, data, dates[0], dates[-1], 2, 1)
            groups = [str(i // 5) for i in range(15)]
            first = profolio_simulation(*args, expected_dates=dates[:-1], seed=42, group_for_stock=groups)
            second = profolio_simulation(*args, expected_dates=dates[:-1], seed=42, group_for_stock=groups)
            self.assertEqual(first, second)
            self.assertEqual(len(first[0]["Strategy 1"]), 3)
            self.assertEqual(len(first[0]), 3)
            np.testing.assert_allclose(first[2], [1000, 1010, 1020])
            with self.assertRaisesRegex(ValueError, "feature dates"):
                profolio_simulation(*args, expected_dates=["2020-01-02", "2020-01-03"], group_for_stock=groups)
            frames["save/data/S1.csv"].index = ["2020-01-01", "2020-01-02", "2020-01-04"]
            with self.assertRaisesRegex(ValueError, "price dates"):
                profolio_simulation(*args, expected_dates=dates[:-1], group_for_stock=groups)


if __name__ == "__main__":
    unittest.main()
