import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import main


class MainPipelineTests(unittest.TestCase):
    def test_experiment_writes_dated_returns_for_each_seed(self):
        args = Namespace(split_ratio=0.5, starting_value=1000.0, cross_norm=False,
                         seeds=[15, 43], k=1, start="2020-01-03", end="2020-01-05")
        data = np.array([[[1, 0.1], [2, 0.2], [3, 0.3], [4, 0.4]]])
        benchmark = pd.DataFrame({"Close": [100, 101, 102]},
                                 index=["2020-01-03", "2020-01-04", "2020-01-05"])
        simulation = ([1000, 1010, 1020], [1000, 1000, 1000],
                      [1000, 1005, 1010], [0.1, 0.2])
        with tempfile.TemporaryDirectory() as folder:
            previous = os.getcwd()
            try:
                os.chdir(folder)
                with patch.object(main, "tickers", ["A"]), \
                     patch.object(main, "download_raw_data"), \
                     patch.object(main, "download_features_data"), \
                     patch.object(main, "filter_tickers", return_value=["A"]), \
                     patch.object(main, "load_features_data", return_value=data), \
                     patch.object(main, "load_date", return_value=["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]), \
                     patch.object(main, "train_lightgbm_model"), \
                     patch.object(main, "profolio_simulation", return_value=simulation) as simulate, \
                     patch.object(main.pd, "read_csv", return_value=benchmark), \
                     patch.object(main, "save_profolio_plot"), \
                     patch.object(main, "quantitative_result"), \
                     patch.object(main, "save_quantitative_result"):
                    main.run_experiment(args)
                files = sorted(Path("result/quantitative").glob("*_returns.csv"))
                self.assertEqual(len(files), 2)
                output = pd.read_csv(files[0])
                self.assertEqual(output["start_date"].tolist(), ["2020-01-03", "2020-01-04"])
                self.assertEqual(output["end_date"].tolist(), ["2020-01-04", "2020-01-05"])
                np.testing.assert_allclose(output["model_return"], [0.01, 10 / 1010])
                self.assertEqual([call.kwargs["seed"] for call in simulate.call_args_list], [15, 43])
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
