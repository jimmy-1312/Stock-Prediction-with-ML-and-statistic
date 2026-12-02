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
    def test_experiment_compares_strategies_for_each_seed(self):
        args = Namespace(split_ratio=0.5, starting_value=1000.0, cross_norm=False,
                         seeds=[15, 43], k=1, start="2020-01-03", end="2020-01-05")
        data = np.array([[[1, 0.1], [2, 0.2], [3, 0.3], [4, 0.4]]])
        benchmark = pd.DataFrame({"Close": [100, 101, 102]},
                                 index=["2020-01-03", "2020-01-04", "2020-01-05"])
        simulation = ({"Strategy 1": [1000, 1010, 1020], "Strategy 2": [1000, 1020, 1030],
                       "Strategy 3": [1000, 1005, 1010]}, [1000, 1000, 1000],
                      [1000, 1005, 1010], [0.1, 0.2])
        with tempfile.TemporaryDirectory() as folder:
            previous = os.getcwd()
            try:
                os.chdir(folder)
                with patch.object(main, "tickers", ["A"]), \
                     patch.object(main, "download_raw_data"), \
                     patch.object(main, "download_features_data"), \
                     patch.object(main, "filter_tickers", return_value=["A"]), \
                     patch.object(main, "load_stock_groups", return_value=["1"]), \
                     patch.object(main, "load_features_data", return_value=data), \
                     patch.object(main, "load_date", return_value=["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]), \
                     patch.object(main, "train_lightgbm_model"), \
                     patch.object(main, "profolio_simulation", return_value=simulation) as simulate, \
                     patch.object(main.pd, "read_csv", return_value=benchmark), \
                     patch.object(main, "save_profolio_plot"), \
                     patch.object(main, "quantitative_result", return_value=((1, 2, 3, 4, 5), (1, 2, 3, None, None))), \
                     patch.object(main, "save_quantitative_result") as save:
                    main.run_experiment(args)
                self.assertEqual([call.kwargs["seed"] for call in simulate.call_args_list], [15, 43])
                self.assertEqual(save.call_count, 2)
                self.assertEqual(list(save.call_args.args[1]), ["Strategy 1", "Strategy 2", "Strategy 3", "Baseline"])
            finally:
                os.chdir(previous)


if __name__ == "__main__":
    unittest.main()
