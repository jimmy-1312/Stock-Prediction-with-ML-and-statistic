 # Stock Prediction

This project uses historical stock data and technical features to train a LightGBM **regression** model. Stocks are ranked by predicted next-day return and used to compare three portfolio strategies. The historical backtest showed a higher return than a buy-and-hold S&P 500 price-index baseline, subject to the limitations below.

## File structure

```text
main.py                  Main experiment and backtest script
return_analysis.py       Paired circular block bootstrap of daily returns
requirements.txt         Python dependencies
tests/                   Automated unit and pipeline tests

data/
	download_data.py       Download prices and generate features
	feat_eng.py            Technical feature calculations
	load_data.py           Load and filter stock data
	preprocess.py          Normalization and train-validation split

model/
    lightGBM.py            LightGBM training function
    LSTM.py                LSTM model(you can skip this for now)          
    MLP.py                 MLP model(you can skip this for now)

profolio/
    commission.py          Trading-fee calculations
    profolio.py            Portfolio state and trading operations
    strategies.py          Three stock-selection rules
    tools.py               Portfolio simulation and plot utilities

quantitative/
    tools.py               Performance metrics and report utilities

save/
    data/                  Downloaded raw data
    features_20/           Generated feature data

result/
    profolio/              Portfolio performance plots
    quantitative/          Quantitative reports
```

## Run the project

Requirements:

- Python 3.10 or newer
- Internet access for downloading data with `yfinance`
- (Optional) I encourage to use Anaconda to create seperate env

From the project root, run:

```powershell

conda activate [your_new_env]
pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
python main.py
```

`main.py` will:

1. Download missing stock price data.
2. Generate the selected 20 features.
3. Remove stocks with incomplete data.
4. Optionally apply cross-sectional normalization with `cross_norm`.
5. Split the data into training and validation periods.
6. Train the LightGBM model.
7. Backtest the model performance in real world investment with commission fee
8. Provide Quantitative result
(the backtesting and quantitative result will be stored in result/profolio and result/quantitative)

Options can be supplied without editing the implementation. For example:

```powershell
python main.py --cross-norm --seeds 15 43
python main.py --help
```

The original default split, backtest dates and initial capital are retained. The feature dates and benchmark/stock price dates must align exactly; changing the split or dates may require changing both together. The random baseline uses a reproducible seed for each run.

The three strategies use the groups in `PCA/output/stock_groups.json`:

1. Select the top 50 stocks.
2. Among those top 50, keep only stocks belonging to the three groups with the most selections. Count ties are resolved by the highest-ranked stock in the group.
3. Consider only the top half of all stocks, then select at most five of the highest-ranked stocks in each group. Groups with fewer than five stocks in the top half contribute fewer, and some may contribute none. For an odd number of eligible stocks, the top-half count is rounded down. The run stops if any eligible stock lacks a group.

The existing portfolio trading logic is retained: available cash is divided equally among newly purchased stocks, while continuing holdings are not rebalanced and their weights may drift. If there is not enough cash to cover minimum commissions for new holdings, all selected holdings are sold and repurchased to fund the expansion, incurring trading fees.

Run the automated tests with:

```powershell
python -m unittest discover -s tests -v
```

## Results

The script saves:

- A portfolio chart in `result/profolio/`
- A quantitative comparison CSV in `result/quantitative/`

The chart compares the three strategies, a random portfolio and the S&P 500. The CSV compares the three strategies and the benchmark using the existing annualized return, maximum drawdown, Sharpe ratio, mean Rank IC and positive IC rate. Rank IC and positive IC rate evaluate the same model ranking across the full stock universe, so they are identical for the three strategies rather than strategy-specific. New comparison files have a `_strategies` suffix, preserving historical result files.

### Portfolio performance(with a random seed)

![Portfolio without normalization](result/profolio/k=50_CN=F_seed=67_initial=0.1m.png)

![Portfolio with normalization](result/profolio/k=50_CN=T_seed=67_initial=0.1m.png)

### Quantitative results

| Metric | Without normalization | With normalization |
|---|---:|---:|
| Annualized return | 34.58% | 35.22% |
| S&P 500 annualized return | 16.67% | 16.67% |
| Maximum drawdown | -21.27% | -28.88% |
| Mean IC | 0.0094 | 0.0105 |
| Positive IC days | 51.49% | 54.71% |
| Sharpe ratio | 1.18 | 1.13 |

Normalization increased the annualized return and ranking performance slightly, but it also increased the maximum drawdown.

Full reports:

- [Without normalization](result/quantitative/summary_k=50_CN=F.csv)
- [With normalization](result/quantitative/summary_k=50_CN=T.csv)

### Paired return analysis

The existing `return_data.csv` contains 474 paired daily returns. The mean daily return was 0.131954% for the model and 0.066472% for the baseline, a difference of 0.065483 percentage points. The linear annualized difference, `252 × mean daily difference`, is 16.50 percentage points; it is not the difference in compounded annualized returns.

For the one-sided test of whether mean model return exceeds mean baseline return, 10,000 circular block-bootstrap samples (seed 42) gave:

| Block length | p-value | Two-sided 95% basic CI (daily difference, percentage points) |
|---|---:|---:|
| 5 days | 0.0524 | [-0.013357, 0.146817] |
| 10 days | 0.0512 | [-0.014119, 0.145115] |
| 20 days | 0.0485 | [-0.013323, 0.141004] |

With the 10-day block, the null was not rejected at the 5% level. The conclusion is borderline and sensitive to block length; these results do not prove future or risk-adjusted outperformance. The legacy input has no dates, so its original alignment should be verified.

Reproduce the existing return analysis:

```powershell
python return_analysis.py return_data.csv
```

To generate paired daily returns from a fresh backtest and test a strategy:

```powershell
python return_analysis.py --strategy 3
python return_analysis.py --strategy 2 --cross-norm --model-seed 15 --confidence-level 90
```

Choose `--strategy 1`, `2`, or `3`. The backtest uses the defaults from `main.py` and computes paired returns in memory. The test results are saved as a text file in `result/quantitative/`; use `--output` to select another path. Existing files are not overwritten. `--model-seed` controls training, while `--seed` controls the bootstrap. Without `--strategy`, the command continues to analyze an existing CSV.

The reported decision uses the existing **one-sided** test, H0: mean strategy-minus-baseline return <= 0 versus H1: > 0. `--confidence-level` accepts a percentage between 0 and 100 (default 95); the significance level is 100% minus the confidence level. Decisions are shown for each block length and can be sensitive to that choice. This tests mean return, not risk-adjusted performance; the backtest limitations below also apply.

### Backtest limitations

- **Potential look-ahead bias:** some features use the day's final close, high, low or volume, while the simulator trades at that same close. The existing timing is retained for comparability, but may not be executable and can overstate performance.
- The current PCA groups use a return beginning on 2024-10-08, the first default backtest day. Applying those groups at that day's close also introduces look-ahead bias; fit groups only using information available before each trading decision for an unbiased evaluation.
- The benchmark is the S&P 500 price index, not necessarily an investable total-return series. Verify dividend treatment, slippage and costs before interpreting comparisons.
- The stock universe and selection of features or model settings may introduce survivorship or selection bias. Use a genuinely untouched chronological test period and consider multiple-testing effects.
- Summary intervals across model seeds measure variation among those runs on the same market period; they are not confidence intervals for performance across market periods. Bootstrap inference also depends on the observed period and block length.

## Future work

- Investigate why Cross-Norm causes a larger Maxdown, direction including (1)only measure the daily IC of the selected 50 stocks,(2)Record the daily return over the whole validation period, and see where the drawdown occur.
- Add risk consideration(Risk model), and bull/bear market identifier, since Cross-Norm Enabled may overperform Cross-Norm Disabled in Bull Market, and conversely underperform in bear market
- Feauture explainable and visualization, also should explain evaluation metrics
- More models
