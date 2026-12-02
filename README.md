# Stock Investment With ML and Statistics

This project combines **machine learning and statistics** to investigate whether a stock-selection strategy can outperform the S&P 500. After cleaning historical price data and extracting technical features, a LightGBM model ranks stocks by predicted next-day return. Separately, PCA and K-means clustering organize stocks into 11 groups based on historical return patterns. The ranking and groups are then used to construct three portfolio strategies with different levels of concentration.

## Project workflow

```text
(ML side)Features -> LightGBM --> cross-sectional Ranking
(Statistics side)Returns data -> PCA + Clustering --> Groups of stocks

(Combined)Ranking + Grouping --> 3 strategies
```

### Machine learning: ranking stocks

The pipeline downloads daily open, high, low, close and volume data, filters stocks with incomplete histories, and constructs 20 technical features(See [Feature explaination](feature_explanation.md) for more insight). A chronological split separates training and testing data. LightGBM is trained as a regression model to predict next-day returns; its predictions are used to rank eligible stocks on each test date.

### Statistics: grouping stocks

PCA is applied to standardized historical stock returns. The first principal component is removed because it is strongly associated with the broad market. The remaining PC2-PC10 loadings are weighted by their eigenvalues, normalized, and clustered with K-means to produce 11 groups. These groups describe historical co-movement, not official industry classifications or guaranteed future correlations.

The grouping uses `PCA/input/stock_returns.csv` and `PCA/input/base_returns.csv`. Its output is stored in `PCA/output/stock_groups.json`; diagnostic graphs and tables are saved in `PCA/graph_result/` and `PCA/text_result/`. See [the PCA report](PCA/report.md) for the calculations and group analysis.

### Three portfolio strategies

| Strategy | Selection rule | Purpose |
|---|---|---|
| **1: Normal** | Select the top 50 ranked stocks. | Use the model ranking directly as a reference strategy. |
| **2: Aggressive** | From the top 50, retain stocks in the three most represented groups. | Concentrate on groups most favored by the model. |
| **3: Conservative** | Consider the top half of the ranking and select at most five highest-ranked stocks per group. | Limit group concentration while retaining relatively high-ranked stocks. |

For Strategy 2, ties in group counts are resolved by the highest-ranked stock in the tied group. Strategy 3 can select up to 55 stocks; some groups may contribute fewer than five or none. These labels describe the selection rules, not guaranteed risk levels.

The backtest sells stocks that leave the selection and divides available cash equally among new purchases. Existing holdings are retained rather than rebalanced, so portfolio weights can drift. If cash is insufficient to cover minimum commissions for new holdings, the portfolio sells and repurchases its selection to fund the expansion. Commissions are included.

## Results

The following example uses model seed 15, the default test period (2024-10-08 to 2026-08-31), $100,000 initial capital, and no cross-sectional normalization. The benchmark is a buy-and-hold S&P 500 price index.

| Metric | Strategy 1 | Strategy 2 | Strategy 3 | S&P 500 |
|---|---:|---:|---:|---:|
| Annualized return | 35.47% | 37.02% | 28.65% | 16.67% |
| Maximum drawdown | -20.65% | -24.93% | -18.13% | -18.90% |
| Sharpe ratio | 1.21 | 1.15 | 1.21 | 0.78 |

Strategy 2 achieved the highest return in this backtest but also the largest drawdown. Strategy 3 had a lower return than Strategies 1 and 2, but a smaller observed drawdown than the benchmark and a higher Sharpe ratio. These are historical results, not guarantees of future performance.

![Portfolio performance for the three strategies, random portfolio, and S&P 500](result/profolio/k=50_CN=F_seed=15_initial=0.1m_strategies.png)

The [comparison CSV](result/quantitative/k=50_CN=F_seed=15_initial=0.1m_strategies.csv) also reports mean Rank IC and positive IC rate. These evaluate the shared model ranking across the full universe, rather than each allocation rule separately.

### Paired return hypothesis test

For Strategy 1 versus the S&P 500, the observed mean daily return difference over 474 paired days was **0.065483 percentage points**. A one-sided circular block bootstrap tests \(H_0: \mu_d \leq 0\) against \(H_1: \mu_d > 0\), where \(d\) is the strategy-minus-benchmark daily return.

| Block length | One-sided p-value | 95% lower bound (percentage points per day) | Decision at 5% |
|---|---:|---:|---|
| 5 days | 0.0524 | -0.001021 | Fail to reject |
| 10 days | 0.0512 | -0.000236 | Fail to reject |
| 20 days | 0.0485 | 0.000698 | Reject |

These results use 10,000 bootstrap samples and seed 42. The decision is sensitive to block length and does not establish future or risk-adjusted outperformance. See the [full Strategy 1 test results](result/quantitative/bootstrap_strategy=1_CN=F_seed=15_confidence=95.txt).

## Run the project

Install the dependencies from the project root using Python 3.10 or newer. An internet connection is needed to download market data. I encourage to use a seperate conda env.

```powershell
pip install -r requirements.txt
python main.py
```

The main script downloads missing data, generates features, trains the model, and runs all three strategies. It reads the existing group file rather than generating groups automatically. The comparison chart and CSV are written to `result/profolio/` and `result/quantitative/`, respectively.

To regenerate the groups and diagnostics from the return inputs:

```powershell
python PCA/stocks_grouping.py
```

This writes outputs under `PCA/`, including the group file used by the backtest. The input dates must match between the stock and benchmark files. Regenerating outputs can replace existing grouping results.

Additional experiment options are available through:

```powershell
python main.py --help
python main.py --seeds 15 43
```

Feature and price dates must align exactly; changing the split or test dates may require changing both together.

To calculate paired returns in memory and run the bootstrap for a chosen strategy:

```powershell
python return_analysis.py --strategy 3
python return_analysis.py --strategy 2 --model-seed 15 --confidence-level 90
```

Choose `--strategy 1`, `2`, or `3`. The default confidence level is 95%; `--confidence-level` accepts a percentage between 0 and 100. Test results are saved in `result/quantitative/`; existing files are not overwritten, so use `--output` to select another destination if needed. `--model-seed` controls training, while `--seed` controls the bootstrap. An existing paired-return CSV can also be supplied as a positional argument; see `python return_analysis.py --help`.

Run the automated tests with:

```powershell
python -m unittest discover -s tests -v
```

## Project structure

```text
main.py                  Train and backtest the strategies
return_analysis.py       Paired circular block-bootstrap analysis
data/                    Data download, feature engineering and preprocessing
model/                   LightGBM and other model implementations
PCA/                     Return inputs, stock grouping and diagnostics
profolio/                Portfolio simulation, strategies and commissions
quantitative/            Performance metrics and result reports
result/                  Portfolio plots and quantitative outputs
tests/                   Automated tests
```

## Limitations

- **Potential look-ahead bias:** some features use the day's final close, high, low or volume, while the simulator trades at that same close. This may not be executable and can overstate performance.
- The PCA input includes a return beginning on 2024-10-08, the first default backtest day. Using those groups at that day's close introduces look-ahead bias; groups should be fitted using only information available before each trading decision.
- The benchmark is a price index, not necessarily an investable total-return series. The fee model is an approximation and does not capture all trading frictions, including slippage.
- Universe construction and model selection may introduce survivorship or selection bias. The results cover one historical test period; further chronological out-of-sample evaluation is needed.
- Bootstrap inference depends on the observed period and block length. Variation across model seeds on the same market history does not measure uncertainty across different market histories.
