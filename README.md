 # Stock Prediction

This project uses historical stock data and technical features to train a LightGBM **regression** model. Stocks are ranked by predicted next-day return and the top 50 are selected for a simulated portfolio. The historical backtest showed a higher return than a buy-and-hold S&P 500 price-index baseline, subject to the limitations below.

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

The original default split, backtest dates, initial capital and top-50 strategy are retained. The feature dates and benchmark/stock price dates must align exactly; changing the split or dates may require changing both together. The random baseline uses a reproducible seed for each run.

Run the automated tests with:

```powershell
python -m unittest discover -s tests -v
```

## Results

The script saves:

- A portfolio chart in `result/profolio/`
- A quantitative report in `result/quantitative/`
- Per-seed dated portfolio values and daily returns, including rank IC, in `result/quantitative/`

The report includes annualized return, S&P 500 return, maximum drawdown, mean Rank IC, positive IC days and Sharpe ratio. The backtest also compares the model portfolio with a random portfolio and the S&P 500.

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

Reproduce the analysis, or analyze a newly exported returns file:

```powershell
python return_analysis.py return_data.csv
python return_analysis.py "result\quantitative\k=50_CN=F_seed=15_initial=0.1m_returns.csv"
```

### Backtest limitations

- **Potential look-ahead bias:** some features use the day's final close, high, low or volume, while the simulator trades at that same close. The existing timing is retained for comparability, but may not be executable and can overstate performance.
- The benchmark is the S&P 500 price index, not necessarily an investable total-return series. Verify dividend treatment, slippage and costs before interpreting comparisons.
- The stock universe and selection of features or model settings may introduce survivorship or selection bias. Use a genuinely untouched chronological test period and consider multiple-testing effects.
- Summary intervals across model seeds measure variation among those runs on the same market period; they are not confidence intervals for performance across market periods. Bootstrap inference also depends on the observed period and block length.

## Future work

- Investigate why Cross-Norm causes a larger Maxdown, direction including (1)only measure the daily IC of the selected 50 stocks,(2)Record the daily return over the whole validation period, and see where the drawdown occur.
- Add risk consideration(Risk model), and bull/bear market identifier, since Cross-Norm Enabled may overperform Cross-Norm Disabled in Bull Market, and conversely underperform in bear market
- Feauture explainable and visualization, also should explain evaluation metrics
- More models
