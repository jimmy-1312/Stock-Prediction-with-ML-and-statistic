from data.download_data import download_raw_data,download_features_data
from data.load_data import filter_tickers,load_features_data,load_date
from data.preprocess import cross_sectional_norm,forward_split,flatten
from model.lightGBM import train_lightgbm_model
from profolio.tools import profolio_simulation,save_profolio_plot
from profolio.strategies import load_stock_groups
from quantitative.tools import quantitative_result,save_quantitative_result

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

"""load data -> train model -> backtesting -> save plot & quantitative result"""

tickers = ['A', 'AAPL', 'ABBV', 'ABNB', 'ABT', 'ACGL', 'ACN', 'ADBE', 'ADI', 'ADM', 'ADP', 'ADSK', 'AEE', 'AEP', 'AES', 'AFL', 'AIG', 'AIZ', 'AJG', 'AKAM', 'ALB', 'ALGN', 'ALL', 'ALLE', 'AMAT', 'AMCR', 'AMD', 'AME', 'AMGN', 'AMP', 'AMT', 'AMZN', 'ANET', 'AON', 'AOS', 'APA', 'APD', 'APH', 'APO', 'APP', 'APTV', 'ARE', 'ARES', 'ATO', 'AVGO', 'AVY', 'AWK', 'AXON', 'AXP', 'AZO', 'BA', 'BAC', 'BALL', 'BAX', 'BBY', 'BDX', 'BEN', 'BF-B', 'BG', 'BIIB', 'BKNG', 'BKR','BLDR', 'BLK', 'BMY', 'BNY', 'BR', 'BRK-B', 'BRO', 'BSX', 'BX', 'BXP', 'C', 'CAH', 'CARR', 'CASY', 'CAT', 'CB', 'CBOE', 'CBRE', 'CCI', 'CCL', 'CDNS', 'CDW', 'CEG', 'CF', 'CFG', 'CHD', 'CHRW', 'CHTR', 'CI', 'CIEN', 'CINF', 'CL', 'CLX', 'CMCSA', 'CME', 'CMG', 'CMI', 'CMS', 'CNC', 'CNP', 'COF', 'COHR', 'COIN', 'COO', 'COP', 'COR', 'COST', 'CPAY', 'CPRT', 'CPT', 'CRH', 'CRL', 'CRM', 'CRWD', 'CSCO', 'CSGP', 'CSX', 'CTAS', 'CTSH', 'CTVA', 'CVNA', 'CVS', 'CVX', 'D', 'DAL', 'DASH', 'DD', 'DDOG', 'DE', 'DECK', 'DELL', 'DG', 'DGX', 'DHI', 'DHR', 'DIS', 'DLR', 'DLTR', 'DOC', 'DOV', 'DOW', 'DPZ', 'DRI', 'DTE', 'DUK', 'DVA', 'DVN', 'DXCM', 'EBAY', 'ECHO', 'ECL', 'ED', 'EFX', 'EG', 'EIX', 'EL', 'ELV', 'EME', 'EMR', 'EOG', 'EQIX', 'EQT', 'ERIE', 'ES', 'ESS', 'ETN', 'ETR', 'EVRG', 'EW', 'EXC', 'EXE', 'EXPD', 'EXPE', 'EXR', 'F', 'FANG', 'FAST', 'FCX', 'FDS', 'FDX', 'FDXF', 'FE', 'FERG', 'FFIV', 'FICO', 'FIS','FISV', 'FITB', 'FIX', 'FLEX', 'FOX', 'FOXA', 'FRT', 'FSLR', 'FTNT', 'FTV', 'GD', 'GDDY', 'GE', 'GEHC', 'GEN', 'GEV', 'GILD', 'GIS', 'GL', 'GLW', 'GM', 'GNRC', 'GOOG', 'GOOGL', 'GPC', 'GPN', 'GRMN', 'GS', 'GWW', 'HAL', 'HAS', 'HBAN', 'HCA', 'HD', 'HIG', 'HII', 'HLT', 'HON', 'HONA', 'HOOD', 'HPE', 'HPQ', 'HRL', 'HSIC', 'HST', 'HSY', 'HUBB', 'HUM', 'HWM', 'IBKR', 'IBM', 'ICE', 'IDXX', 'IEX', 'IFF', 'INCY', 'INTC', 'INTU', 'INVH', 'IP', 'IQV', 'IR', 'IRM', 'ISRG', 'IT', 'ITW', 'IVZ', 'J', 'JBHT', 'JBL', 'JCI', 'JKHY', 'JNJ', 'JPM', 'KDP', 'KEY', 'KEYS', 'KHC', 'KIM', 'KKR', 'KLAC', 'KMB', 'KMI', 'KO', 'KR', 'KVUE', 'L', 'LDOS', 'LEN', 'LH', 'LHX', 'LII', 'LIN', 'LITE', 'LLY', 'LMT', 'LNT', 'LOW', 'LRCX', 'LULU', 'LUV', 'LVS', 'LYB', 'LYV', 'MA', 'MAA', 'MAR', 'MAS', 'MCD', 'MCHP', 'MCK', 'MCO', 'MDLZ', 'MDT', 'MET', 'META', 'MGM', 'MKC', 'MLM', 'MMM', 'MNST', 'MO', 'MOS', 'MPC', 'MPWR', 'MRK', 'MRNA', 'MRSH', 'MRVL', 'MS', 'MSCI', 'MSFT', 'MSI', 'MTB', 'MTD', 'MU', 'NCLH', 'NDAQ', 'NDSN', 'NEE', 'NEM', 'NFLX', 'NI', 'NKE', 'NOC', 'NOW', 'NRG','NSC', 'NTAP', 'NTRS', 'NUE', 'NVDA', 'NVR', 'NWS', 'NWSA', 'NXPI', 'O', 'ODFL', 'OKE', 'OMC', 'ON', 'ORCL', 'ORLY', 'OTIS', 'OXY', 'PANW', 'PAYX', 'PCAR', 'PCG', 'PEG', 'PEP', 'PFE', 'PFG', 'PG', 'PGR', 'PH', 'PHM', 'PKG', 'PLD', 'PLTR', 'PM', 'PNC', 'PNR', 'PNW', 'PODD', 'PPG', 'PPL', 'PRU', 'PSA','PSKY', 'PSX', 'PTC', 'PWR', 'PYPL', 'Q', 'QCOM', 'RCL', 'RDDT', 'REG', 'REGN', 'RF', 'RJF', 'RL', 'RMD', 'ROK', 'ROL', 'ROP', 'ROST', 'RSG', 'RTX', 'RVTY', 'SBAC', 'SBUX', 'SCHW', 'SHW', 'SJM', 'SLB', 'SMCI', 'SNA', 'SNDK', 'SNPS', 'SO', 'SOLV', 'SPG', 'SPGI', 'SRE', 'STE', 'STLD', 'STT', 'STX', 'STZ', 'SW', 'SWK', 'SWKS', 'SYF', 'SYK', 'SYY', 'T', 'TAP', 'TDG', 'TDY', 'TECH', 'TEL', 'TER', 'TFC', 'TGT', 'TJX', 'TKO', 'TMO', 'TMUS', 'TPL', 'TPR', 'TRGP', 'TRMB', 'TROW', 'TRV', 'TSCO', 'TSLA', 'TSN', 'TT', 'TTD', 'TTWO', 'TXN', 'TXT', 'TYL', 'UAL', 'UBER', 'UDR', 'UHS', 'ULTA', 'UNH', 'UNP', 'UPS', 'URI', 'USB', 'V', 'VEEV', 'VICI', 'VLO', 'VLTO', 'VMC', 'VMRK', 'VRSK', 'VRSN', 'VRT', 'VRTX', 'VST', 'VTR', 'VTRS', 'VZ', 'WAB', 'WAT', 'WBD', 'WDAY', 'WDC', 'WEC', 'WELL', 'WFC', 'WM', 'WMB', 'WMT', 'WRB', 'WSM', 'WST', 'WTW', 'WY', 'WYNN', 'XEL', 'XOM', 'XYL', 'XYZ', 'YUM', 'ZBH', 'ZBRA', 'ZTS']
custom_features = ["RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10", "CORR5", "CORD5", "CORR10", "ROC60", "RESI10", "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5", "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW"]

def run_experiment(args, save_results=True):
    
    if not 0 < args.split_ratio < 1:
        raise ValueError("split ratio must be between 0 and 1")
    
    if args.starting_value <= 0 or not np.isfinite(args.starting_value):
        raise ValueError("starting value must be finite and positive")
    
    print("WARNING: the backtest trades at the same close used by some features; "
          "the reported performance may contain look-ahead bias.")

    #load data
    download_raw_data(tickers=[*tickers, "^GSPC"])
    download_features_data(tickers=tickers, custom_features=custom_features)
    selected_tickers = filter_tickers(tickers=tickers)
    group_for_stock = load_stock_groups(Path("PCA/output/stock_groups.json"), selected_tickers)
    if args.start[:10] <= "2024-10-08":
        print("WARNING: the PCA groups include the 2024-10-08 next-day return; "
              "using them at the start of this backtest introduces look-ahead bias.")
    original_data = load_features_data(tickers=selected_tickers)
    date = load_date(selected_tickers)
    data = cross_sectional_norm(data=original_data) if args.cross_norm else original_data
    
    if not np.isfinite(data).all():
        raise ValueError("Preprocessed data contains non-finite values; check cross-sectional variance")
    train_data, valid_data = forward_split(data=data, split_ratio=args.split_ratio)
    _, original_valid_data = forward_split(data=original_data, split_ratio=args.split_ratio)
    
    if train_data.shape[1] == 0 or valid_data.shape[1] == 0:
        raise ValueError("The split must leave at least one training and validation day")
    valid_date = date[int(len(date) * args.split_ratio):]
    train_data = flatten(train_data)
    X_train, Y_train = train_data[:, :-1], train_data[:, -1]

    if save_results:
        for folder in ("result/profolio", "result/quantitative"):
            Path(folder).mkdir(parents=True, exist_ok=True)

    backtests = {}
    for seed in args.seeds:

        #train model
        model = train_lightgbm_model(X_train=X_train, Y_train=Y_train, seed=seed)
        n_days = valid_data.shape[1]

        #backtesting result
        prof, rand, base, total_ic = profolio_simulation(
            starting_value=args.starting_value, tickers=selected_tickers, model=model,
            valid_data=valid_data, original_valid_data=original_valid_data,
            start=args.start, end=args.end, n_days=n_days, k=args.k,
            expected_dates=valid_date, seed=seed, group_for_stock=group_for_stock,
        )
        backtests[seed] = (prof, base, valid_date)

        if not save_results:
            print(f"finished seed: {seed}")
            continue
        
        stem = f"k={args.k}_CN={'T' if args.cross_norm else 'F'}_seed={seed}_initial={args.starting_value/1000000}m_strategies"
        
        # benchmark = pd.read_csv("save/data/^GSPC.csv", index_col=0).loc[args.start:args.end]
        # dates = benchmark.index.str[:10]
        # values = pd.DataFrame({"date": dates, "model_value": prof, "random_value": rand, "baseline_value": base})
        # values.to_csv(Path("result/quantitative") / f"{stem}_values.csv", index=False)
        
        # returns = pd.DataFrame({
        #     "start_date": dates[:-1], "end_date": dates[1:],
        #     "model_return": np.diff(prof) / np.asarray(prof[:-1]),
        #     "random_return": np.diff(rand) / np.asarray(rand[:-1]),
        #     "baseline_return": np.diff(base) / np.asarray(base[:-1]),
        #     "rank_ic": total_ic,
        # })
        # returns.to_csv(Path("result/quantitative") / f"{stem}_returns.csv", index=False)

        #save profolio plot
        save_profolio_plot(prof, rand, base, args.cross_norm, args.start, args.end,
                           str(Path("result/profolio") / f"{stem}.png"))

        #save quantitatie result
        results = {name: quantitative_result(values, base, n_days, total_ic)
                   for name, values in prof.items()}
        result = {name: values[0] for name, values in results.items()}
        result["Baseline"] = results["Strategy 1"][1]
        save_quantitative_result(str(Path("result/quantitative") / f"{stem}.csv"), result)
        print(f"finished seed: {seed}")
    return backtests


def experiment_parser():
    parser = argparse.ArgumentParser(description="Train and backtest the LightGBM stock-selection model.")
    parser.add_argument("--cross-norm", action="store_true", help="enable cross-sectional normalization")
    parser.add_argument("--split-ratio", type=float, default=0.8)
    parser.add_argument("--starting-value", type=float, default=100000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[15])
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--start", default="2024-10-08 00:00:00-04:00")
    parser.add_argument("--end", default="2026-08-31 00:00:00-04:00")
    return parser


def main():
    run_experiment(experiment_parser().parse_args())

if __name__ == "__main__":
    main()