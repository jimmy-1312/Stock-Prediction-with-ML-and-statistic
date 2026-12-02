import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from profolio.profolio import Profolio
from profolio.strategies import select_strategies
from scipy.stats import spearmanr


def profolio_simulation(starting_value,tickers,model,valid_data,original_valid_data,start,end,n_days,k,expected_dates=None,seed=None,group_for_stock=None):
    """
    Profolio backtesting, start from 2024-10-08 to 2026-08-31
    Args:
        starting_value: the intial amount of money invested into the profolio
        tickers,model,valid_data,original_valid_data: other needed things to construct the profolio
    Return:
        prof: A dictionary of daily portfolio values for the three strategies.
        rand: A list containing the everyday networth of the profolio from the beginning to the end of backtesting, under the random method
        base: A list containing the everyday networth of the profolio from the beginning to the end of backtesting, under the baseline method
        total_ic : A list containing the IC of everyday in the backtesting period
    """
    
    if group_for_stock is None or len(group_for_stock) != len(tickers):
        raise ValueError("A PCA group is required for every eligible ticker")
    prof = {"Strategy 1": [], "Strategy 2": [], "Strategy 3": []}
    base = []
    rand = []
    
    if not 1 <= k <= len(tickers):
        raise ValueError("k must be between 1 and the number of stocks")
    
    if valid_data.shape != original_valid_data.shape or valid_data.shape[:2] != (len(tickers), n_days):
        raise ValueError("Validation data shape must match tickers and n_days")
    
    rng = np.random.default_rng(seed) if seed is not None else None
    df = pd.read_csv("save/data/^GSPC.csv",index_col=0).loc[start:end]
    dates = df.index.str[:10]
    
    if len(df) != n_days + 1 or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Benchmark prices must have n_days + 1 unique, ordered dates")
    
    if expected_dates is not None and list(dates[:-1]) != list(expected_dates):
        raise ValueError("Validation feature dates do not align with benchmark price dates")
    
    baseline_close = df["Close"].values
    stock_price_list = []

    for ticker in tickers:
        df = pd.read_csv(f"save/data/{ticker}.csv",index_col=0).loc[start:end]
        if not df.index.str[:10].equals(dates):
            raise ValueError(f"{ticker}: price dates do not match benchmark dates")
        stock_price_list.append(df["Close"].values)
    stock_price = np.stack(stock_price_list,axis=0) #(N_stocks,N_valid_days+1)
    
    if (not np.isfinite(stock_price).all() or not np.isfinite(baseline_close).all()
            or np.any(stock_price <= 0) or np.any(baseline_close <= 0)):
        raise ValueError("Stock and benchmark closing prices must be finite and positive")

    total_ic = []

    strategy_portfolios = {name: Profolio(tickers, starting_value) for name in prof}
    randk_prof = Profolio(tickers,starting_value)
    base_value = starting_value

    for i in range(n_days):
        x_valid = valid_data[:,i,:-1] #(N_stock,N_valid_day,N_feature)
        y_pred = model.predict(x_valid)

        selections = select_strategies(y_pred, group_for_stock, k)
        random_k = (rng.choice(len(y_pred), size=k, replace=False) if rng is not None
                    else np.random.choice(len(y_pred), size=k, replace=False))
        y_real = original_valid_data[:,i,-1]
        
        for name, portfolio in strategy_portfolios.items():
            prof[name].append(portfolio.calculate_net_worth(stock_price[:, i]))
        rand.append(randk_prof.calculate_net_worth(stock_price[:,i]))
        base.append(base_value)

        for name, portfolio in strategy_portfolios.items():
            if i == 0:
                portfolio.buy(selections[name], stock_price[:, i])
            else:
                portfolio.sell_and_buy(selections[name], stock_price[:, i])
        if i == 0:
            randk_prof.buy(random_k,stock_price[:,i])
        else:
            randk_prof.sell_and_buy(random_k, stock_price[:, i])

        base_value = base_value*(baseline_close[i+1]/baseline_close[i])

        ic = spearmanr(y_real, y_pred).statistic
        total_ic.append(ic)

    for name, portfolio in strategy_portfolios.items():
        prof[name].append(portfolio.calculate_net_worth(stock_price[:, -1]))
    rand.append(randk_prof.calculate_net_worth(stock_price[:,-1]))
    base.append(base_value)

    return prof,rand,base,total_ic

def save_profolio_plot(prof,rand,base,cross_norm,start,end,fig_path):
    plt.clf()
    labels = {
        "Strategy 1": "Strategy 1(Normal)",
        "Strategy 2": "Strategy 2(Aggressive)",
        "Strategy 3": "Strategy 3(Conservative)",
    }
    for name, values in prof.items():
        plt.plot([v/100000 for v in values], label=labels[name])
    plt.plot([r/100000 for r in rand], color="gray", label="Random 50 stocks")
    plt.plot([b/100000 for b in base], color="black", label="S&P500 Baseline")
    plt.legend()
    plt.title(f"Portfolio value with transaction fees")
    plt.xlabel(f"Trading day({start.split(' ')[0]} to {end.split(' ')[0]})")
    plt.ylabel("Portfolio value (100k USD)")
    plt.savefig(fig_path)
    print(f"profolio successfully saved to {fig_path}")