import numpy as np
import pandas as pd
from scipy.stats import t

def Annualized_Return(prof,base,n_days):
    n_years = n_days / 252.0
    ann_return = (prof[-1] / prof[0]) ** (1 / n_years) - 1
    base_return = (base[-1] / base[0]) ** (1/n_years) - 1

    return ann_return,base_return

def MaxDown(prof):
    prof_array = np.array(prof)
    cum_max = np.maximum.accumulate(prof_array)
    drawdowns = (prof_array - cum_max) / cum_max
    max_dd = np.min(drawdowns)

    return max_dd

def Sharpe_Ratio(returns):
    """
    we compare the model return to the risk free method -- US bond
    Since the backtesting period start from 2024-10-08 to 2026-08-31(about 1.8945 years), we uses the interest rate from a 2-year zero-coupon bond
    delivered in October-2024, in which it's interest rate is about 4.1%
    Source: https://www.investing.com/rates-bonds/u.s.-2-year-bond-yield-historical-data
    """
    risk_free_mean_return = 1.041**(1 / 252) - 1
    sharpe_ratio = (np.mean(returns) - risk_free_mean_return)/np.std(returns)*np.sqrt(252)

    return sharpe_ratio
    
def quantitative_result(prof,base,n_days,total_ic):
    prof_returns = np.diff(prof) / prof[:-1] # 每天的策略收益率
    base_returns = np.diff(base) / base[:-1] # 每天的大盤收益率
    
    # 1. 年化收益率 (Annualized Return)
    prof_ann_return,base_ann_return = Annualized_Return(prof,base,n_days)

    # 2. 最大回撤 (Maximum Drawdown)
    prof_maxdd = MaxDown(prof)
    base_maxdd = MaxDown(base)

    # 3. 年化夏普比率 (Annualized Sharpe Ratio)
    # 每日夏普轉年化需要乘以 sqrt(252)
    prof_sharpe_ratio = Sharpe_Ratio(prof_returns)
    base_sharpe_ratio = Sharpe_Ratio(base_returns)

    # 4. Mean_IC and positive rate
    ic_array = np.array(total_ic)
    ic_mean = np.mean(ic_array)
    positive_ic_rate = np.mean(ic_array > 0)

    prof_result = (
        prof_ann_return,
        prof_maxdd,
        prof_sharpe_ratio,
        ic_mean,
        positive_ic_rate
    )

    base_result = (
        base_ann_return,
        base_maxdd,
        base_sharpe_ratio,
        None,
        None
    )

    return prof_result, base_result

def save_quantitative_result(save_path,result):
    prof_result, base_result = result
    
    # with open(save_path, "w", encoding="utf-8") as f:
    #     f.write("\n" + "="*30 + " QUANT PERFORMANCE REPORT " + "="*30 + "\n")
    #     f.write(f"Annualized Return    : {ann_return * 100:.2f}%\n")
    #     f.write(f"Base ann return      : {base_return * 100:.2f}%\n")
    #     f.write(f"Maximum Drawdown     : {max_dd * 100:.2f}%\n")
    #     f.write(f"Mean IC              : {ic_mean:.4f}\n")
    #     f.write(f"Positive IC days     : {postive_ic_rate * 100:.2f}%\n")
    #     f.write(f"Sharpe Ratio(Model)  : {profolio_sharpe_ratio:.2f}\n")
    #     f.write(f"Sharpe Ratio(S&P500) : {baseline_sharpe_ratio:.2f}\n")
    #     f.write("="*86 + "\n")    
    rows = []

    percentage_metrics = {
        "Annualized Return",
        "Maximum Drawdown",
        "Positive IC Rate",
    }

    metric_lists = (
        "Annualized Return",
        "Maximum Drawdown",
        "Sharpe Ratio",
        "Mean IC",
        "Positive IC Rate",
    )

    for metric_name, prof_metric, base_metric in zip(metric_lists,prof_result,base_result):
        if metric_name in percentage_metrics:
            prof_text = f"{prof_metric * 100:.2f}%"
            base_text = f"{base_metric * 100:.2f}%" if base_metric != None else "/"
        elif metric_name == "Mean IC":
            prof_text = f"{prof_metric:.4f}"
            base_text = f"{base_metric:.4f}" if base_metric != None else "/"
        else:
            prof_text = f"{prof_metric:.2f}"
            base_text = f"{base_metric:.2f}" if base_metric != None else "/"
        

        rows.append({
            "Metric": metric_name,
            "Our Model": prof_text,
            "Baseline": base_text,
        })
    
    summary_table = pd.DataFrame(rows)
    summary_table.to_csv(save_path, index=False, encoding="utf-8")
    print(f"Report successfully saved to {save_path}")


def save_summary_result(save_path,result_list):

    ann_return_list = [result[0][0] for result in result_list]
    max_dd_list = [result[0][1] for result in result_list]
    sharpe_ratio_list = [result[0][2] for result in result_list]
    ic_mean_list = [result[0][3] for result in result_list]
    postive_ic_rate_list = [result[0][4] for result in result_list]

    metric_lists = {
        "Annualized Return": ann_return_list,
        "Maximum Drawdown": max_dd_list,
        "Sharpe Ratio": sharpe_ratio_list,
        "Mean IC": ic_mean_list,
        "Positive IC Rate": postive_ic_rate_list,
    }

    percentage_metrics = {
        "Annualized Return",
        "Maximum Drawdown",
        "Positive IC Rate",
    }

    rows = []

    for metric_name, values in metric_lists.items():
        values = np.asarray(values, dtype=float)
        n = len(values)

        if n < 2:
            raise ValueError(
                f"{metric_name} needs at least two values to calculate SD and 95% CI."
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(f"{metric_name} contains NaN or infinite values.")

        mean = np.mean(values)
        sd = np.std(values, ddof=1)

        se = sd / np.sqrt(n)
        critical_value = t.ppf(0.975, df=n - 1)
        margin = critical_value * se

        lower = mean - margin
        upper = mean + margin

        if metric_name in percentage_metrics:
            mean_text = f"{mean * 100:.2f}%"
            se_text = f"{se * 100:.2f}%"
            ci_text = f"[{lower * 100:.2f}%, {upper * 100:.2f}%]"
        elif metric_name == "Mean IC":
            mean_text = f"{mean:.4f}"
            se_text = f"{se:.4f}"
            ci_text = f"[{lower:.4f}, {upper:.4f}]"
        else:
            mean_text = f"{mean:.2f}"
            se_text = f"{se:.2f}"
            ci_text = f"[{lower:.2f}, {upper:.2f}]"

        rows.append({
            "Metric": metric_name,
            "Mean": mean_text,
            "SE": se_text,
            "95% CI": ci_text,
        })

    summary_table = pd.DataFrame(rows)

    summary_table.to_csv(save_path, index=False, encoding="utf-8")

    print(f"Summary table successfully saved to {save_path}")