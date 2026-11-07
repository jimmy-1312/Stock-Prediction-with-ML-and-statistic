from data.download_data import download_raw_data,download_features_data
from data.load_data import filter_tickers,load_features_data,load_date
from data.preprocess import cross_sectional_norm,forward_split,flatten,group_by_stock
from model.lightGBM import train_lightgbm_model

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import yfinance as yf

import itertools
from scipy.stats import spearmanr

"choose strategy/model -> get data -> preprocess -> model -> attain output -> result"

tickers = ['A', 'AAPL', 'ABBV', 'ABNB', 'ABT', 'ACGL', 'ACN', 'ADBE', 'ADI', 'ADM', 'ADP', 'ADSK', 'AEE', 'AEP', 'AES', 'AFL', 'AIG', 'AIZ', 'AJG', 'AKAM', 'ALB', 'ALGN', 'ALL', 'ALLE', 'AMAT', 'AMCR', 'AMD', 'AME', 'AMGN', 'AMP', 'AMT', 'AMZN', 'ANET', 'AON', 'AOS', 'APA', 'APD', 'APH', 'APO', 'APP', 'APTV', 'ARE', 'ARES', 'ATO', 'AVGO', 'AVY', 'AWK', 'AXON', 'AXP', 'AZO', 'BA', 'BAC', 'BALL', 'BAX', 'BBY', 'BDX', 'BEN', 'BF-B', 'BG', 'BIIB', 'BKNG', 'BKR','BLDR', 'BLK', 'BMY', 'BNY', 'BR', 'BRK-B', 'BRO', 'BSX', 'BX', 'BXP', 'C', 'CAH', 'CARR', 'CASY', 'CAT', 'CB', 'CBOE', 'CBRE', 'CCI', 'CCL', 'CDNS', 'CDW', 'CEG', 'CF', 'CFG', 'CHD', 'CHRW', 'CHTR', 'CI', 'CIEN', 'CINF', 'CL', 'CLX', 'CMCSA', 'CME', 'CMG', 'CMI', 'CMS', 'CNC', 'CNP', 'COF', 'COHR', 'COIN', 'COO', 'COP', 'COR', 'COST', 'CPAY', 'CPRT', 'CPT', 'CRH', 'CRL', 'CRM', 'CRWD', 'CSCO', 'CSGP', 'CSX', 'CTAS', 'CTSH', 'CTVA', 'CVNA', 'CVS', 'CVX', 'D', 'DAL', 'DASH', 'DD', 'DDOG', 'DE', 'DECK', 'DELL', 'DG', 'DGX', 'DHI', 'DHR', 'DIS', 'DLR', 'DLTR', 'DOC', 'DOV', 'DOW', 'DPZ', 'DRI', 'DTE', 'DUK', 'DVA', 'DVN', 'DXCM', 'EBAY', 'ECHO', 'ECL', 'ED', 'EFX', 'EG', 'EIX', 'EL', 'ELV', 'EME', 'EMR', 'EOG', 'EQIX', 'EQT', 'ERIE', 'ES', 'ESS', 'ETN', 'ETR', 'EVRG', 'EW', 'EXC', 'EXE', 'EXPD', 'EXPE', 'EXR', 'F', 'FANG', 'FAST', 'FCX', 'FDS', 'FDX', 'FDXF', 'FE', 'FERG', 'FFIV', 'FICO', 'FIS','FISV', 'FITB', 'FIX', 'FLEX', 'FOX', 'FOXA', 'FRT', 'FSLR', 'FTNT', 'FTV', 'GD', 'GDDY', 'GE', 'GEHC', 'GEN', 'GEV', 'GILD', 'GIS', 'GL', 'GLW', 'GM', 'GNRC', 'GOOG', 'GOOGL', 'GPC', 'GPN', 'GRMN', 'GS', 'GWW', 'HAL', 'HAS', 'HBAN', 'HCA', 'HD', 'HIG', 'HII', 'HLT', 'HON', 'HONA', 'HOOD', 'HPE', 'HPQ', 'HRL', 'HSIC', 'HST', 'HSY', 'HUBB', 'HUM', 'HWM', 'IBKR', 'IBM', 'ICE', 'IDXX', 'IEX', 'IFF', 'INCY', 'INTC', 'INTU', 'INVH', 'IP', 'IQV', 'IR', 'IRM', 'ISRG', 'IT', 'ITW', 'IVZ', 'J', 'JBHT', 'JBL', 'JCI', 'JKHY', 'JNJ', 'JPM', 'KDP', 'KEY', 'KEYS', 'KHC', 'KIM', 'KKR', 'KLAC', 'KMB', 'KMI', 'KO', 'KR', 'KVUE', 'L', 'LDOS', 'LEN', 'LH', 'LHX', 'LII', 'LIN', 'LITE', 'LLY', 'LMT', 'LNT', 'LOW', 'LRCX', 'LULU', 'LUV', 'LVS', 'LYB', 'LYV', 'MA', 'MAA', 'MAR', 'MAS', 'MCD', 'MCHP', 'MCK', 'MCO', 'MDLZ', 'MDT', 'MET', 'META', 'MGM', 'MKC', 'MLM', 'MMM', 'MNST', 'MO', 'MOS', 'MPC', 'MPWR', 'MRK', 'MRNA', 'MRSH', 'MRVL', 'MS', 'MSCI', 'MSFT', 'MSI', 'MTB', 'MTD', 'MU', 'NCLH', 'NDAQ', 'NDSN', 'NEE', 'NEM', 'NFLX', 'NI', 'NKE', 'NOC', 'NOW', 'NRG','NSC', 'NTAP', 'NTRS', 'NUE', 'NVDA', 'NVR', 'NWS', 'NWSA', 'NXPI', 'O', 'ODFL', 'OKE', 'OMC', 'ON', 'ORCL', 'ORLY', 'OTIS', 'OXY', 'PANW', 'PAYX', 'PCAR', 'PCG', 'PEG', 'PEP', 'PFE', 'PFG', 'PG', 'PGR', 'PH', 'PHM', 'PKG', 'PLD', 'PLTR', 'PM', 'PNC', 'PNR', 'PNW', 'PODD', 'PPG', 'PPL', 'PRU', 'PSA','PSKY', 'PSX', 'PTC', 'PWR', 'PYPL', 'Q', 'QCOM', 'RCL', 'RDDT', 'REG', 'REGN', 'RF', 'RJF', 'RL', 'RMD', 'ROK', 'ROL', 'ROP', 'ROST', 'RSG', 'RTX', 'RVTY', 'SBAC', 'SBUX', 'SCHW', 'SHW', 'SJM', 'SLB', 'SMCI', 'SNA', 'SNDK', 'SNPS', 'SO', 'SOLV', 'SPG', 'SPGI', 'SRE', 'STE', 'STLD', 'STT', 'STX', 'STZ', 'SW', 'SWK', 'SWKS', 'SYF', 'SYK', 'SYY', 'T', 'TAP', 'TDG', 'TDY', 'TECH', 'TEL', 'TER', 'TFC', 'TGT', 'TJX', 'TKO', 'TMO', 'TMUS', 'TPL', 'TPR', 'TRGP', 'TRMB', 'TROW', 'TRV', 'TSCO', 'TSLA', 'TSN', 'TT', 'TTD', 'TTWO', 'TXN', 'TXT', 'TYL', 'UAL', 'UBER', 'UDR', 'UHS', 'ULTA', 'UNH', 'UNP', 'UPS', 'URI', 'USB', 'V', 'VEEV', 'VICI', 'VLO', 'VLTO', 'VMC', 'VMRK', 'VRSK', 'VRSN', 'VRT', 'VRTX', 'VST', 'VTR', 'VTRS', 'VZ', 'WAB', 'WAT', 'WBD', 'WDAY', 'WDC', 'WEC', 'WELL', 'WFC', 'WM', 'WMB', 'WMT', 'WRB', 'WSM', 'WST', 'WTW', 'WY', 'WYNN', 'XEL', 'XOM', 'XYL', 'XYZ', 'YUM', 'ZBH', 'ZBRA', 'ZTS']
custom_features = ["RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10", "CORR5", "CORD5", "CORR10", "ROC60", "RESI10", "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5", "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW"]
cross_norm = True
split_ratio = 0.8
model_type = "lightgbm"

#download data
download_raw_data(tickers=tickers)
download_features_data(tickers=tickers,custom_features=custom_features)

#load data
tickers = filter_tickers(tickers=tickers)
original_data = load_features_data(tickers=tickers)
date = load_date(tickers)

#preprocess
if cross_norm:
    data = cross_sectional_norm(data=original_data)
else:
    data = original_data
#(N_stock,N_train_day,N_feature),(N_stock,N_valid_day,N_feature)
train_data, _ = forward_split(data=data,split_ratio=split_ratio)
original_train_data, _ = forward_split(data=original_data,split_ratio=split_ratio)
# train_data = flatten(train_data)
X_train,Y_train = train_data[:,:-1],train_data[:,-1]

def get_5fold_splits(training_data):
    N_stock, N_train_day, N_feature = training_data.shape
    
    fold_size = N_train_day // 5
    
    splits = []
    
    for i in range(5):
        valid_start = i * fold_size
        valid_end = N_train_day if i == 4 else (i + 1) * fold_size
        
        valid_set = training_data[:, valid_start:valid_end, :]
        
        train_left = training_data[:, :valid_start, :]
        train_right = training_data[:, valid_end:, :]
        train_set = np.concatenate([train_left, train_right], axis=1)
        
        splits.append((train_set, valid_set))
        
    return splits

splits = get_5fold_splits(train_data)
original_splits = get_5fold_splits(original_train_data)

metrics = ["mse"]
#Todo:
# ==================
lr_ = [0.01]
num_leaves_ = [5,10,20]
max_d_ = [3, 4]
min_data_ = [150,300]
num_rounds_ = [100, 200]
# ==================

results = []
temp = 0
for (metric,lr,num_leaves,max_d,min_data,num_rounds) in itertools.product(metrics,lr_,num_leaves_,max_d_,min_data_,num_rounds_):
    temp += 1
    avg_excess_return = 0
    avg_ic = 0
    avg_overlap = 0

    for i,split in enumerate(splits):
        train, valid = split
        train = flatten(train)
        X_train, Y_train = train[:,:-1],train[:,-1]

        _, valid_real = original_splits[i]

        model = train_lightgbm_model(X_train,Y_train,metric,lr,num_leaves,max_d,min_data,num_rounds)
        
        excess_return_one_fold = []
        ic_one_fold = []
        overlap_one_fold = []

        for day in range(valid.shape[1]):
            y_pred = model.predict(valid[:,day,:-1]) #Input:(N_stock,N_valid_day,N_feature)
            y_real = valid_real[:,day,-1]

            top_50 = np.argsort(y_pred)[-50:]
            real_top50 = np.argsort(y_real)[-50:]
            
            excess_return = np.mean(y_real[top_50]) - np.mean(y_real)
            ic = spearmanr(y_real, y_pred).statistic
            if np.isnan(ic): 
                ic = 0.0
            top_50_overlap = np.intersect1d(top_50, real_top50).size/50
            
            excess_return_one_fold.append(excess_return)
            ic_one_fold.append(ic)
            overlap_one_fold.append(top_50_overlap)
        
        avg_excess_return += np.mean(excess_return_one_fold)
        avg_ic += np.mean(ic_one_fold)
        avg_overlap += np.mean(overlap_one_fold)
    
    candidate_result = {
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "max_depth": max_d,
        "min_data_in_leaf": min_data,
        "num_boost_round": num_rounds,
        "mean_top50_excess_return": avg_excess_return/5,
        "mean_rank_ic": avg_ic/5,
        "mean_top50_overlap": avg_overlap/5,
    }

    results.append(candidate_result)
    print(f'{temp}done')

results_df = pd.DataFrame(results)

results_sorted = results_df.sort_values(
    by=["mean_top50_excess_return", "mean_rank_ic", "mean_top50_overlap"],
    ascending=[False, False, False],
)

# 2. 🌟 核心新增：將排序後的完整結果儲存為 CSV 檔案
results_sorted.to_csv(f"lightgbm_tuning_results_CN={'T' if cross_norm else 'F'}.csv", index=False)
best_parameter = results_sorted.iloc[0]

print("Best LightGBM parameters:")
print(best_parameter.to_string())